"""Regression tests across core cytometry, gating, statistics, desktop
UI/theming, Document/RPC persistence, spreadsheet export, and updater flows.

All data are generated synthetically with generic detector names (FL1-A,
FL2-A, FSC-A, FSC-W, FSC-H) and synthetic sample identifiers.
"""
from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.conftest import gui_unavailable

# ── Helpers ──────────────────────────────────────────────────────────────────


def _write_synthetic_fcs(path, channels, values, *, datatype='F',
                         extra_text=None):
    """Write a minimal valid FCS 3.1 file with explicit TEXT keywords."""
    arr = np.asarray(values)
    n_ev, n_ch = arr.shape
    assert len(channels) == n_ch
    if datatype == 'I':
        raw_bytes = np.asarray(arr, dtype='>u2').tobytes()
        bits = 16
        default_range = 1024
    else:
        raw_bytes = np.asarray(arr, dtype='>f4').tobytes()
        bits = 32
        default_range = 262144
    kv = {
        '$BEGINANALYSIS': '0', '$ENDANALYSIS': '0',
        '$BEGINSTEXT': '0', '$ENDSTEXT': '0',
        '$BYTEORD': '4,3,2,1', '$DATATYPE': datatype, '$MODE': 'L',
        '$NEXTDATA': '0', '$PAR': str(n_ch), '$TOT': str(n_ev),
    }
    for i, ch in enumerate(channels, 1):
        kv[f'$P{i}N'] = ch
        kv[f'$P{i}B'] = str(bits)
        kv[f'$P{i}E'] = '0,0'
        kv[f'$P{i}R'] = str(default_range)
    if extra_text:
        kv.update(extra_text)
    text = '/' + '/'.join(f'{k}/{v}' for k, v in kv.items()) + '/'
    text_b = text.encode('latin-1')
    t_start = 256
    t_end = t_start + len(text_b) - 1
    d_start = t_end + 1
    d_end = d_start + len(raw_bytes) - 1
    hdr = (
        f'FCS3.1    '
        f'{t_start:>8d}{t_end:>8d}'
        f'{d_start:>8d}{d_end:>8d}'
        f'{0:>8d}{0:>8d}'
    ).encode('ascii')
    pad = b' ' * (t_start - len(hdr))
    with open(path, 'wb') as fh:
        fh.write(hdr + pad + text_b + raw_bytes)
    return str(path)


# ── CytoNorm goal='mean', non-clamped tails, non-circular QC ─────────────────


def test_cytonorm_uses_mean_batch_quantiles_and_preserves_unimodal_sd():
    from openflo.cytonorm import CytoNorm

    rng = np.random.default_rng(11)
    b1 = pd.DataFrame({'FL1-A': rng.normal(0.0, 1.0, 4000)})
    b2 = pd.DataFrame({'FL1-A': rng.normal(4.0, 1.0, 4000)})
    cn = CytoNorm(channels=['FL1-A'], n_metaclusters=1, grid=(3, 3), seed=0)
    cn.fit({'b1': b1, 'b2': b2})

    c1 = cn.apply(b1, 'b1')['FL1-A'].to_numpy()
    c2 = cn.apply(b2, 'b2')['FL1-A'].to_numpy()
    # Element-wise mean of batch quantiles keeps SD ~ 1.0 (pooled mixture
    # went bimodal with SD ~ 2.23).
    assert abs(float(np.std(c1)) - 1.0) < 0.08
    assert abs(float(np.std(c2)) - 1.0) < 0.08
    assert abs(float(np.median(c1)) - float(np.median(c2))) < 0.05

    qc = cn.qc({'b1': b1, 'b2': b2})
    assert qc['FL1-A']['before'] > 1.5
    assert qc['FL1-A']['after'] < 0.05


def test_cytonorm_tails_extrapolate_monotonically_without_clamping():
    from openflo.cytonorm import CytoNorm

    rng = np.random.default_rng(12)
    b1 = pd.DataFrame({'FL1-A': rng.normal(1.0, 0.5, 2000)})
    b2 = pd.DataFrame({'FL1-A': rng.normal(2.0, 0.5, 2000)})
    cn = CytoNorm(channels=['FL1-A'], n_metaclusters=1, grid=(3, 3), seed=0)
    cn.fit({'b1': b1, 'b2': b2})

    bright = pd.DataFrame({'FL1-A': [5.0, 6.0, 8.0, 10.0]})
    out = cn.apply(bright, 'b2')['FL1-A'].to_numpy()
    diffs = np.diff(out)
    # Slope-1 constant boundary shift preserves spacing [1.0, 2.0, 2.0].
    np.testing.assert_allclose(diffs, [1.0, 2.0, 2.0], atol=1e-9)


def test_cytonorm_tails_shift_by_the_boundary_offset_on_both_ends():
    """Below a batch's lowest fitted quantile a value moves by the low
    boundary's offset (goal minus batch at q=0), above its highest by the
    high one's: raw + (gq[0] - xq[0]) and raw + (gq[-1] - xq[-1])."""
    from openflo.cytonorm import CytoNorm, _strict_increasing

    rng = np.random.default_rng(12)
    b1 = pd.DataFrame({'FL1-A': rng.normal(1.0, 0.5, 2000)})
    b2 = pd.DataFrame({'FL1-A': rng.normal(2.0, 0.7, 2000)})
    cn = CytoNorm(channels=['FL1-A'], n_metaclusters=1, grid=(3, 3), seed=0)
    cn.fit({'b1': b1, 'b2': b2})
    (m,) = {k[0] for k in cn._goal_q}
    for batch in ('b1', 'b2'):
        xq = _strict_increasing(cn._batch_q[(m, batch, 0)])
        gq = cn._goal_q[(m, 0)]
        lo_off, hi_off = gq[0] - xq[0], gq[-1] - xq[-1]
        # The two batches differ in mean and spread, so neither offset is 0
        # and the two ends move by different amounts.
        assert abs(lo_off) > 0.05 and abs(hi_off) > 0.05
        assert abs(lo_off - hi_off) > 0.05
        low = np.array([xq[0] - 3.0, xq[0] - 1.0])
        high = np.array([xq[-1] + 1.0, xq[-1] + 4.0])
        out = cn.apply(pd.DataFrame({'FL1-A': np.r_[low, high]}),
                       batch)['FL1-A'].to_numpy()
        np.testing.assert_allclose(out[:2], low + lo_off, atol=1e-9)
        np.testing.assert_allclose(out[2:], high + hi_off, atol=1e-9)


# ── Cell-cycle singlet gating with pulse width (-W) and height (-H) ──────────


def test_cell_cycle_singlet_gate_keeps_g2m_singlets_and_drops_doublets():
    from openflo.flow_sample import FlowSample

    rng = np.random.default_rng(21)
    n_g1, n_g2, n_dbl = 2000, 600, 600
    dna = np.concatenate([
        rng.normal(100.0, 5.0, n_g1),
        rng.normal(200.0, 8.0, n_g2),
        rng.normal(200.0, 8.0, n_dbl),
    ])
    fl1_w = np.concatenate([
        rng.normal(50.0, 2.0, n_g1),
        rng.normal(50.0, 2.0, n_g2),     # G2/M singlets: same width
        rng.normal(100.0, 4.0, n_dbl),   # G1-G1 doublets: 2x width
    ])
    fl1_h = np.concatenate([
        rng.normal(100.0, 5.0, n_g1),
        rng.normal(200.0, 8.0, n_g2),    # G2/M singlets: A/H ~ 1
        rng.normal(100.0, 5.0, n_dbl),   # G1-G1 doublets: A/H ~ 2
    ])

    for extra_col, extra_vals in (('FL1-W', fl1_w), ('FL1-H', fl1_h)):
        df = pd.DataFrame({'FL1-A': dna, extra_col: extra_vals})
        s = FlowSample.from_dataframe(df, name='sample_1')
        out = s.cell_cycle_model(dna_channel='FL1-A')
        assert out is not None
        phases, res = out
        # Singlets should include ~all G1 + ~all G2/M (~2600) and exclude doublets.
        assert res['n_singlet'] > n_g1 + int(0.85 * n_g2)
        assert res['n_singlet'] < n_g1 + n_g2 + int(0.15 * n_dbl)
        g2_slice = phases[n_g1:n_g1 + n_g2]
        dbl_slice = phases[n_g1 + n_g2:]
        assert float(np.mean(g2_slice == 'G2M')) > 0.85
        assert float(np.mean(dbl_slice == 'NA')) > 0.85


# ── Shared clustering 1-NN ignores fluor -H/-W channels ──────────────────────


def test_shared_clustering_kdtree_ignores_height_and_width_channels():
    from sklearn.metrics import adjusted_rand_score

    from openflo.flow_sample import FlowSample
    from openflo.shared_clustering import shared_cluster_labels

    rng = np.random.default_rng(31)
    n = 400
    true = np.array([0] * (n // 2) + [1] * (n // 2))
    samples = []
    for name in ('sample_1', 'sample_2'):
        c1 = np.where(true == 0, rng.normal(0.2, 0.04, n),
                      rng.normal(0.8, 0.04, n))
        c2 = np.where(true == 0, rng.normal(0.8, 0.04, n),
                      rng.normal(0.2, 0.04, n))
        df = pd.DataFrame({
            'FL1-A': c1,
            'FL2-A': c2,
            # Cytometer-scale pulse width noise must NOT enter the 1-NN KDTree.
            'FL1-W': rng.uniform(0.0, 100_000.0, n),
        })
        samples.append(FlowSample.from_dataframe(df, name=name))
    labels, _used, _cols, _disp = shared_cluster_labels(
        samples,
        {'method': 'leiden', 'k': 15, 'max_events': 200,
         'resolution': 0.1, 'random_state': 42})
    for sample, lab in zip(samples, labels, strict=True):
        ari = adjusted_rand_score(true, lab)
        assert ari > 0.90, (sample.name, ari)


# ── GPU compensate returns float64 (no integer wraparound) ───────────────────


def test_gpu_providers_compensate_returns_float64():
    from openflo import gpu_accel

    class _FakeArray:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def __matmul__(self, other):
            return _FakeArray(self._arr @ other._arr)

        def detach(self):
            return self

        def to(self, _dev):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeCuPy:
        float32 = np.float32
        float64 = np.float64

        @staticmethod
        def asarray(x, dtype=None):
            return _FakeArray(np.asarray(x, dtype=dtype))

        @staticmethod
        def asnumpy(x):
            return x._arr

    class _FakeTorch:
        float32 = np.float32
        float64 = np.float64

        @staticmethod
        def as_tensor(x, device=None, dtype=None):
            return _FakeArray(np.asarray(x, dtype=dtype))

    vals = np.array([[100, 50], [20, 200]], dtype=np.uint16)
    inv = np.array([[1.0, -0.5], [-0.5, 1.0]], dtype=np.float64)
    expected = vals.astype(np.float64) @ inv

    cp_prov = gpu_accel._CuPyProvider.__new__(gpu_accel._CuPyProvider)
    cp_prov._cp = _FakeCuPy()
    out_cp = cp_prov.compensate(vals, inv)
    assert out_cp.dtype == np.float64
    np.testing.assert_allclose(out_cp, expected, atol=1e-4)

    th_prov = gpu_accel._TorchProvider(_FakeTorch(), 'fake', 'fake')
    out_th = th_prov.compensate(vals, inv)
    assert out_th.dtype == np.float64
    np.testing.assert_allclose(out_th, expected, atol=1e-4)


# ── Document.set_compensation + save_session writes fresh sidecar ────────────


def test_document_set_compensation_then_save_writes_fresh_sidecar(tmp_path):
    from openflo.document import Document
    from openflo.session_sidecar import write_frame

    rng = np.random.default_rng(41)
    true1 = rng.uniform(500, 15000, 200)
    true2 = rng.uniform(500, 15000, 200)
    spill = 0.25
    meas1 = true1
    meas2 = true2 + spill * true1
    fcs_path = _write_synthetic_fcs(
        tmp_path / 'sample_1.fcs', ['FL1-A', 'FL2-A'],
        np.column_stack([meas1, meas2]),
        extra_text={'$SPILLOVER': f'2,FL1-A,FL2-A,1,{spill},0,1'},
    )

    # First open normally (compensated) and save a session WITH a sidecar.
    d0 = Document()
    name = d0.open_fcs(fcs_path)
    s0 = d0._samples[name].data
    comp_vals = s0.data['FL2-A'].to_numpy().copy()
    sess1 = tmp_path / 's1.flowsession'
    d0.save_session(str(sess1))
    # Attach a processed sidecar matching the compensated data.
    data_dir = tmp_path / 's1_data'
    data_dir.mkdir()
    sc_path = data_dir / 'sample_1.npz'
    assert write_frame(s0.data, str(sc_path))
    js = json.loads(sess1.read_text(encoding='utf-8'))
    js['samples'][0]['_sidecar'] = 'sample_1.npz'
    sess1.write_text(json.dumps(js), encoding='utf-8')

    # Reopen from sidecar, turn compensation OFF, and save to sess2.
    d1 = Document()
    d1.open_session(str(sess1))
    assert d1._samples[name].sidecar
    assert d1.compensation(name)['on'] is True
    d1.set_compensation(name, False)
    uncomp_vals = d1._samples[name].data.data['FL2-A'].to_numpy().copy()
    assert not np.allclose(uncomp_vals, comp_vals)
    sess2 = tmp_path / 's2.flowsession'
    d1.save_session(str(sess2))

    # Reopen sess2: must hold uncompensated values, and turning comp ON once
    # must recover single-compensated values (not double-compensated!).
    d2 = Document()
    d2.open_session(str(sess2))
    assert d2.compensation(name)['on'] is False
    reopened_uncomp = d2._samples[name].data.data['FL2-A'].to_numpy()
    np.testing.assert_allclose(reopened_uncomp, uncomp_vals, rtol=1e-5, atol=1e-4)

    d2.set_compensation(name, True)
    recomp = d2._samples[name].data.data['FL2-A'].to_numpy()
    np.testing.assert_allclose(recomp, comp_vals, rtol=1e-4, atol=1e-3)


# ── Core cytometry, FCS, gating, interop & stats fixes ───────────────────────


def test_optimize_compensation_decodes_integer_log_pne_controls(tmp_path):
    from openflo.compensation_optimizer import optimize_compensation

    rng = np.random.default_rng(51)
    # 4-decade integer FCS ($DATATYPE=I, $PnR=1024, $PnE=4,1).
    # True linear spillover: FL1 -> FL2 = 0.20, FL2 -> FL1 = 0.05.
    n = 2000
    neg = rng.uniform(1.5, 4.0, n // 2)
    pos = rng.uniform(2000.0, 3000.0, n // 2)

    def enc(lin):
        # Inverse of 1.0 * 10**(4 * x / 1024)
        ch = np.round(np.log10(np.clip(lin, 1.0, 9999.0)) * (1024.0 / 4.0))
        return np.clip(ch, 0, 1022).astype(np.uint16)

    c1_fl1 = np.concatenate([neg, pos])
    c1_fl2 = np.concatenate([rng.uniform(1.5, 4.0, n // 2), 0.20 * pos + 2.0])
    c2_fl1 = np.concatenate([rng.uniform(1.5, 4.0, n // 2), 0.05 * pos + 2.0])
    c2_fl2 = np.concatenate([neg, pos])

    kw = {'$P1E': '4,1', '$P2E': '4,1', '$P1R': '1024', '$P2R': '1024'}
    p1 = _write_synthetic_fcs(
        tmp_path / 'c1.fcs', ['FL1-A', 'FL2-A'],
        np.column_stack([enc(c1_fl1), enc(c1_fl2)]),
        datatype='I', extra_text=kw)
    p2 = _write_synthetic_fcs(
        tmp_path / 'c2.fcs', ['FL1-A', 'FL2-A'],
        np.column_stack([enc(c2_fl1), enc(c2_fl2)]),
        datatype='I', extra_text=kw)

    _chs, mat = optimize_compensation(['FL1-A', 'FL2-A'],
                                      {'FL1-A': p1, 'FL2-A': p2})
    assert abs(mat[0, 1] - 0.20) < 0.02
    assert abs(mat[1, 0] - 0.05) < 0.02


def test_space_padded_pnn_matches_spill_and_compensates(tmp_path):
    from openflo.flow_sample import FlowSample

    rng = np.random.default_rng(52)
    vals = np.column_stack([rng.uniform(100, 1000, 100),
                            rng.uniform(100, 1000, 100)])
    p = _write_synthetic_fcs(
        tmp_path / 'padded.fcs', ['FL1-A  ', ' FL2-A '], vals,
        extra_text={'$SPILLOVER': '2,FL1-A,FL2-A,1,0.15,0,1'})
    s = FlowSample(p)
    assert s.channel_names == ['FL1-A', 'FL2-A']
    s.auto_compensate()
    assert s.is_compensated()


def test_recompensate_handles_guessed_transform_spec():
    from openflo.channel_transforms import guessed_spec
    from openflo.flow_sample import FlowSample

    df = pd.DataFrame({'FL1-A': [0.2, 0.5, 0.8], 'FL2-A': [0.3, 0.6, 0.9]})
    s = FlowSample.from_dataframe(df, name='sample_1')
    s.data_transforms = {'FL1-A': guessed_spec({'method': 'logicle'}),
                         'FL2-A': guessed_spec({'method': 'logicle'})}
    lost = s.recompensate(np.array([[1.0, 0.1], [0.0, 1.0]]),
                          ['FL1-A', 'FL2-A'])
    assert lost == 0
    assert s.is_compensated()


def test_apply_comp_nan_in_one_detector_does_not_blank_unrelated_channel():
    from openflo.flow_sample import FlowSample

    df = pd.DataFrame({
        'FL1-A': [100.0, 200.0],
        'FL2-A': [50.0, 60.0],
        'FL3-A': [np.nan, 40.0],
    })
    s = FlowSample.from_dataframe(df, name='sample_1')
    # FL3-A has zero coupling to FL1-A / FL2-A.
    m = np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    s.manual_compensate(m, ['FL1-A', 'FL2-A', 'FL3-A'])
    assert np.isfinite(s.data['FL1-A'].iloc[0])
    assert np.isfinite(s.data['FL2-A'].iloc[0])
    assert np.isnan(s.data['FL3-A'].iloc[0])


def test_evaluate_gate_on_matches_gate_to_mask_for_float64_and_edge_axes():
    from openflo.flow_sample import FlowSample
    from openflo.gate_eval import gate_to_mask

    # High-offset coordinates where float32 would lose precision.
    base = 10_000_000.0
    df = pd.DataFrame({
        'FL1-A': [base + 0.1, base + 0.5, base + 0.9],
        'FL2-A': [0.5, 0.5, 0.5],
    })
    s = FlowSample.from_dataframe(df, name='sample_1')
    poly = {
        'kind': 'polygon', 'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
        'vertices': [(base + 0.25, 0.0), (base + 0.75, 0.0),
                     (base + 0.75, 1.0), (base + 0.25, 1.0)],
    }
    m_eval = s._evaluate_gate_on(poly, np.arange(len(df)))
    m_ref = gate_to_mask(poly, df)
    np.testing.assert_array_equal(m_eval, m_ref)
    assert m_eval.tolist() == [False, True, False]

    # Curved FlowJo edge_axes polygon must also match gate_to_mask.
    df2 = pd.DataFrame({'FL1-A': [0.0, 0.5, 1.0, 2.0, 5.0],
                        'FL2-A': [0.0, 0.2, 0.5, 1.0, 2.0]})
    s2 = FlowSample.from_dataframe(df2, name='sample_2')
    curved = {
        'kind': 'polygon', 'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
        'vertices': [(0.0, 0.0), (5.0, 0.0), (5.0, 2.5), (0.0, 2.5)],
        'edge_axes': {'x': {'method': 'arcsinh', 'cofactor': 1.0},
                      'y': {'method': 'linear'}},
    }
    np.testing.assert_array_equal(
        s2._evaluate_gate_on(curved, np.arange(len(df2))),
        gate_to_mask(curved, df2))


def test_partial_stat_forms_uses_mad_rcv_default():
    from openflo.gating import population_stats

    df = pd.DataFrame({'FL1-A': [10.0, 12.0, 14.0, 15.0, 16.0, 18.0, 1000.0]})
    full = population_stats(
        'sample_1', df, {}, [], {}, ['FL1-A'], {'rCV'}, ('rCV',),
        stat_forms={'geomean': 'linear', 'rcv': 'mad'}, all_events=True)
    partial = population_stats(
        'sample_1', df, {}, [], {}, ['FL1-A'], {'rCV'}, ('rCV',),
        stat_forms={'geomean': 'linear'}, all_events=True)
    pct = population_stats(
        'sample_1', df, {}, [], {}, ['FL1-A'], {'rCV'}, ('rCV',),
        stat_forms={'geomean': 'linear', 'rcv': 'percentile'}, all_events=True)
    assert partial[0]['rCV FL1-A'] == pytest.approx(full[0]['rCV FL1-A'])
    assert partial[0]['rCV FL1-A'] != pytest.approx(pct[0]['rCV FL1-A'])


def test_quad_corner_moves_renamed_quadrants_geometrically():
    from openflo.gate_coords import quad_corner, set_quadrant_origin
    from openflo.scales import OPEN

    gates = {
        'q1': {'kind': 'rect', 'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
               'x0': 1.0, 'x1': OPEN, 'y0': 2.0, 'y1': OPEN,
               'quad_set': 'qs1', 'name': 'Double positive'},
        'q2': {'kind': 'rect', 'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
               'x0': 1.0, 'x1': OPEN, 'y0': -OPEN, 'y1': 2.0,
               'quad_set': 'qs1', 'name': 'Single X'},
        'q3': {'kind': 'rect', 'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
               'x0': -OPEN, 'x1': 1.0, 'y0': 2.0, 'y1': OPEN,
               'quad_set': 'qs1', 'name': 'Single Y'},
        'q4': {'kind': 'rect', 'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
               'x0': -OPEN, 'x1': 1.0, 'y0': -OPEN, 'y1': 2.0,
               'quad_set': 'qs1', 'name': 'Double negative'},
    }
    assert quad_corner(gates['q1']) == ('x0', 'y0')
    assert quad_corner(gates['q4']) == ('x1', 'y1')
    # None quad_origin_x/y and collapsed finite quadrants must not crash or flip.
    assert quad_corner({**gates['q1'], 'quad_origin_x': None, 'quad_origin_y': None}) == ('x0', 'y0')
    collapsed = {'kind': 'rect', 'x0': 1.0, 'x1': 1.0, 'y0': 2.0, 'y1': 2.0,
                 'quad_origin_x': 1.0, 'quad_origin_y': 2.0, 'name': 'Q--'}
    assert quad_corner(collapsed) == ('x1', 'y1')
    moved = set_quadrant_origin(gates, 'qs1', 3.5, 4.5)
    assert moved == 4
    assert gates['q1']['x0'] == 3.5 and gates['q1']['y0'] == 4.5
    assert gates['q4']['x1'] == 3.5 and gates['q4']['y1'] == 4.5


def test_wsp_unexportable_drops_children_of_filtering_gates_but_keeps_group_children():
    from openflo.gate_text import wsp_unexportable

    gates = {
        'ac': {'kind': 'autoclean', 'parent_id': None, 'name': 'Clean'},
        'child_ac': {'kind': 'rect', 'parent_id': 'ac', 'name': 'UnderClean'},
        'grp': {'kind': 'group', 'parent_id': None, 'name': 'Folder'},
        'child_grp': {'kind': 'rect', 'parent_id': 'grp', 'name': 'UnderFolder'},
    }
    drop = wsp_unexportable(gates)
    assert 'ac' in drop and 'child_ac' in drop
    assert 'grp' in drop and 'child_grp' not in drop


def test_wsp_finite_bound_negative_inf_returns_negative_sentinel():
    from openflo.wsp_reader import _finite_bound

    assert _finite_bound('-INF', 1e12) == -1e12
    assert _finite_bound('INF', 1e12) == 1e12


def test_marker_expression_omits_samples_missing_label_column():
    from openflo.diffexp import marker_expression
    from openflo.flow_sample import FlowSample

    s_ok = FlowSample.from_dataframe(
        pd.DataFrame({'FL1-A': [1.0, 2.0, 3.0], 'cluster': [0, 0, 1]}),
        name='sample_1')
    s_no = FlowSample.from_dataframe(
        pd.DataFrame({'FL1-A': [100.0, 200.0, 300.0]}),
        name='sample_2')
    s_b = FlowSample.from_dataframe(
        pd.DataFrame({'FL1-A': [4.0, 5.0, 6.0], 'cluster': [0, 0, 1]}),
        name='sample_3')
    ga, _gb = marker_expression(
        [s_ok, s_no], [s_b], ['FL1-A'], label_col='cluster', label_value=0)
    assert np.isfinite(ga['FL1-A'][0])
    assert np.isnan(ga['FL1-A'][1])
    assert 'sample_2' in ga.omitted['FL1-A']


def test_rm_anova_identical_groups_returns_nan_f_and_p_one():
    from openflo.stats import _rm_anova

    mat = np.array([[50.1, 60.2, 70.3],
                    [50.1, 60.2, 70.3],
                    [50.1, 60.2, 70.3]])
    f_val, p_val, _df1, _df2 = _rm_anova(mat)
    assert np.isnan(f_val) and p_val == 1.0


def test_pair_key_respects_token_boundaries_and_strips_extension():
    from openflo.group_test_choice import pair_key

    assert pair_key('DayA_subject1.fcs', 'A') == 'daya subject1'
    assert pair_key('A_subject1.fcs', 'A') == 'subject1'
    assert pair_key('B_subject1.fcs', 'B') == 'subject1'


def test_fcs_timestep_equal_btim_etim_returns_none(tmp_path):
    from openflo.fcs_text import fcs_timestep

    fcs = _write_synthetic_fcs(
        tmp_path / 'same_time.fcs', ['Time', 'FL1-A'],
        np.array([[10.0, 1.0], [1000.0, 2.0]]),
        extra_text={'$BTIM': '12:00:00', '$ETIM': '12:00:00'})
    assert fcs_timestep(fcs) is None


def test_autoclean_viability_reads_pns_channel_labels_across_eval_and_stats():
    from openflo.autoclean import autoclean_keep_mask
    from openflo.gate_eval import gate_to_mask
    from openflo.gating import population_stats

    rng = np.random.default_rng(61)
    vals = np.concatenate([rng.normal(1.0, 0.1, 500),
                           rng.normal(6.0, 0.2, 100)])
    df = pd.DataFrame({'FL5-A': vals})
    gate = {'kind': 'autoclean',
            'methods': [{'key': 'viability', 'enabled': True, 'params': {}}]}
    labels = {'FL5-A': 'Live/Dead Zombie'}
    without = autoclean_keep_mask(gate, df)
    with_lbl = autoclean_keep_mask(gate, df, channel_labels=labels)
    assert bool(without.all()) is True
    assert int((~with_lbl).sum()) >= 80
    # Boolean gate over autoclean + population_stats must match autoclean_keep_mask.
    gates = {
        'ac': gate,
        'b': {'kind': 'boolean', 'op': 'and', 'operands': ['ac']},
    }
    bmask = gate_to_mask(gates['b'], df, gates, channel_labels=labels)
    np.testing.assert_array_equal(bmask, with_lbl)
    rows = population_stats(
        'sample_1', df, gates, ['ac', 'b'], labels, ['FL5-A'],
        {'Count'}, ())
    assert rows[0]['Count'] == int(with_lbl.sum())
    assert rows[1]['Count'] == int(with_lbl.sum())


def test_acquisition_qc_mad_outliers_scales_by_mad_to_sd():
    from openflo.acquisition_qc import AcquisitionQC

    # Median=100, MAD=10 -> scaled SD=14.826 -> at threshold=3, cut is 144.48.
    # Value 136 is 3.6 raw MADs (>3, flagged without scaling) but 2.43 SDs (<3).
    vals = np.array(
        [90, 90, 90, 100, 100, 100, 110, 110, 110, 136, 160], dtype=float)
    flags = AcquisitionQC._mad_outliers(vals, threshold=3.0)
    assert bool(flags[-2]) is False
    assert bool(flags[-1]) is True


def test_scoped_numpy_seed_is_deterministic_and_restores_state():
    from openflo.seeds import scoped_numpy_seed

    np.random.seed(12345)
    before = np.random.random(3)
    np.random.seed(12345)
    with scoped_numpy_seed(77):
        a = np.random.random(5)
    with scoped_numpy_seed(77):
        b = np.random.random(5)
    after = np.random.random(3)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(before, after)


# ── Desktop UI & visualization regressions ───────────────────────────────────


def test_dark_ttk_interactive_and_disabled_states(monkeypatch):
    monkeypatch.setenv('MPLBACKEND', 'Agg')
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except Exception:  # noqa: BLE001 - headless fallback handled by gui_unavailable
        gui_unavailable('no Tk display')
    root.withdraw()
    from openflo.theme import THEMES, current_palette, set_active_palette
    prev_pal = current_palette()
    try:
        from tkinter import ttk

        from openflo.ui_style import apply_theme

        for mode in ('dark', 'midnight'):
            pal = apply_theme(root, mode)
            style = ttk.Style(root)
            for st in ('Toolbutton', 'TMenubutton', 'TButton',
                       'TCombobox', 'TSpinbox'):
                active_bg = style.lookup(st, 'background', ('active',))
                assert active_bg == pal['active'], (mode, st, active_bg)
            dis_fg = style.lookup('TButton', 'foreground', ('disabled',))
            en_fg = style.lookup('TButton', 'foreground')
            assert dis_fg == pal['muted'] and dis_fg != en_fg
            assert style.lookup('TScale', 'troughcolor') == pal['trough']
            assert style.lookup('Toolbutton', 'background', ('selected',)) == pal['accent']
            assert style.lookup('Toolbutton', 'foreground', ('selected',)) == pal['accfg']
            assert pal['bg'] == THEMES[mode]['bg']
    finally:
        set_active_palette(prev_pal)
        root.destroy()


def test_live_theme_switch_and_legend_title_dark_mode(monkeypatch):
    import importlib.util

    monkeypatch.setenv('MPLBACKEND', 'Agg')
    from matplotlib.figure import Figure

    from openflo.theme import (
        THEMES,
        _dark_for_save,
        current_palette,
        set_active_palette,
        theme_figure_dark,
    )

    fig = Figure()
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], label='series_1')
    leg = ax.legend(title='Legend title')
    orig_color = leg.get_title().get_color()
    undark = _dark_for_save(fig)
    assert leg.get_title().get_color() == THEMES['midnight']['plot_fg']
    undark()
    assert leg.get_title().get_color() == orig_color
    theme_figure_dark(fig)
    assert leg.get_title().get_color() == THEMES['midnight']['plot_fg']

    tk = pytest.importorskip('tkinter')
    try:
        tk.Tk().destroy()
    except Exception:  # noqa: BLE001 - headless fallback handled by gui_unavailable
        gui_unavailable('no Tk display')
    audit_py = os.path.join(
        os.path.dirname(__file__), '..', 'scripts', 'theme_audit.py')
    spec = importlib.util.spec_from_file_location('theme_audit_mod', audit_py)
    assert spec is not None and spec.loader is not None
    theme_audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(theme_audit)

    prev_pal = current_palette()
    try:
        assert theme_audit.audit_live_switch('light', 'midnight') == []
        assert theme_audit.audit_offenders('dark') == []
    finally:
        set_active_palette(prev_pal)


def test_multi_monitor_fit_window_preserves_secondary_monitor(monkeypatch):
    monkeypatch.setenv('MPLBACKEND', 'Agg')
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except Exception:  # noqa: BLE001 - headless fallback handled by gui_unavailable
        gui_unavailable('no Tk display')
    root.withdraw()
    try:
        from openflo.tool_window import fit_window

        monkeypatch.setattr(tk.Misc, 'winfo_screenwidth', lambda self: 1366)
        monkeypatch.setattr(tk.Misc, 'winfo_screenheight', lambda self: 768)
        top = tk.Toplevel(root)
        top.geometry('400x300')
        top.update_idletasks()
        # Fake anchor sitting wholly on Monitor 2 to the right of Monitor 1.
        anchor = SimpleNamespace(
            winfo_viewable=lambda: True,
            winfo_rootx=lambda: 1600, winfo_rooty=lambda: 100,
            winfo_width=lambda: 800, winfo_height=lambda: 600,
        )
        res = fit_window(top, anchor=anchor)
        assert res is not None
        _w, _h, x, _y = res
        assert x >= 1366, f"dialog pulled back onto monitor 1: x={x}"
    finally:
        root.destroy()


def test_slider_drag_coalesces_undo_checkpoints(monkeypatch):
    from openflo.editor_slider import SliderMixin

    class _DummyVar:
        def __init__(self, v):
            self._v = v

        def get(self):
            return self._v

    class _DummyEditor(SliderMixin):
        def __init__(self):
            self._slider_updating = False
            self._slider_channel = 'FL1-A'
            self.slider_kind_var = _DummyVar('threshold')
            self.slider_lo = _DummyVar(0.2)
            self.slider_hi = _DummyVar(0.8)
            self.checkpoints = 0
            self.commits = 0
            self.refreshes = 0

        def _update_slider_ui(self):
            pass

        def _add_gate(self, gate, checkpoint=True):
            self.commits += 1
            if checkpoint:
                self.checkpoints += 1
            return 'g1'

        def _refresh_gate_list(self):
            self.refreshes += 1

        def _redraw_only_gates(self):
            pass

        def _filters_to_gated(self):
            return False

    ed = _DummyEditor()
    for _ in range(20):
        ed._on_slider_lo()
    ed._on_slider_release()
    assert ed.commits == 20
    assert ed.checkpoints == 1
    assert ed.refreshes == 1
    # Next drag gesture takes a fresh checkpoint.
    ed._on_slider_lo()
    ed._on_slider_release()
    assert ed.checkpoints == 2


def test_voltage_dialog_close_mid_run_releases_busy_counter(monkeypatch):
    monkeypatch.setenv('MPLBACKEND', 'Agg')
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except Exception:  # noqa: BLE001 - headless fallback handled by gui_unavailable
        gui_unavailable('no Tk display')
    root.withdraw()
    try:
        import openflo.ui_voltage as uv

        busy = [0]
        root._begin_busy = lambda _msg='': busy.__setitem__(0, busy[0] + 1)
        root._end_busy = lambda: busy.__setitem__(0, busy[0] - 1)
        # Stub run_async so the background thread never completes before destroy.
        monkeypatch.setattr(uv, 'run_async', lambda *a, **k: None)

        dlg = uv.VoltageDialog(root)
        dlg._paths = ['fake.fcs']
        dlg._chan_lookup = {'FL1-A': 'FL1-A'}
        dlg._channel_var.set('FL1-A')
        dlg._run()
        assert busy[0] == 1
        dlg.destroy()
        root.update_idletasks()
        assert busy[0] == 0
    finally:
        root.destroy()


# ── Document/RPC persistence & event-cap regressions ─────────────────────────


def test_document_rpc_enforces_max_events_on_session_and_wsp(tmp_path):
    from openflo import document_rpc as rpc
    from openflo.document import Document
    from openflo.session_sidecar import write_frame

    rng = np.random.default_rng(71)
    small_fcs = _write_synthetic_fcs(
        tmp_path / 'small.fcs', ['FL1-A', 'FL2-A'],
        rng.uniform(10, 1000, (30, 2)))
    fcs_path = _write_synthetic_fcs(
        tmp_path / 'big.fcs', ['FL1-A', 'FL2-A'],
        rng.uniform(10, 1000, (300, 2)))
    doc = Document()
    doc.open_fcs(small_fcs)
    name = doc.open_fcs(fcs_path)
    sess = tmp_path / 's.flowsession'
    doc.save_session(str(sess))
    wsp = tmp_path / 'w.wsp'
    doc.export_wsp(str(wsp))

    # Multi-sample open_session rejects atomically (small sample 1 not left loaded).
    r = rpc.DocumentRpc(max_events=100)
    rep = r.handle({'id': 1, 'method': 'open_session', 'args': {'path': str(sess)}})
    assert rep['ok'] is False and rep['error']['type'] == 'TooManyEvents'
    assert r.doc.samples() == []

    # Sidecar (.npz) in open_session rejected above cap.
    d_dir = tmp_path / 's_data'
    d_dir.mkdir()
    assert write_frame(doc._samples[name].data.data, str(d_dir / 'big.npz'))
    js = json.loads(sess.read_text(encoding='utf-8'))
    js['samples'][1]['_sidecar'] = 'big.npz'
    sess.write_text(json.dumps(js), encoding='utf-8')
    rep_sc = r.handle({'id': 2, 'method': 'open_session', 'args': {'path': str(sess)}})
    assert rep_sc['ok'] is False and rep_sc['error']['type'] == 'TooManyEvents'
    assert r.doc.samples() == []

    # FlowJo .wsp import rejected above cap.
    rep_wsp = r.handle({'id': 3, 'method': 'import_wsp', 'args': {'path': str(wsp)}})
    assert rep_wsp['ok'] is False and rep_wsp['error']['type'] == 'TooManyEvents'


def test_document_records_audit_trail_for_gates_and_comp(tmp_path):
    from openflo.document import Document

    rng = np.random.default_rng(72)
    fcs_path = _write_synthetic_fcs(
        tmp_path / 'sample_1.fcs', ['FL1-A', 'FL2-A'],
        rng.uniform(100, 5000, (120, 2)),
        extra_text={'$SPILLOVER': '2,FL1-A,FL2-A,1,0.1,0,1'})
    doc = Document()
    name = doc.open_fcs(fcs_path)
    g = doc.add_gate(name, {'kind': 'threshold', 'channel': 'FL1-A', 'value': 0.5})
    doc.update_gate(name, g['id'], {'kind': 'threshold', 'channel': 'FL1-A', 'value': 0.6})
    doc.set_compensation(name, False)
    doc.delete_gate(name, g['id'])
    sess = tmp_path / 'audit.flowsession'
    doc.save_session(str(sess))
    saved = json.loads(sess.read_text(encoding='utf-8'))
    actions = [e['action'] for e in saved['audit']]
    assert actions == ['gate.add', 'gate.update', 'comp.set', 'gate.delete']


# ── Security, Table Export, and Update fixes ─────────────────────────────────


def test_table_export_neutralizes_formulas_but_keeps_negative_numbers(tmp_path):
    import io

    from openflo import table_export as te
    from openflo.session_sidecar import write_sidecar_csv_to

    assert te.format_cell('=SUM(A1:A2)') == "'=SUM(A1:A2)"
    assert te.format_cell('+cmd|calc!A0') == "'+cmd|calc!A0"
    assert te.format_cell('+1_000') == "'+1_000"
    assert te.format_cell('-1+2') == "'-1+2"
    assert te.format_cell('@SUM(1,1)') == "'@SUM(1,1)"
    assert te.format_cell('\t=1+1') == "'\t=1+1"
    # A spreadsheet ignores leading spaces, so ' =1+1' is a formula too.
    assert te.format_cell(' =1+1') == "' =1+1"
    assert te.format_cell('  @SUM(1,1)') == "'  @SUM(1,1)"
    # Negative numeric values and strings remain untouched.
    assert te.format_cell(-12.5) == '-12.5'
    assert te.format_cell(-12.5, ',') == '-12,5'
    assert te.format_cell('-1e-05') == '-1e-05'

    # DictWriter.writeheader() neutralizes formula-like column names.
    buf = io.StringIO()
    dw = te.StyledCsvWriter(buf, style='standard', fieldnames=['=H', 'Val'])
    dw.writeheader()
    dw.writerow({'=H': '=1+1', 'Val': -2.5})
    lines = buf.getvalue().splitlines()
    assert lines[0] == "'=H,Val" and lines[1] == "'=1+1,-2.5"

    # Workbook & frame exports neutralize headers, Categorical cells, and About.
    df = pd.DataFrame({
        '=Header': ['=1+1', 'sample_1'],
        'Cat': pd.Categorical(['+evil', 'ok']),
        'Val': [-3.5, 4.2],
    })
    book = tmp_path / 'safe.xlsx'
    te.write_workbook(str(book), {'Sheet1': df}, about={'Note': '=HYPERLINK("x")'})
    back = pd.read_excel(book, sheet_name=None)
    assert list(back['Sheet1'].columns)[0] == "'=Header"
    assert back['Sheet1']["'=Header"].iloc[0] == "'=1+1"
    assert back['Sheet1']['Cat'].iloc[0] == "'+evil"
    assert back['Sheet1']['Val'].iloc[0] == -3.5
    assert back['About']['Value'].iloc[0] == '\'=HYPERLINK("x")'

    # Internal legacy CSV sidecars must NOT quote/corrupt column or cell strings.
    raw_buf = io.BytesIO()
    write_sidecar_csv_to(df, raw_buf)
    reloaded = pd.read_csv(io.BytesIO(raw_buf.getvalue()))
    assert list(reloaded.columns)[0] == '=Header'
    assert reloaded['Cat'].iloc[0] == '+evil'


def test_table_export_locale_decimal_mark_is_env_based_and_thread_safe(monkeypatch):
    import locale

    from openflo import table_export as te

    def _forbid(*_a, **_k):
        raise AssertionError("locale.setlocale must not be called")

    monkeypatch.setattr(locale, 'setlocale', _forbid)
    monkeypatch.setenv('LC_ALL', 'de_DE.UTF-8')
    assert te._locale_decimal_mark() == ','
    monkeypatch.setenv('LC_ALL', 'en_US.UTF-8')
    assert te._locale_decimal_mark() == '.'
    monkeypatch.setenv('LC_ALL', 'de_CH.UTF-8')
    assert te._locale_decimal_mark() == '.'


def test_csvs_to_workbook_reads_semicolon_locale_csvs(tmp_path):
    from openflo import table_export as te

    df = pd.DataFrame({'Sample': ['sample_1', 'sample_2'], 'Mean': [1.25, 2.75]})
    te.write_frame_csv(str(tmp_path / 'stats.csv'), df, style='semicolon')
    book = tmp_path / 'all.xlsx'
    inc, skipped = te.csvs_to_workbook(str(tmp_path), str(book))
    assert inc == ['stats.csv'] and skipped == []
    back = pd.read_excel(book, sheet_name='stats')
    assert list(back.columns) == ['Sample', 'Mean']
    np.testing.assert_allclose(back['Mean'].to_numpy(), [1.25, 2.75])


def test_update_pins_pip_ref_and_updates_clean_orphan_mirror_snapshots(tmp_path, monkeypatch):
    from openflo import update

    cmd = update.update_command(kind='pip', ref='v3.2.0')
    assert cmd[-1].endswith('.git@v3.2.0')

    # Simulate a clean clone of an orphan public mirror whose remote force-pushed
    # a brand-new unrelated single-commit snapshot.
    for k, v in (('GIT_AUTHOR_NAME', 't'), ('GIT_AUTHOR_EMAIL', 't'),
                 ('GIT_COMMITTER_NAME', 't'), ('GIT_COMMITTER_EMAIL', 't')):
        monkeypatch.setenv(k, v)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')

    def _git(cwd, *args):
        return subprocess.run(['git', '-C', str(cwd), *args],
                              capture_output=True, text=True, check=True).stdout.strip()

    bare = tmp_path / 'pub.git'
    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'main', str(bare)], check=True)
    pub = tmp_path / 'pub_work'
    subprocess.run(['git', 'clone', '-q', str(bare), str(pub)], check=True)
    _git(pub, 'checkout', '-q', '-b', 'main')
    (pub / 'ver.txt').write_text('v1', encoding='utf-8')
    _git(pub, 'add', 'ver.txt')
    _git(pub, 'commit', '-q', '-m', 'snapshot 1')
    _git(pub, 'push', '-q', 'origin', 'main')

    co = tmp_path / 'user_co'
    subprocess.run(['git', 'clone', '-q', str(bare), str(co)], check=True)

    # Maintainer force-pushes a fresh orphan snapshot.
    _git(pub, 'checkout', '-q', '--orphan', 'snap2')
    (pub / 'ver.txt').write_text('v2', encoding='utf-8')
    _git(pub, 'add', 'ver.txt')
    _git(pub, 'commit', '-q', '-m', 'snapshot 2')
    new_sha = _git(pub, 'rev-parse', 'HEAD')
    _git(pub, 'push', '-q', '--force', 'origin', 'HEAD:main')

    ok, msg = update._run_git_update(str(co))
    assert ok, msg
    assert _git(co, 'rev-parse', 'HEAD') == new_sha
    assert (co / 'ver.txt').read_text(encoding='utf-8') == 'v2'


def _orphan_world(tmp_path, monkeypatch):
    """A bare public mirror holding one snapshot commit, and a user's clone
    of it. Returns (git, pub, co): pub pushes the mirror's next snapshot."""
    for k in ('GIT_AUTHOR_NAME', 'GIT_AUTHOR_EMAIL', 'GIT_COMMITTER_NAME',
              'GIT_COMMITTER_EMAIL'):
        monkeypatch.setenv(k, 't')
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')

    def git(cwd, *args):
        return subprocess.run(['git', '-C', str(cwd), *args],
                              capture_output=True, text=True,
                              check=True).stdout.strip()

    bare = tmp_path / 'pub.git'
    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'main', str(bare)],
                   check=True)
    pub = tmp_path / 'pub_work'
    subprocess.run(['git', 'clone', '-q', str(bare), str(pub)], check=True,
                   capture_output=True)
    git(pub, 'checkout', '-q', '-b', 'main')
    (pub / 'ver.txt').write_text('v1', encoding='utf-8')
    git(pub, 'add', 'ver.txt')
    git(pub, 'commit', '-q', '-m', 'snapshot 1')
    git(pub, 'push', '-q', 'origin', 'main')
    co = tmp_path / 'user_co'
    subprocess.run(['git', 'clone', '-q', str(bare), str(co)], check=True,
                   capture_output=True)
    return git, pub, co


def _push_snapshot(git, pub, commits=1):
    """Force-push a new history to the mirror: an orphan root with
    ``commits - 1`` more commits on it (1 = a release snapshot)."""
    git(pub, 'checkout', '-q', '--orphan', f'snap{commits}')
    for i in range(commits):
        (pub / 'ver.txt').write_text(f'v2.{i}', encoding='utf-8')
        git(pub, 'add', 'ver.txt')
        git(pub, 'commit', '-q', '-m', f'snapshot 2 part {i}')
    git(pub, 'push', '-q', '--force', 'origin', 'HEAD:main')


@pytest.mark.parametrize('work', ['tracked edit', 'staged new file',
                                  'local commit', 'mirror history not one commit'])
def test_orphan_snapshot_update_refuses_and_keeps_the_users_work(
        tmp_path, monkeypatch, work):
    """The orphan-snapshot reset only follows a CLEAN checkout from one
    snapshot to the next. Each guard, alone: a tracked edit, a staged file,
    a commit of the user's own on the snapshot, and a mirror history that is
    not a single snapshot commit each refuse the update and change nothing."""
    from openflo import update

    git, pub, co = _orphan_world(tmp_path, monkeypatch)
    if work == 'tracked edit':
        (co / 'ver.txt').write_text('my edit', encoding='utf-8')
    elif work == 'staged new file':
        (co / 'new.txt').write_text('staged', encoding='utf-8')
        git(co, 'add', 'new.txt')
    elif work == 'local commit':
        (co / 'mine.txt').write_text('my work', encoding='utf-8')
        git(co, 'add', 'mine.txt')
        git(co, 'commit', '-q', '-m', 'mine')
    head = git(co, 'rev-parse', 'HEAD')
    files = {p.name: p.read_text(encoding='utf-8')
             for p in co.iterdir() if p.is_file()}
    _push_snapshot(git, pub,
                   commits=2 if work == 'mirror history not one commit' else 1)
    ok, msg = update._run_git_update(str(co))
    assert not ok, msg
    assert git(co, 'rev-parse', 'HEAD') == head
    assert {p.name: p.read_text(encoding='utf-8')
            for p in co.iterdir() if p.is_file()} == files


# ── XML entity prolog guards (UTF-16, >1 MiB prolog, DiVa, Gating-ML, WSP) ──


def test_xml_entity_guard_blocks_utf16_long_prolog_diva_gatingml_and_wsp_writer(
        tmp_path):
    from openflo.diva_reader import is_diva_xml, parse_diva
    from openflo.exceptions import WspParseError
    from openflo.gatingml import is_gatingml, read_gatingml
    from openflo.wsp_reader import WspReader, xml_file_prolog
    from openflo.wsp_writer import WspWriter

    # 1. UTF-16-LE with internal entity declaration.
    diva_utf16 = tmp_path / 'diva_u16.xml'
    diva_utf16.write_bytes(
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE bdfacs [<!ENTITY a "x">]><bdfacs/>'.encode('utf-16'))
    has_ent, root_tag = xml_file_prolog(str(diva_utf16))
    assert has_ent is True and root_tag is None
    assert is_diva_xml(str(diva_utf16)) is False
    with pytest.raises(WspParseError, match='entity'):
        parse_diva(str(diva_utf16))

    gml_utf16 = tmp_path / 'gml_u16.xml'
    gml_utf16.write_bytes(
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE Gating-ML [<!ENTITY a "x">]><Gating-ML/>'.encode('utf-16'))
    with pytest.warns(DeprecationWarning):
        assert is_gatingml(str(gml_utf16)) is False
    with pytest.raises(ValueError, match='entity'):
        read_gatingml(str(gml_utf16))

    # 2. >1 MiB comment padding before DOCTYPE entity declaration.
    pad = '<!--' + ('a' * 1_100_000) + '-->'
    wsp_long = tmp_path / 'long_prolog.wsp'
    wsp_long.write_text(
        '<?xml version="1.0"?>' + pad
        + '<!DOCTYPE Workspace [<!ENTITY b "y">]><Workspace/>',
        encoding='utf-8')
    assert xml_file_prolog(str(wsp_long))[0] is True
    with pytest.raises(WspParseError, match='entity'):
        WspReader(str(wsp_long))

    # 3. WspWriter rejects raw flowjo_ellipse XML containing entity declarations.
    w = WspWriter()
    w.add_sample(
        name='sample_1', fcs_path='sample_1.fcs', channels=['FL1-A', 'FL2-A'],
        gates=[{
            'id': 'g1', 'name': 'ell', 'kind': 'flowjo_ellipse', 'parent_id': None,
            'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
            'flowjo': {'xml': '<!DOCTYPE x [<!ENTITY z "q">]><EllipsoidGate/>'},
        }],
    )
    with pytest.raises(ValueError, match='entity'):
        w.write(str(tmp_path / 'out.wsp'))


# ── Project archive corrupt / oversized manifest ─────────────────────────────


def test_project_archive_read_manifest_turns_bad_zip_crc_into_archive_error(
        tmp_path):
    import zipfile

    from openflo.project_archive import (
        MANIFEST,
        MAX_MANIFEST_BYTES,
        ProjectArchiveError,
        check_project_archive,
    )

    bad_crc = tmp_path / 'bad_crc.flowproject'
    with zipfile.ZipFile(bad_crc, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(MANIFEST, json.dumps({'format': 'openflo-project'}))
    raw = bytearray(bad_crc.read_bytes())
    # Corrupt a byte inside the compressed entry payload so CRC check fails.
    pos = raw.find(MANIFEST.encode('ascii')) + len(MANIFEST) + 2
    raw[pos] ^= 0xFF
    bad_crc.write_bytes(bytes(raw))
    with zipfile.ZipFile(bad_crc, 'r') as zf:
        with pytest.raises(ProjectArchiveError, match='unreadable'):
            check_project_archive(zf, str(bad_crc))

    huge = tmp_path / 'huge_manifest.flowproject'
    with zipfile.ZipFile(huge, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(MANIFEST, ' ' * (MAX_MANIFEST_BYTES + 128))
    with zipfile.ZipFile(huge, 'r') as zf:
        with pytest.raises(ProjectArchiveError, match='too large'):
            check_project_archive(zf, str(huge))


# ── Boolean cycle base identity guard ────────────────────────────────────────


def test_unnamed_cyclic_boolean_gate_base_identity_does_not_recurse():
    from openflo.gating import _gate_base_identity

    gates = {
        'b1': {'id': 'b1', 'kind': 'boolean', 'op': 'AND',
               'operands': ['b2'], 'parent_id': None},
        'b2': {'id': 'b2', 'kind': 'boolean', 'op': 'NOT',
               'operands': ['b1'], 'parent_id': None},
    }
    ident = _gate_base_identity(gates, 'b1', {})
    assert isinstance(ident, str)
    assert 'cycle' in ident


# ── Debarcoding second-pass empty-slot protection ────────────────────────────


def test_debarcode_second_pass_does_not_amplify_empty_noise_slot():
    from openflo.debarcode import BarcodeKey, debarcode

    rng = np.random.default_rng(7)
    key = BarcodeKey(
        channels=('B1', 'B2', 'B3', 'B4', 'B5', 'B6'),
        samples=('s1', 's2', 's3_dim', 'empty_slot'),
        codes=np.array([
            [1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1],
            [1, 1, 0, 1, 0, 0],
            [1, 0, 0, 1, 0, 1],
        ], dtype=int),
    )
    # s1 and s2 bright, s3_dim dimmer (rescued by second pass), plus unstained noise
    # (NO empty_slot cells).
    s1 = np.hstack([rng.normal(5.0, 0.3, (400, 3)), rng.normal(0.05, 0.03, (400, 3))])
    s2 = np.hstack([rng.normal(0.05, 0.03, (400, 3)), rng.normal(5.0, 0.3, (400, 3))])
    s3_dim = np.column_stack([
        rng.normal(1.8, 0.15, 400), rng.normal(1.8, 0.15, 400),
        rng.normal(0.05, 0.03, 400), rng.normal(1.8, 0.15, 400),
        rng.normal(0.05, 0.03, 400), rng.normal(0.05, 0.03, 400),
    ])
    noise = np.clip(rng.normal(0.08, 0.06, (800, 6)), 0.0, 0.5)
    vals = np.vstack([s1, s2, s3_dim, noise])

    res = debarcode(vals, key, cutoff=0.3, second_pass=True)
    y = res.yields()
    assert y['s1'] >= 390
    assert y['s2'] >= 390
    assert y['s3_dim'] >= 390
    assert y['empty_slot'] == 0


# ── Gating-ML eager validation & custom_info ─────────────────────────────────


def test_gatingml_validates_transforms_eagerly_and_ignores_custom_info(tmp_path):
    from openflo.gatingml import _export_scale, _gml_inverse, read_gatingml

    with pytest.raises(ValueError, match='missing'):
        _gml_inverse({'kind': 'flin', 'params': {'T': 262144.0}})
    with pytest.raises(ValueError, match='M > 0'):
        _gml_inverse({'kind': 'flog', 'params': {'T': 262144.0, 'M': 0.0}})
    with pytest.raises(ValueError, match='out-of-domain'):
        _gml_inverse({'kind': 'logicle',
                      'params': {'T': 262144.0, 'M': 4.5, 'W': -0.5, 'A': 0.0}})
    with pytest.raises(ValueError, match='cofactor'):
        _export_scale({'method': 'asinh', 'cofactor': 0.0})

    xml = tmp_path / 'custom_info.xml'
    xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gating:Gating-ML xmlns:gating="http://www.isac-net.org/std/Gating-ML/v2.0/gating"'
        ' xmlns:data-type="http://www.isac-net.org/std/Gating-ML/v2.0/datatypes"'
        ' xmlns:transforms="http://www.isac-net.org/std/Gating-ML/v2.0/transformations">\n'
        '  <transforms:transformation transforms:id="t_lin">\n'
        '    <transforms:flin transforms:T="1000" transforms:A="0"/>\n'
        '    <data-type:custom_info><note>meta</note></data-type:custom_info>\n'
        '  </transforms:transformation>\n'
        '  <gating:RectangleGate gating:id="g1">\n'
        '    <gating:dimension gating:min="0.2" gating:max="0.8"'
        ' gating:compensation-ref="uncompensated" gating:transformation-ref="t_lin">\n'
        '      <data-type:fcs-dimension data-type:name="FL1-A"/>\n'
        '    </gating:dimension>\n'
        '  </gating:RectangleGate>\n'
        '</gating:Gating-ML>\n',
        encoding='utf-8')
    gates, notes = read_gatingml(str(xml), raw=False)
    assert len(gates) == 1 and not notes
    assert gates[0]['lo'] == pytest.approx(200.0)
    assert gates[0]['hi'] == pytest.approx(800.0)


# ── Dark-mode White / Translucent figure exports ─────────────────────────────


def test_dark_figure_white_and_translucent_exports_recolor_light_and_restore():
    import io

    from matplotlib.colors import to_hex
    from matplotlib.figure import Figure
    from PIL import Image

    from openflo.theme import (
        THEME_ALL_DARK,
        THEMES,
        _is_dark,
        savefig_background,
        theme_figure_dark,
    )

    fig = Figure(figsize=(3, 2), dpi=50)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], label='series')
    ax.set_xlabel('FL1-A')
    ax.set_title('Dark preview')
    ax.text(0.5, 0.5, 'note', color=THEMES[THEME_ALL_DARK]['plot_fg'])
    ax.legend(title='Legend')
    theme_figure_dark(fig)

    for bg in ('White', 'Translucent'):
        seen = []
        real_save = fig.savefig

        def _spy(*a, _rs=real_save, _seen=seen, **k):
            leg = ax.get_legend()
            _seen.append((
                to_hex(ax.xaxis.label.get_color()),
                to_hex(ax.texts[0].get_color()),
                to_hex(leg.get_title().get_color()),
                to_hex(ax.get_facecolor()),
            ))
            return _rs(*a, **k)

        fig.savefig = _spy
        buf = io.BytesIO()
        try:
            savefig_background(fig, buf, background=bg, dpi=50, tight=False,
                               fmt='png')
        finally:
            del fig.savefig

        assert len(seen) == 1
        xlabel_c, text_c, leg_title_c, ax_fc = seen[0]
        assert _is_dark(xlabel_c) and _is_dark(text_c) and _is_dark(leg_title_c)
        assert not _is_dark(ax_fc)
        if bg == 'White':
            arr = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGBA'))
            assert tuple(arr[0, 0]) == (255, 255, 255, 255)
        # Dark preview is fully restored after save.
        assert _is_dark(to_hex(fig.get_facecolor()))
        assert _is_dark(to_hex(ax.get_facecolor()))
        assert not _is_dark(to_hex(ax.xaxis.label.get_color()))


# ── Tall dialogs are resizable and scrollable with pinned buttons ────────────


def test_tall_dialogs_are_resizable_and_scroll_with_buttons_visible():
    import tkinter as tk
    from tkinter import ttk

    from openflo.ui_comp import OptimizeCompensationDialog
    from openflo.ui_layout_dialogs import ItemDialog, LayerColorsDialog
    from openflo.ui_spectral_unmix import SpectralUnmixDialog
    from tests.conftest import editor_or_skip

    root, ed = editor_or_skip()
    try:
        def _has_scrolled_canvas(win):
            stack = [win]
            has_cv = has_sb = False
            while stack:
                w = stack.pop()
                if isinstance(w, tk.Canvas):
                    has_cv = True
                elif isinstance(w, ttk.Scrollbar):
                    has_sb = True
                stack.extend(w.winfo_children())
            return has_cv and has_sb

        # 1. SpectralUnmixDialog (25 samples)
        sd = SpectralUnmixDialog(
            ed, [f'sample_{i}' for i in range(25)],
            ['FL1-A', 'FL2-A', 'FL3-A'], lambda *a, **k: None)
        assert sd.resizable() == (1, 1) and _has_scrolled_canvas(sd)
        sd.destroy()

        # 2. OptimizeCompensationDialog (24 channels)
        cd = OptimizeCompensationDialog(
            ed, [f'FL{i}-A' for i in range(1, 25)], lambda *a, **k: None)
        assert cd.resizable() == (1, 1) and _has_scrolled_canvas(cd)
        cd.destroy()

        # 3. ItemDialog and LayerColorsDialog (35 layers)
        host = tk.Toplevel(ed)
        host.ed = ed  # type: ignore[attr-defined]
        host._sample = lambda: None  # type: ignore[attr-defined]
        it_dlg = ItemDialog(
            host, {'kind': 'plot', 'x': 'FL1-A', 'y': 'FL2-A'},
            [('all', 'All events')], lambda *a, **k: None)
        assert it_dlg.resizable() == (1, 1) and _has_scrolled_canvas(it_dlg)
        it_dlg.destroy()
        host.destroy()

        lc_dlg = LayerColorsDialog(
            ed, [(f'l{i}', f'Layer {i}', '#336699') for i in range(35)],
            {}, lambda *a, **k: None)
        assert lc_dlg.resizable() == (1, 1) and _has_scrolled_canvas(lc_dlg)
        lc_dlg.destroy()
    finally:
        root.destroy()


# ── Worker-thread state snapshots & dark HTML report ─────────────────────────


def test_background_workers_snapshot_editor_state_on_tk_thread(
        tmp_path, monkeypatch):
    from matplotlib.colors import to_hex

    from openflo import editor_export
    from openflo.flow_sample import FlowSample
    from openflo.theme import _is_dark, theme_figure_dark
    from tests.conftest import editor_or_skip

    root, ed = editor_or_skip()
    try:
        fcs_path = _write_synthetic_fcs(
            tmp_path / 'sample_1.fcs', ['FL1-A', 'FL2-A'],
            np.column_stack([np.linspace(100, 10000, 60),
                             np.linspace(200, 8000, 60)]))
        s = FlowSample(fcs_path)
        s.apply_transform()
        ed._samples['sample_1'] = s
        ed._sample_order = ['sample_1']
        ed._active_sample = 'sample_1'
        ed._sample_gates['sample_1'] = {
            'g1': {'id': 'g1', 'name': 'Pos', 'kind': 'rect',
                   'x_channel': 'FL1-A', 'y_channel': 'FL2-A',
                   'x0': 0.1, 'x1': 0.9, 'y0': 0.1, 'y1': 0.9,
                   'parent_id': None, 'color': '#e6194b'},
        }
        ed._sample_gate_order['sample_1'] = ['g1']
        ed._sample_plot_enabled['sample_1'] = True
        ed._channel_transform = {'FL1-A': 'logicle', 'FL2-A': 'logicle'}

        # Dark preview figure: _export_report must recolor light for HTML & restore dark.
        theme_figure_dark(ed.fig)
        captured = []
        monkeypatch.setattr(
            ed, 'run_async',
            lambda work, on_done=None, on_error=None, **k: captured.append(
                (work, on_done, on_error)))

        # 1. HTML report snapshot survives clearing live dicts before worker runs.
        rep = tmp_path / 'report.html'
        monkeypatch.setattr(editor_export.filedialog, 'asksaveasfilename',
                            lambda **k: str(rep))
        ed._export_report()
        assert _is_dark(to_hex(ed.fig.get_facecolor()))
        rep_work, _rep_done, _ = captured.pop()

        # 2. WSP export snapshot survives mutating live dicts before worker runs.
        wsp_out = tmp_path / 'out.wsp'
        monkeypatch.setattr(editor_export.filedialog, 'asksaveasfilename',
                            lambda **k: str(wsp_out))
        monkeypatch.setattr(editor_export, 'wsp_copy_fcs_enabled', lambda: False)
        ed._export_flowjo_wsp()
        wsp_work, _wsp_done, _ = captured.pop()

        # 3. _apply_channel_transforms snapshots old_transforms before worker runs.
        s_plain = SimpleNamespace(data=s.data.copy(), data_transforms=None)
        ed._samples['sample_plain'] = s_plain
        ed._apply_channel_transforms({'FL1-A': 'linear'})
        tr_work, _tr_done, _ = captured.pop()

        # Now clear/mutate live editor state BEFORE any background worker executes!
        ed._samples.clear()
        ed._sample_order.clear()
        ed._sample_gates.clear()
        ed._channel_transform['FL1-A'] = 'linear'

        assert rep_work() >= 2
        assert rep.is_file() and 'sample_1' in rep.read_text(encoding='utf-8')

        res = wsp_work()
        assert res[0] == 1 and wsp_out.is_file()

        tr_out = tr_work()
        # Used snapshotted 'logicle' (not mutated 'linear') to invert s_plain.
        assert ('sample_plain', 'FL1-A') in tr_out
        assert np.nanmax(tr_out[('sample_plain', 'FL1-A')]) > 100.0
    finally:
        root.destroy()


# ── safe_colors & CLI / GUI plot style parity ────────────────────────────────


def test_safe_colors_and_cli_gui_plot_style_parity(tmp_path, monkeypatch):
    from matplotlib.colors import to_hex
    from matplotlib.figure import Figure

    from openflo import cli_plots, prefs
    from openflo.cluster_labels import GATE_PALETTE
    from openflo.flow_experiment import FlowExperiment
    from openflo.flow_sample import (
        FlowSample,
        categorical_cmap,
        default_palette,
        set_default_palette,
    )
    from openflo.group_palettes import SAFE_GATE_COLORS
    from tests.conftest import editor_or_skip

    # 1. Library FlowSample.plot(color_by='cluster') & compare_conditions honor default_palette().
    prev = default_palette()
    try:
        set_default_palette('Set2')
        assert default_palette() == 'Set2'
        df = pd.DataFrame({
            'FL1-A': np.linspace(0, 1, 30),
            'FL2-A': np.linspace(0, 1, 30),
            'cluster': [-1] * 5 + [0] * 12 + [1] * 13,
        })
        s = FlowSample.from_dataframe(df, name='sample_1')
        fig = Figure()
        ax = fig.add_subplot(111)
        s.plot('FL1-A', 'FL2-A', color_by='cluster', ax=ax)
        assert ax.get_legend() is not None
        assert len(fig.axes) == 1  # discrete legend, not a continuous colorbar

        exp = FlowExperiment([])
        exp.samples['a1'] = s
        exp.samples['b1'] = FlowSample.from_dataframe(df.copy(), name='b1')
        exp.joint_clustering = {'samples': ['a1', 'b1'], 'label_col': 'cluster'}
        import matplotlib.pyplot as plt
        before_figs = set(plt.get_fignums())
        exp.compare_conditions(['a1'], ['b1'], plot=True)
        new_figs = set(plt.get_fignums()) - before_figs
        assert new_figs
        bar_fig = plt.figure(next(iter(new_figs)))
        bar_ax = bar_fig.axes[0]
        want_cmap = categorical_cmap('Set2', 2)
        assert to_hex(bar_ax.containers[0][0].get_facecolor()) == to_hex(want_cmap(0.0))
        assert to_hex(bar_ax.containers[1][0].get_facecolor()) == to_hex(want_cmap(1.0))
        plt.close(bar_fig)

        # cli_plots honors default_palette()
        seen_palettes = []
        real_cmap = categorical_cmap

        def _spy_cmap(name, n):
            seen_palettes.append(name)
            return real_cmap(name, n)

        monkeypatch.setattr('openflo.flow_sample.categorical_cmap', _spy_cmap)
        s.channel_labels = {'FL1-A': 'CD3', 'FL2-A': 'CD4'}
        cli_plots.save_group_pair_scatters([s], 'grp', str(tmp_path),
                                           pairs=[('CD3', 'CD4')])
        assert 'Set2' in seen_palettes
    finally:
        set_default_palette(prev)

    # 2. Editor _label_colours honors safe_colors, while layout keep_gate_look preserves raw color.
    pfile = tmp_path / 'prefs.json'
    monkeypatch.setattr(prefs, '_prefs_path', lambda: str(pfile))
    pfile.write_text(json.dumps({'safe_colors': True}), encoding='utf-8')
    root, ed = editor_or_skip()
    try:
        cols = ed._label_colours('cluster', np.array([0, 1, -1]), [])
        by_val = {v: c for v, c, _ in cols}
        assert by_val[0] == SAFE_GATE_COLORS[0]
        assert by_val[1] == SAFE_GATE_COLORS[1]
        # Inside a layout panel (keep_gate_look=True), raw gate colors stay intact.
        ed._panel_keep_gate_look = True
        cols_layout = ed._label_colours('cluster', np.array([0, 1]), [])
        assert cols_layout[0][1] == GATE_PALETTE[0]
    finally:
        ed._panel_keep_gate_look = False
        root.destroy()


# ── Compliance, provenance, methods window, and compensation audit ───────────


def test_compliance_and_provenance_integrity_and_audit(tmp_path, monkeypatch):
    from openflo.compliance import build_manifest, sign_manifest, verify_record
    from openflo.flow_sample import FlowSample
    from openflo.provenance import methods_paragraph, run_manifest
    from openflo.ui_methods import MethodsWindow
    from tests.conftest import editor_or_skip

    f1 = tmp_path / 's1.fcs'
    f1.write_bytes(b'FCS-test-bytes')
    audit = [{'seq': 1, 'action': 'comp.set', 'details': {'on': True}},
             {'seq': 2, 'action': 'transform', 'details': {'changes': {'FL1-A': 'asinh'}}}]
    man = build_manifest({'s1': str(f1)}, audit, '1.0.0', created='2026-01-01T00:00:00')
    signed = sign_manifest(man, 'Analyst A', 'Approved', '2026-01-01T00:01:00')
    assert verify_record(signed, audit_entries=audit)['all_valid'] is True

    # Tampering signer / meaning / time invalidates signature_sha256.
    tampered_sig = json.loads(json.dumps(signed))
    tampered_sig['signatures'][0]['signer'] = 'Someone Else'
    v_tamper = verify_record(tampered_sig)
    assert v_tamper['signatures'][0]['valid'] is False and v_tamper['all_valid'] is False

    # Wrong audit entries fail audit_ok.
    v_bad_audit = verify_record(signed, audit_entries=[])
    assert v_bad_audit['audit_ok'] is False and v_bad_audit['all_valid'] is False

    # Unhashed file fails closed and is reported in unhashed.
    man_unhashed = build_manifest({'missing': ''}, audit, '1.0.0')
    s_unhashed = sign_manifest(man_unhashed, 'Analyst A', 'Approved', 't1')
    v_unhashed = verify_record(s_unhashed)
    assert v_unhashed['unhashed'] == ['missing'] and v_unhashed['all_valid'] is False

    # Non-mapping record raises ValueError cleanly.
    with pytest.raises(ValueError):
        verify_record(['not', 'a', 'dict'])  # type: ignore[arg-type]

    # Provenance: real FlowSample event count via len(data), expanded packages, comp.set/asinh.
    df = pd.DataFrame({'FL1-A': np.linspace(0, 1, 77), 'FL2-A': np.linspace(0, 1, 77)})
    smp = FlowSample.from_dataframe(df, name='sample_1')
    mf = run_manifest(samples=[smp])
    assert mf['samples'][0]['n_events'] == 77
    for pkg in ('flowio', 'flowutils', 'phenograph', 'leidenalg', 'igraph', 'FlowSOM'):
        assert pkg in mf['packages']
    para = methods_paragraph(audit, samples=[smp])
    assert '77 total events' in para and 'compensated' in para and 'arcsinh' in para

    # MethodsWindow populates params and generated timestamp, and comp apply audits.
    root, ed = editor_or_skip()
    try:
        fcs_p = _write_synthetic_fcs(
            tmp_path / 'comp_s1.fcs', ['FL1-A', 'FL2-A'],
            np.column_stack([np.linspace(100, 5000, 40),
                             np.linspace(100, 5000, 40)]))
        cs = FlowSample(fcs_p)
        cs.apply_transform()
        ed._samples['comp_s1'] = cs
        ed._sample_order = ['comp_s1']
        ed._channel_transform = {'FL1-A': 'logicle', 'FL2-A': 'logicle'}
        ok, _note = ed._comp_apply_sample(
            'comp_s1', ['FL1-A', 'FL2-A'], np.array([[1.0, 0.1], [0.05, 1.0]]),
            report=False)
        assert ok is True
        assert any(e['action'] == 'compensate' for e in ed._audit_log.entries())

        mw = MethodsWindow(ed)
        data = json.loads(mw._manifest)
        assert 'generated' in data and 'generated_hint' not in data
        assert data['params']['channel_transforms']['FL1-A'] == 'logicle'
        assert data['samples'][0]['n_events'] == 40
        mw.destroy()
    finally:
        root.destroy()


# ── async_task, workspace cancel, MultiIndex export, population labels ───────


def test_async_task_alive_busystrip_workspace_cancel_multiindex_and_pop_labels(
        tmp_path, monkeypatch):
    import threading
    import tkinter as tk

    from openflo import async_task, table_export, workspace
    from openflo.flow_sample import FlowSample
    from tests.conftest import editor_or_skip

    # 1. _alive returns False on TclError, True on non-Tk stubs without winfo_exists.
    class _BrokenWidget:
        def winfo_exists(self):
            raise tk.TclError('application destroyed')

    assert async_task._alive(_BrokenWidget()) is False
    assert async_task._alive(object()) is True

    # 2. MultiIndex levels & level names are sanitized in table_export without losing names.
    mi = pd.MultiIndex.from_tuples([('=SUM(A1)', 'ok'), ('+cmd', 'normal')],
                                   names=['=Level1', 'Level2'])
    df_mi = pd.DataFrame({'Val': [1.0, 2.0]}, index=mi)
    san = table_export._sanitize_frame_strings(df_mi)
    assert list(san.index.names) == ["'=Level1", 'Level2']
    assert san.index.get_level_values(0).tolist() == ["'=SUM(A1)", "'+cmd"]

    # 3. WorkspacePanel._kill_current(blocking=False) runs termination off-thread via run_async.
    started = threading.Event()
    release = threading.Event()

    class _SlowProc:
        pid = 999999

        def poll(self):
            return None

        def wait(self, timeout=None):
            started.set()
            release.wait(timeout=5)
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(workspace, 'own_process_group', lambda _p: None)
    monkeypatch.setattr(workspace, 'signal_process_group', lambda *a, **k: None)
    dummy = SimpleNamespace(
        _prep=None,
        _cur={'proc': _SlowProc(), 'jobdir': str(tmp_path / 'jdir')},
        _killing=None,
        after=lambda _ms, _fn: None,
    )
    workspace.WorkspacePanel._kill_current(dummy, blocking=False)
    assert started.wait(timeout=2.0)
    assert dummy._killing is not None and dummy._killing.is_alive()
    release.set()
    dummy._killing.join(timeout=2.0)
    assert not dummy._killing.is_alive()

    # 4. Population FCS export passes channel_labels to autoclean_keep_mask & cumulative_gate_mask.
    root, ed = editor_or_skip()
    try:
        from openflo import editor_populations
        fcs_p = _write_synthetic_fcs(
            tmp_path / 'pop_s1.fcs', ['FL1-A', 'FL2-A'],
            np.column_stack([np.linspace(100, 5000, 40),
                             np.linspace(100, 5000, 40)]))
        ps = FlowSample(fcs_p)
        ps.channel_labels = {'FL1-A': 'LiveDead'}
        ed._samples['pop_s1'] = ps
        ed._sample_order = ['pop_s1']
        ed._channel_labels = {'FL2-A': 'CD3'}
        ed._sample_gates['pop_s1'] = {
            'ac1': {'id': 'ac1', 'name': 'Clean', 'kind': 'autoclean',
                    'parent_id': None, 'methods': []},
            'g1': {'id': 'g1', 'name': 'Pos', 'kind': 'threshold',
                   'channel': 'FL2-A', 'value': 1000.0, 'direction': 'above',
                   'parent_id': 'ac1'},
        }
        seen_labels = []
        monkeypatch.setattr(
            'openflo.autoclean.autoclean_keep_mask',
            lambda g, df, channel_labels=None, **k: (
                seen_labels.append(('ac', dict(channel_labels or {})))
                or np.ones(len(df), dtype=bool)))
        monkeypatch.setattr(
            'openflo.gate_eval.cumulative_gate_mask',
            lambda gates, gid, df, overrides=None, channel_labels=None, **k: (
                seen_labels.append(('cum', dict(channel_labels or {})))
                or np.ones(len(df), dtype=bool)))
        out_fcs = tmp_path / 'pop_out.fcs'
        monkeypatch.setattr(editor_populations.filedialog, 'asksaveasfilename',
                            lambda **k: str(out_fcs))
        jobs_ran = []
        monkeypatch.setattr(
            ed, 'run_job',
            lambda work, on_done=None, on_error=None, **k: jobs_ran.append(
                work(SimpleNamespace(check=lambda: None,
                                     progress=lambda *a: None))))
        ed._export_population_fcs('pop_s1', 'g1')
        assert jobs_ran
        assert any(tag == 'ac' and lbl.get('FL1-A') == 'LiveDead'
                   and lbl.get('FL2-A') == 'CD3' for tag, lbl in seen_labels)
        assert any(tag == 'cum' and lbl.get('FL1-A') == 'LiveDead'
                   and lbl.get('FL2-A') == 'CD3' for tag, lbl in seen_labels)
    finally:
        root.destroy()


def test_viability_threshold_honours_channel_labels_and_multiline_formulas():
    from openflo.autoclean import autoclean_viability_threshold
    from openflo.table_export import neutralize_formula

    rng = np.random.default_rng(77)
    live = rng.normal(100.0, 12.0, 500)
    dead = rng.normal(900.0, 40.0, 300)
    df = pd.DataFrame({'FL1-A': np.concatenate([live, dead])})

    # Without channel_labels, generic FL1-A is not recognized as a viability channel.
    assert autoclean_viability_threshold(df, {}) is None
    thr = autoclean_viability_threshold(df, {}, channel_labels={'FL1-A': 'Live/Dead'})
    assert thr is not None and 150.0 < thr < 850.0

    # Multi-line leading newlines/vertical-tabs before formula triggers are neutralized,
    # while plain multi-line text and signed numbers stay unquoted.
    for payload in ('\n=CMD()', ' \n\v+SUM(A1)', '\f-HYPERLINK("x")', '\n@A1'):
        assert neutralize_formula(payload) == "'" + payload
    assert neutralize_formula('\nnormal note') == '\nnormal note'
    assert neutralize_formula('\n-12.5') == '\n-12.5'


