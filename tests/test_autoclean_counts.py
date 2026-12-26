"""Headless tests for the auto-clean drop-count readout
(ViewGateEditorWindow._autoclean_counts / _drop_suffix). Uses a stub `self`
so no Tk display is needed."""
from __future__ import annotations

import types

import numpy as np

from openflo import synthetic
from openflo.autoclean import default_autoclean_methods
from openflo.gui import ViewGateEditorWindow as W
from openflo.pipeline import FlowSample


def _stub(sample, gid='g1'):
    gate = {'kind': 'autoclean', 'name': 'autocleaned sample',
            'methods': default_autoclean_methods()}
    s = types.SimpleNamespace(
        _samples={'S': sample},
        _sample_gates={'S': {gid: gate}},
        _autoclean_cache={}, _autoclean_count_cache={}, _channel_labels={})
    return s, gate, gid


def test_drop_suffix_formatting():
    assert W._drop_suffix(0, 0) == ''           # unknown total
    assert W._drop_suffix(None, 100) == ''       # no count
    assert W._drop_suffix(5, 0) == ''            # zero total
    s = W._drop_suffix(150, 1000)
    assert 'drops 150' in s and '15.0%' in s


def test_autoclean_counts_shape_and_cache(synthetic_fcs):
    s = FlowSample(synthetic_fcs)
    stub, gate, gid = _stub(s)
    res = W._autoclean_counts(stub, 'S', gid)
    assert res is not None
    total, total_drop, per, _reasons = res
    assert total == len(s.data)
    assert 0 <= total_drop <= total
    # one entry per recipe method
    assert set(per) == {m['key'] for m in gate['methods']}
    assert all(0 <= v <= total for v in per.values())
    # cached: identical result, single cache entry
    assert W._autoclean_counts(stub, 'S', gid) == res
    assert len(stub._autoclean_count_cache) == 1


def test_autoclean_counts_recomputes_on_recipe_change(synthetic_fcs):
    s = FlowSample(synthetic_fcs)
    stub, gate, gid = _stub(s)
    _total, _drop0, per0, _r0 = W._autoclean_counts(stub, 'S', gid)
    # Disable every method → nothing dropped (union of no methods = keep all).
    for m in gate['methods']:
        m['enabled'] = False
    _total2, drop1, per1, _r1 = W._autoclean_counts(stub, 'S', gid)
    assert drop1 == 0
    # Per-method previews are independent of the enabled flag.
    assert per1 == per0


def test_autoclean_counts_none_when_not_loaded():
    gate = {'kind': 'autoclean', 'methods': default_autoclean_methods()}
    stub = types.SimpleNamespace(
        _samples={}, _sample_gates={'S': {'g1': gate}}, _autoclean_count_cache={})
    assert W._autoclean_counts(stub, 'S', 'g1') is None


def test_autoclean_counts_none_for_non_autoclean(synthetic_fcs):
    s = FlowSample(synthetic_fcs)
    gate = {'kind': 'threshold', 'channel': 'FL2-A', 'value': 0.5}
    stub = types.SimpleNamespace(
        _samples={'S': s}, _sample_gates={'S': {'g1': gate}},
        _autoclean_count_cache={})
    assert W._autoclean_counts(stub, 'S', 'g1') is None


def test_removed_events_matches_drop_count(synthetic_fcs):
    """`_removed_events` returns exactly the events the recipe drops (the
    complement of the keep mask) — the data the red overlay draws."""
    s = FlowSample(synthetic_fcs)
    s.apply_transform()
    stub, _gate, gid = _stub(s)
    # Bind the collaborator methods the stub needs.
    stub._axis_alias_for_sample = W._axis_alias_for_sample.__get__(stub)
    stub._autoclean_overrides = W._autoclean_overrides.__get__(stub)
    _bind_plot_cache(stub)
    xcol, ycol = 'FL1-A', 'FL2-A'
    _total, drop, _per, _r = W._autoclean_counts(stub, 'S', gid)
    rem = W._removed_events(stub, 'S', xcol, ycol)
    if drop == 0:
        assert rem is None
    else:
        assert rem is not None
        assert len(rem) == drop
        assert xcol in rem.columns and ycol in rem.columns


def test_removed_events_none_without_autoclean(synthetic_fcs):
    s = FlowSample(synthetic_fcs)
    s.apply_transform()
    stub = types.SimpleNamespace(
        _samples={'S': s},
        _sample_gates={'S': {}},          # no auto-clean gate
        _autoclean_cache={}, _autoclean_count_cache={}, _channel_labels={})
    stub._axis_alias_for_sample = W._axis_alias_for_sample.__get__(stub)
    stub._autoclean_overrides = W._autoclean_overrides.__get__(stub)
    _bind_plot_cache(stub)
    assert W._removed_events(stub, 'S', 'FL1-A', 'FL2-A') is None


def _bind_plot_cache(stub):
    """`_removed_events` reads the sample through the editor's per-sample
    caches (editor_plotcache): bind those helpers onto the stub as well."""
    from openflo.editor_plotcache import PlotCacheMixin
    for fn, obj in vars(PlotCacheMixin).items():
        if fn.startswith(('_plotcache_', '_warm_')):
            setattr(stub, fn, obj.__func__ if isinstance(obj, staticmethod)
                    else types.MethodType(obj, stub))


def _dirty_and_clean():
    """A generated sample with known contamination, and the same sample with
    it taken out. openflo.synthetic puts exactly 7 % doublets (FSC-A/FSC-H
    about 3.1 against about 2 for singlets) into a differentiation sample; on
    top of that 600 events are piled up at an SSC-A ceiling, as a saturated
    detector records them. The clean copy drops the doublets by their known
    ratio and has no pile-up."""
    df = synthetic.differentiation_sample(6, 'Ctrl', n=20_000, seed=1)
    dirty = df.copy()
    piled = np.random.default_rng(2).choice(len(df), 600, replace=False)
    dirty.loc[piled, 'SSC-A'] = 262143.0
    clean = df[df['FSC-A'] / df['FSC-H'] < 2.6].reset_index(drop=True)
    return (FlowSample.from_dataframe(dirty, name='dirty'),
            FlowSample.from_dataframe(clean, name='clean'))


def test_autoclean_counts_find_the_contamination_put_there():
    """Positive: every planted doublet and every piled-up event is counted,
    and together they are a meaningful share of the sample (this replaces a
    check that only ran on a real file someone had to supply)."""
    dirty, _clean = _dirty_and_clean()
    stub, _gate, gid = _stub(dirty)
    total, drop, per, _reasons = W._autoclean_counts(stub, 'S', gid)
    assert total == 20_000
    assert per['doublets'] == 1400          # 7 % of 20,000, all of them
    assert per['margin'] == 600
    assert drop / total > 0.05


def test_autoclean_counts_find_nothing_in_a_clean_sample():
    """Negative: with the doublets and the pile-up taken out, the same
    recipe has (almost) nothing left to remove."""
    _dirty, clean = _dirty_and_clean()
    stub, _gate, gid = _stub(clean)
    total, drop, per, _reasons = W._autoclean_counts(stub, 'S', gid)
    assert per['margin'] == 0
    assert per['doublets'] <= total * 0.001
    assert drop <= total * 0.001


def test_relabelled_viability_channel_counts_alike_in_plot_and_statistics():
    """An auto-clean gate counts the same events on the plot and in
    Statistics after a relabel. The file names FL5-A a live/dead dye; the
    user relabels it to a marker. Both sides build their labels with
    editor_channels.sample_channel_labels, so both find the same viability
    channel (the file's) and drop the same dead cells. Before, the plot let
    the relabel win and found none, while Statistics found the file's."""
    import pandas as pd

    from openflo.editor_channels import sample_channel_labels

    rng = np.random.default_rng(73)
    n_live, n_dead = 500, 100
    df = pd.DataFrame({
        'FL1-A': rng.normal(3.0, 0.3, n_live + n_dead),
        'FL5-A': np.concatenate([rng.normal(1.0, 0.1, n_live),
                                 rng.normal(6.0, 0.2, n_dead)]),
    })
    sample = types.SimpleNamespace(
        name='S', data=df, fluor_channels=['FL1-A', 'FL5-A'],
        channel_labels={'FL1-A': 'FL1-A', 'FL5-A': 'Live/Dead Zombie'})
    gate = {'kind': 'autoclean', 'name': 'clean',
            'methods': [{'key': 'viability', 'enabled': True, 'params': {}}]}
    editor_labels = {'FL1-A': 'FL1-A', 'FL5-A': 'CD903'}   # the relabel
    assert sample_channel_labels(editor_labels, sample)['FL5-A'] == (
        'Live/Dead Zombie')
    stub = types.SimpleNamespace(
        _sample_order=['S'], _samples={'S': sample},
        _sample_gates={'S': {'g1': gate}}, _sample_gate_order={'S': ['g1']},
        _autoclean_cache={}, _autoclean_count_cache={},
        _channel_labels=editor_labels,
        STAT_POP=W.STAT_POP, STAT_CHAN=W.STAT_CHAN,
        _population_stats=W._population_stats,
        _population_path=W._population_path)
    for meth in ('_sample_rows', '_stats_snapshot', '_stats_rows_from_snapshot',
                 '_stats_rows_for'):
        setattr(stub, meth, types.MethodType(getattr(W, meth), stub))
    stub._axis_alias_for_sample = W._axis_alias_for_sample.__get__(stub)
    stub._autoclean_overrides = W._autoclean_overrides.__get__(stub)
    _bind_plot_cache(stub)
    total, drop, _per, _r = W._autoclean_counts(stub, 'S', 'g1')
    assert total == n_live + n_dead
    assert drop >= 0.8 * n_dead          # the dead cells were found
    # The red overlay of removed events draws the same events.
    removed = W._removed_events(stub, 'S', 'FL1-A', 'FL5-A')
    assert removed is not None and len(removed) == drop
    # The drawn populations' keep-mask and the per-method overlay too.
    stub._autoclean_cache, stub._autoclean_method_cache = {}, {}
    keep = W._autoclean_overrides(stub, 'S', df)['g1']
    assert int((~keep).sum()) == drop
    by_method = W._autoclean_method_masks(stub, 'S')
    assert int(np.asarray(by_method['viability'], dtype=bool).sum()) == drop
    rows, _cols = stub._stats_rows_from_snapshot(
        stub._stats_snapshot({'Count'}), {'Count'})
    (row,) = [r for r in rows if r.get('__gid__') == 'g1']
    assert row['Count'] == total - drop
