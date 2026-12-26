"""Plot rendering, axis scaling, density scatter, backgate overlays, and the
view controls (reset/zoom/swap) — editor mixin.

The matplotlib-canvas rendering half of ViewGateEditorWindow. Methods call
gating/model helpers on ``self``; see editor_base.EditorMixin.
"""
from __future__ import annotations

from tkinter import TclError, ttk

import numpy as np

from . import plotmath as _pm
from .dialog_inputs import parse_number
from .editor_base import EditorMixin
from .errors import note
from .theme import current_palette
from .ui_logic import resolve_channel

# The FMO control behind a histogram: a neutral grey on light and dark plots.
_FMO_GREY = '#8c8c8c'

# Auto-clean-removed events overlay colour (and the fallback per method).
_REMOVED_RED = '#e8000b'

# Zoom-out limit: this many times the span of the plot as drawn, in the
# axis's own scale. Further out the plot is a speck, and log / symlog /
# asinh limits overflow after ~20 wheel steps.
MAX_ZOOM_OUT = 4.0


def _scale_safe_lims(ax_obj, lims):
    """``lims`` as the axis's scale can place them: on a log axis a
    non-positive limit (a guard: matplotlib refuses one set on a log axis,
    but one set while the axis was linear survives the switch to log; the
    histogram range and the pan no longer make one) becomes the smallest
    positive data value, as matplotlib's own autoscale does. Other scales get ``lims`` back unchanged. Without this the log
    transform reads the limit as 1e-1000, and the zoom-out cap measured from
    it never binds."""
    lims = np.asarray(lims, float)
    try:
        lo, hi = ax_obj.limit_range_for_scale(float(lims[0]),
                                              float(lims[1]))
    except Exception:  # noqa: BLE001 - a scale without the hook keeps lims
        return lims
    return np.asarray([lo, hi], float)


def panned_lims(ax_obj, lims, frac):
    """``lims`` moved by ``frac`` of their span as the axis draws it (its
    scale's own units: decades on a log axis, the screen on symlog, logicle
    or asinh), so a pan keeps the view's width on screen and never takes a
    log axis to a non-positive limit. ``frac`` > 0 moves the view down the
    axis (the data follows the pointer right or up). ``lims`` comes back
    unchanged when the move would not give finite limits."""
    tr = ax_obj.get_transform()            # data -> display-scale units
    with np.errstate(all='ignore'):
        lo, hi = (float(v) for v in tr.transform(_scale_safe_lims(ax_obj, lims)))
        d = frac * (hi - lo)
        out = np.asarray(tr.inverted().transform(np.asarray([lo - d, hi - d])),
                         float).ravel()
    if out.size != 2 or not np.all(np.isfinite(out)):
        return tuple(float(v) for v in lims)
    return float(out[0]), float(out[1])


def _removed_channel_values(ed, samples, x):
    """The finite ``x`` values of every sample's removed events."""
    xs = []
    for name in samples:
        rem = ed._removed_events(name, x, None)
        if rem is not None and x in rem.columns:
            xs.append(np.asarray(rem[x].values, dtype=float))
    xs = np.concatenate(xs) if xs else np.array([])
    return xs[np.isfinite(xs)]


def _removed_profile(ed, x, xs):
    """Bin centres and the smoothed removed-event profile of ``xs``, scaled
    to peak at ~85% of the axis height; None when nothing to draw."""
    from scipy.ndimage import gaussian_filter1d
    xlo, xhi = ed.ax.get_xlim()
    _, ytop = ed.ax.get_ylim()
    NBINS = 256
    edges = np.asarray(ed._screen_uniform_edges(
        x, min(xlo, xhi), max(xlo, xhi), NBINS, data_sample=xs),
        dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts = np.histogram(xs, bins=edges)[0].astype(float)
    sigma = float(np.clip(np.sqrt(NBINS / max(xs.size, 1e-6)) * 1.5,
                          1.0, 4.0))
    sm = gaussian_filter1d(counts, sigma=sigma, mode='constant')
    peak = float(sm.max())
    if peak <= 0:
        return None
    # Scale so the removed-event profile peaks at ~85% of the axis —
    # visible no matter how few were removed (shows WHERE, not height).
    return centers, sm * (0.85 * ytop / peak)


def _overlay_removed_histogram(ed, samples, x):
    """Overlay the removed events' ``x`` distribution as a red curve."""
    xs = _removed_channel_values(ed, samples, x)
    if xs.size == 0:
        return
    profile = _removed_profile(ed, x, xs)
    if profile is None:
        return
    centers, y_ov = profile
    ed.ax.fill_between(centers, y_ov, color=_REMOVED_RED, alpha=0.22,
                       linewidth=0, zorder=5)
    ed.ax.plot(centers, y_ov, color=_REMOVED_RED, linewidth=1.5, zorder=6,
               label=f'cleaned-out (n={xs.size:,}, location)')
    ed._apply_legend(fontsize=8)


def _method_labels(rem, method_masks, order):
    """Per-event method attribution of ``rem``: the first enabled method
    (recipe ``order``, then any others) that removed it, '' for none."""
    label = np.full(len(rem), '', dtype=object)
    for key in order + [k for k in method_masks if k not in order]:
        ser = method_masks.get(key)
        if ser is None:
            continue
        m = ser.reindex(rem.index, fill_value=False).to_numpy()
        take = m & (label == '')
        label[take] = key
    return label


def _display_subsample(ed, name, rx, ry, lab, rng):
    """Subsample one sample's removed events to the fraction of the sample
    the main plot shows, keeping a few when that rounds to none."""
    shown, total = ed._sample_display_count(name)
    frac = (shown / total) if total else 1.0
    nrem = rx.size
    k = int(round(frac * nrem))
    if nrem and k == 0:
        k = min(nrem, 25)          # keep a real error rate visible
    if 0 < k < nrem:
        sel = rng.choice(nrem, k, replace=False)
        rx, ry, lab = rx[sel], ry[sel], lab[sel]
    return rx, ry, lab


def _removed_scatter_groups(ed, samples, x, y, order):
    """Group every sample's (subsampled) removed events by method.

    Returns ``(groups, full_counts)``: method key -> ``([xs], [ys])``
    arrays to draw, and method key -> removed count over the full samples.
    """
    rng = np.random.default_rng(42)
    groups: dict = {}          # method_key -> [xs_arrays], [ys_arrays]
    full_counts: dict = {}     # method_key -> total removed (full sample)
    for name in samples:
        rem = ed._removed_events(name, x, y)
        if rem is None or x not in rem.columns or not y \
                or y not in rem.columns:
            continue
        label = _method_labels(rem, ed._autoclean_method_masks(name), order)
        rx = np.asarray(rem[x].values, dtype=float)
        ry = np.asarray(rem[y].values, dtype=float)
        fin = np.isfinite(rx) & np.isfinite(ry)
        rx, ry, lab = rx[fin], ry[fin], label[fin]
        for key in np.unique(lab):
            full_counts[key] = full_counts.get(key, 0) + int((lab == key).sum())
        rx, ry, lab = _display_subsample(ed, name, rx, ry, lab, rng)
        for key in np.unique(lab):
            gx, gy = groups.setdefault(key, ([], []))
            mk = lab == key
            gx.append(rx[mk]); gy.append(ry[mk])
    return groups, full_counts


def _overlay_removed_scatter(ed, samples, x, y):
    """Overlay the removed events as dots, one colour per cleaning method.

    Each removed event is coloured by the cleaning method that dropped it
    (each method = a distinct "section" / pullable population), and the
    overlay is SUBSAMPLED to the same fraction the main plot shows
    (shown/total) so the red layer's density stays proportionate to the
    visible sample instead of over-dominating it.
    """
    import matplotlib.patches as mpatches
    order = list(ed._METHOD_COLORS.keys())
    groups, full_counts = _removed_scatter_groups(ed, samples, x, y, order)
    if not groups:
        return
    handles = []
    for key in order + [k for k in groups if k not in order]:
        if key not in groups:
            continue
        gx = np.concatenate(groups[key][0])
        gy = np.concatenate(groups[key][1])
        if gx.size == 0:
            continue
        color = ed._METHOD_COLORS.get(key, _REMOVED_RED)
        ed.ax.scatter(gx, gy, s=7, c=color, alpha=0.85, linewidths=0,
                      marker='o', zorder=5, rasterized=True)
        lbl = key or 'removed'
        handles.append(mpatches.Patch(
            color=color, label=f'{lbl} (n={full_counts.get(key, gx.size):,})'))
    if handles:
        ed._apply_legend(handles=handles, fontsize=8,
                         framealpha=0.85, title='cleaned-out')


def _enter_panel(ed, ax, population, gates):
    """Point the editor's drawing state (``ax``, ``fig``, colorbar,
    gate-artist registries, gates, panel flags) at ``ax`` for
    ``_render_into``; return what it replaced, for ``_leave_panel``."""
    saved = (ed.ax, ed.fig, ed._cbar,
             ed._vlines, ed._hlines,
             ed._shape_artists, ed._gates)
    suppress_prev = getattr(ed, '_suppress_panel_cbar', False)
    pop_prev = getattr(ed, '_render_population', 'auto')
    ed.ax = ax
    ed.fig = ax.figure
    ed._cbar = None
    ed._vlines, ed._hlines, ed._shape_artists = {}, {}, {}
    ed._suppress_panel_cbar = True
    ed._render_population = population
    if gates is not None:
        ed._gates = gates
    return saved, suppress_prev, pop_prev


def _leave_panel(ed, state):
    """Put back the live drawing state ``_enter_panel`` replaced."""
    saved, suppress_prev, pop_prev = state
    (ed.ax, ed.fig, ed._cbar,
     ed._vlines, ed._hlines, ed._shape_artists,
     ed._gates) = saved
    ed._suppress_panel_cbar = suppress_prev
    ed._render_population = pop_prev


def _paint_panel(ed, ax, samples, x, y, mode, color, painter):
    """Draw the panel's data: ``painter`` when given, else the plot
    ``mode``; an error is written into the panel instead of raised."""
    try:
        if painter is not None:
            painter()
        elif mode == 'histogram':
            ed._plot_histogram(samples, x)
        elif mode == 'dot':
            ed._plot_dot(samples, x, y, color)
        elif mode == 'pseudocolor':
            ed._plot_pseudocolor(samples, x, y)
        elif mode == 'contour':
            ed._plot_contour(samples, x, y)
    except Exception as exc:  # noqa: BLE001 - shown as an error in the panel; one bad panel must not stop the rest
        ax.text(0.5, 0.5, f'Plot error:\n{exc}', ha='center',
                va='center', transform=ax.transAxes,
                fontsize=8, color='red')


def _panel_data_overlays(ed, samples, x, y, mode):
    """The removed-events and back-gate overlays, each failure noted."""
    try:
        ed._overlay_removed_events(samples, x, y, mode)
    except Exception as exc:  # noqa: BLE001 - reported via note()
        note("draw the removed-events overlay", exc)
    try:
        ed._overlay_backgate(samples, x, y)
    except Exception as exc:  # noqa: BLE001 - reported via note()
        note("draw the back-gate overlay", exc)


def _sample_column(ed, name, col):
    """Sample ``name``'s ``col`` values, or None when either is missing."""
    if name and col and name in ed._samples:
        sdf = ed._samples[name].data
        if col in sdf.columns:
            return sdf[col].values
    return None


def _panel_axes(ed, ax, samples, x, y, mode):
    """Axis labels, then each axis's scale and range from the first
    sample's data (no y axis for a histogram)."""
    ax.set_xlabel(ed._fmt_channel(x), fontsize=8)
    if mode != 'histogram' and y:
        ax.set_ylabel(ed._fmt_channel(y), fontsize=8)
    first = samples[0] if samples else None
    ed._apply_axis_to_ax(x, 'x', _sample_column(ed, first, x))
    if mode != 'histogram' and y:
        ed._apply_axis_to_ax(y, 'y', _sample_column(ed, first, y))


def _panel_highlights(ed, samples, x, y):
    """The highlight overlays, a failure noted."""
    try:
        ed._draw_highlight_overlays(samples, x, y)
    except Exception as exc:  # noqa: BLE001 - reported via note()
        note("draw the highlight overlay", exc)


def _panel_gates(ed, x, y):
    """The gate outlines and their labels, a failure noted."""
    try:
        ed._draw_gates(x, y)
        ed._draw_gate_labels(x, y)
    except Exception as exc:  # noqa: BLE001 - reported via note()
        note("draw the gates", exc)


POINT_CAP_UNCAPPED = 1 << 62      # 'All': effectively no cap
POINT_CAP_MIN = 1000
POINT_CAP_RULE = ("Max points must be a whole number of at least 1,000 "
                  "(250k or 1.5m also work), or All for no cap")


def parse_point_cap(text):
    """The display cap the 'Max points' text asks for, or None when it is not
    one: 'All', 'none' or blank give ``POINT_CAP_UNCAPPED``; a whole number
    of at least ``POINT_CAP_MIN`` (commas, and a k or m suffix, allowed) gives
    that number. Words, nan, inf, negatives and numbers below the minimum
    (0 included) are refused, never quietly replaced."""
    raw = str(text).strip().lower().replace(',', '')
    if raw in ('', 'all', 'none'):
        return POINT_CAP_UNCAPPED
    mult = {'k': 1000, 'm': 1_000_000}.get(raw[-1:], 1)
    if mult != 1:
        raw = raw[:-1]
    value = parse_number(raw, integer=(mult == 1))
    if value is None:
        return None
    cap = round(value * mult)
    return cap if cap >= POINT_CAP_MIN else None


class PlotMixin(EditorMixin):
    """Cloud / density / histogram rendering, axis display scales, backgate +
    highlight overlays, the legend, and reset/zoom/swap view controls."""

    def _on_axis_channel_change(self):
        """An axis channel was committed via the type-to-filter picker."""
        self._schedule_replot(0)

    def _selected_samples(self):
        """Samples currently checked for plot inclusion (☑ in the tree),
        in load order."""
        return self._target_samples('enabled')

    def _axis_alias_for_sample(self, s, dets):
        """Label-first axis resolution.

        A chosen axis is a detector from the global panel (the first
        sample's columns). When THIS sample lacks that exact detector but
        carries the same antibody label on a different fluor, expose its
        own detector under the chosen name so the plot overlays on a
        common label axis instead of dropping the sample. Detectors the
        sample already has, and non-fluor axes (FSC-A/SSC-A), are left
        untouched.

        Returns {chosen_detector: own_detector} — an *alias* map. We alias
        (copy) rather than rename so the sample's own detector column stays
        present for gate masks, which read each sample's retargeted
        detectors.
        """
        from .label_alignment import sample_fluor_labels
        cols = set(s.data.columns)
        l2d = sample_fluor_labels(s)        # {label: this sample's detector}
        alias = {}
        for det in dets:
            if not det or det in cols:
                continue                     # sample already carries it
            label = self._channel_labels.get(det, det)
            own = l2d.get(label)
            if own and own in cols:
                alias[det] = own
        return alias

    # ── legend placement ──────────────────────────────────────────────────
    #
    # matplotlib's loc='best' tests candidate corners against EVERY plotted
    # point, so it scales with series x events. Re-measured 2026-09-10 on
    # matplotlib 3.11, 8 samples x 50k events, isolating the legend from the
    # rendering it sits inside (subtracting a no-legend draw — timing the
    # whole draw measures the scatter, not the legend, and hides this
    # entirely): 'best' costs ~2410 ms against ~26 ms for a fixed corner,
    # about 90x. Since it runs on every replot, it dominated the profile.
    #
    # The ratio is the load-bearing part; the absolute timings drift and
    # should not be relied on. The 'cached' mode (the default) keeps
    # auto-placement but pays for it once: solve 'best' on the first draw for
    # a given plot shape, remember where it landed in AXES coordinates, and
    # reuse that until the plot's meaning changes.
    _LEGEND_FIXED_LOC = 'upper right'
    _LEGEND_CACHE_MAX = 64

    def _legend_mode(self):
        var = self._legend_placement
        val = var.get() if var is not None else 'cached'
        return val if val in ('cached', 'best', 'fixed') else 'cached'

    def _legend_cache_key(self):
        """What must invalidate a remembered position: the axes' meaning and
        which samples are drawn (a different entry count needs a new box)."""
        try:
            samples = tuple(sorted(self._target_samples('enabled')))
        except Exception:  # noqa: BLE001 - legend position cache key only
            samples = ()
        return (self.mode_var.get(), self.x_combo.get(),
                self.y_combo.get(), samples)

    def _apply_legend(self, ax=None, **kw):
        """Draw the legend honouring the `legend_placement` preference.
        Drop-in for ``ax.legend(..., loc='best')``."""
        ax = self.ax if ax is None else ax
        mode = self._legend_mode()
        if mode == 'fixed':
            return ax.legend(loc=self._LEGEND_FIXED_LOC, **kw)
        if mode == 'best':
            return ax.legend(loc='best', **kw)
        cache = self._legend_pos_cache
        if cache is None:
            cache = self._legend_pos_cache = {}
        pos = cache.get(self._legend_cache_key())
        if pos is not None:
            return ax.legend(loc=pos, **kw)
        leg = ax.legend(loc='best', **kw)
        # Resolved during the draw; read it back in _capture_legend_pos.
        self._legend_pending = (self._legend_cache_key(), ax, leg)
        return leg

    def _capture_legend_pos(self):
        """After the draw that resolved a 'best' placement, record where it
        landed (axes fraction) so later replots skip the search. Best-effort:
        any failure just means the next replot solves 'best' again."""
        pend = self._legend_pending
        if not pend:
            return
        self._legend_pending = None
        key, ax, leg = pend
        try:
            bb = leg.get_window_extent(self.canvas.get_renderer())
            x, y = ax.transAxes.inverted().transform((bb.x0, bb.y0))
            if not (np.isfinite(x) and np.isfinite(y)):
                return
            cache = self._legend_pos_cache
            if cache is None:
                cache = self._legend_pos_cache = {}
            if len(cache) >= self._LEGEND_CACHE_MAX:
                cache.clear()          # bounded; re-solving is cheap enough
            cache[key] = (float(x), float(y))
        except Exception:  # noqa: BLE001 - legend position cache is a cosmetic optimisation
            pass

    def _get_df(self, name, x, y=None, for_hist=False, downsample=True,
                gate_parent='auto'):
        """Frame for plotting/fitting.

        ``gate_parent`` selects WHICH population comes back:
          ``'auto'`` (default) — the display behaviour below (the union of
              every enabled gate's chain, when gates are applied);
          ``None`` — the whole sample, ungated;
          a gate id — exactly that gate's cumulative population.
        The explicit forms exist for callers that must fit on the same
        population the result will be attached to; ``'auto'`` answers "what is
        on screen", which is a different question.

        Rows with no value on the plotted channels are dropped (what
        ``dropna(subset=[x, y])`` dropped). Filter mode keeps events that are
        inside the cumulative chain of ANY enabled gate (union of
        populations): with `P enabled` and `C enabled` you see events in P OR
        in C, not the empty intersection of two disjoint forks; with just
        `C enabled` you see (root...P AND C) — ancestors always filter,
        regardless of their toggle (the toggle is visibility, not chain
        membership). Each sample applies its OWN gate tree.

        Display-only auto-downsample: when enabled, every plotted sample
        renders the same number of events as the smallest loaded sample, and
        scatter modes are capped at 'Max points'. A histogram bins cheaply, so
        ``for_hist`` skips that cap and keeps raw counts truthful — while
        STILL honouring the downsample-to-smallest toggle so overlaid counts
        stay comparable. Underlying FlowSample.data is untouched.

        All of that is answered from per-sample caches (``editor_plotcache``):
        which rows are valid, the population, and the subsample, computed on
        every event once and reused until the sample's data or gates change.
        The frame returned holds only the selected rows (``take``) — the
        whole sample is never copied — and the capped subsample is seeded per
        (sample, axes, cap), so the plot doesn't jitter between replots.
        """
        from . import plotcache as _pcm
        if gate_parent == 'auto':
            # The layout editor renders a named population through the live
            # plotting code (see _render_into's ``population``).
            gate_parent = getattr(self, '_render_population', 'auto')
        memo = getattr(self, '_df_memo', None)
        mkey = (name, x, y, for_hist, downsample, gate_parent)
        if memo is not None and mkey in memo:
            return memo[mkey]
        s = self._samples[name]
        alias = self._axis_alias_for_sample(s, [x, y])
        cols = self._plotcache_cols(s, [x, y], alias)
        spec = self._plotcache_popspec(name, gate_parent)
        cap = self._plotcache_cap(name, for_hist=for_hist, downsample=downsample)
        rows = self._plotcache_rows(name, cols, spec, cap,
                             _pcm.stable_seed(name, x, y, cap))
        out = self._plotcache_frame(s, rows, alias)
        if memo is not None:
            memo[mkey] = out
        return out

    def _display_point_cap(self):
        """Max events drawn per sample in scatter / pseudocolor / contour
        modes, from the 'Max points' control: 'All' (or blank) removes the
        cap; otherwise a whole number of at least 1,000, '250k'-style
        shorthand allowed. Text that is not a valid cap (only possible while
        it is being typed: committing it is refused and the box restored)
        keeps the last value the box held validly. Defaults to 60 000 so large
        samples stay responsive; histograms ignore this."""
        v = getattr(self, 'max_points_var', None)
        if v is None:
            return 60_000
        cap = parse_point_cap(v.get())
        if cap is None:
            cap = parse_point_cap(getattr(self, '_mp_last_good', '60000'))
        return 60_000 if cap is None else cap

    def _sample_display_count(self, name):
        """``(shown, total)`` events for ``name``: the full FlowSample size and
        how many are actually drawn after the display caps (the 60k scatter
        guard and the auto-downsample-to-smallest toggle). ``shown == total``
        when nothing is scaled down."""
        s = self._samples.get(name)
        data = getattr(s, 'data', None) if s is not None else None
        if data is None:
            return (0, 0)
        total = len(data)
        # Max points only caps while downsampling is on; Off → shown == total.
        _dv = getattr(self, 'ds_display_var', None)
        _pv = getattr(self, 'ds_propagate_var', None)
        ds_on = ((_dv is not None and _dv.get())
                 or (_pv is not None and _pv.get()))
        if not ds_on:
            return (total, total)
        cap = self._display_point_cap()
        if _dv is not None and _dv.get():
            floor = self._smallest_loaded_sample_size()
            if floor is not None and floor > 0:
                cap = min(cap, floor)
        return (min(total, cap), total)

    def _schedule_replot(self, delay_ms=100):
        if self._replot_after_id:
            try:
                self.after_cancel(self._replot_after_id)
            except TclError:
                pass
        self._replot_after_id = self.after(delay_ms, self._replot)

    def _render_placeholder(self):
        self.ax.clear()
        self.ax.set_xticks([]); self.ax.set_yticks([])
        self._apply_plot_theme()
        self.canvas.draw_idle()
        self._show_empty_overlay()

    def _show_empty_overlay(self):
        """First-run / no-samples state: a few clickable starting points over
        the empty canvas, instead of a bare grey label."""
        host = getattr(self, '_plot_host', None)
        # Only for the genuinely-empty state. If samples exist but none are
        # checked, the bare placeholder is enough — don't pop start buttons.
        if host is None or self._samples:
            self._hide_empty_overlay()
            return
        ov = getattr(self, '_empty_overlay', None)
        if ov is None:
            ov = ttk.Frame(host, padding=24)
            ttk.Label(ov, text="No samples loaded",
                      font='OpenFloTitle').pack(pady=(0, 2))
            ttk.Label(ov, text="Get started:",
                      style='Muted.TLabel').pack(pady=(0, 12))
            for text, cmd, tiptext in (
                    ("➕  Add FCS files…", self._add_samples,
                     "Choose one or more .fcs files from your computer to "
                     "load and plot."),
                    ("🧪  Load example dataset", self._load_example_data,
                     "Load a generated practice dataset, to try gating "
                     "without your own files."),
                    ("📂  Open session…", self._load_session,
                     "Reopen a saved session: its samples, gates and "
                     "view.")):
                b = ttk.Button(ov, text=text, width=26, command=cmd)
                b.pack(pady=3)
                self._tip(b, tiptext)
            ttk.Label(ov, text="…or drag & drop FCS files anywhere.",
                      style='Muted.TLabel').pack(pady=(12, 0))
            ttk.Label(ov, text="Resuming a larger session may take a moment "
                      "to load.", style='Muted.TLabel').pack(pady=(2, 0))
            self._empty_overlay = ov
        ov.place(relx=0.5, rely=0.5, anchor='center')
        ov.lift()

    def _hide_empty_overlay(self):
        ov = getattr(self, '_empty_overlay', None)
        if ov is not None:
            try:
                ov.place_forget()
            except TclError:
                pass

    def _apply_plot_theme(self):
        """Colour the interactive matplotlib canvas to the active theme.
        The plot background (View, Plot background) is chosen apart from the
        window colours; a dark one darkens figure, axes, ticks, labels,
        spines, grid, the main legend and the backgate legend box. Call AFTER drawing (ax.clear resets the facecolor).
        Exports set their own background (transparent by default) — untouched here."""
        pal = current_palette()
        bg = pal.get('plot_bg', '#ffffff')
        fg = pal.get('plot_fg', '#20242b')
        spine = pal.get('plot_spine', '#b9bdc6')
        grid = pal.get('plot_grid', '#e6e8ec')
        try:
            self.fig.set_facecolor(bg)
            for ax in self.fig.axes:          # includes a colorbar axis if any
                ax.set_facecolor(bg)
                ax.tick_params(colors=fg, which='both')
                for s in ax.spines.values():
                    s.set_color(spine)
                ax.xaxis.label.set_color(fg)
                ax.yaxis.label.set_color(fg)
                ax.title.set_color(fg)
                for gl in ax.get_xgridlines() + ax.get_ygridlines():
                    gl.set_color(grid)
                leg = ax.get_legend()
                if leg is not None:
                    fr = leg.get_frame()
                    fr.set_facecolor(bg)
                    fr.set_edgecolor(spine)
                    for t in leg.get_texts():
                        t.set_color(fg)
                    if leg.get_title() is not None:
                        leg.get_title().set_color(fg)
        except Exception:  # noqa: BLE001 - theme recolour is cosmetic
            pass

    def _replot(self):
        self._replot_after_id = None
        if getattr(self, '_clustering_busy', False):
            # A clustering/embedding worker is mutating sample DataFrames off the
            # Tk thread right now; reading them here would race (transient KeyError
            # / torn read as columns appear). Skip — _finish_clustering clears the
            # flag and schedules a fresh replot when the run completes.
            return
        # The displayed samples first, at full priority: hold the background
        # warm-up while this replot computes, and memoise _get_df for its
        # duration (the highlight overlay asks for the same frame as the base
        # plot). Afterwards — once the draw has run — warm the rest.
        self._warm_pause()
        self._df_memo = {}
        try:
            self._replot_draw()
        finally:
            self._df_memo = None
            self._warm_after_replot()

    def _replot_draw(self):
        self._replot_clear()
        samples = self._selected_samples()
        if self._replot_placeholder(samples):
            return

        mode  = self.mode_var.get()
        x     = resolve_channel(self.x_combo.get())
        y     = resolve_channel(self.y_combo.get())
        color = self.color_combo.get()

        if not x:
            self._apply_plot_theme()
            self.canvas.draw_idle()
            return

        self._replot_mode(mode, samples, x, y, color)
        self._replot_overlays(samples, x, y, mode)
        self._replot_axes(samples, mode, x, y)
        self._replot_finish(samples, mode, x, y)

    def _replot_clear(self):
        """Start a replot on empty axes: hide the empty-gate note, resync the
        mode and colour choices, drop the colorbar and the gate lines that
        were drawn on the old axes."""
        self._hide_empty_overlay()
        self._sync_display_mode_availability()
        self._sync_color_combo()
        # Remove any prior colorbar
        if self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:  # noqa: BLE001 - colorbar may already be removed
                pass
            self._cbar = None

        self.ax.clear()
        # Forget previously drawn gate Line2D objects (they were on the
        # old axes that we just cleared).
        self._vlines = {}
        self._hlines = {}

    def _replot_placeholder(self, samples):
        """Draw the placeholder when nothing is loaded, or the 'Select one or
        more samples' note when none is selected; True when it drew one
        (the replot stops there)."""
        if not self._samples:
            self._render_placeholder()
            return True
        if not samples:
            self.ax.text(0.5, 0.5, 'Select one or more samples on the left',
                         ha='center', va='center', transform=self.ax.transAxes,
                         fontsize=11,
                         color=current_palette().get('plot_fg', 'grey'))
            self.ax.set_xticks([]); self.ax.set_yticks([])
            self._apply_plot_theme()
            self.canvas.draw_idle()
            return True
        return False

    def _replot_mode(self, mode, samples, x, y, color):
        """Draw the base plot for the display mode; a failure is shown on the
        plot as 'Plot error' instead of reaching the editor."""
        try:
            if mode == 'histogram':
                self._plot_histogram(samples, x)
            elif mode == 'dot':
                self._plot_dot(samples, x, y, color)
            elif mode == 'pseudocolor':
                self._plot_pseudocolor(samples, x, y)
            elif mode == 'contour':
                self._plot_contour(samples, x, y)
        except Exception as exc:  # noqa: BLE001 - shown as an error on the plot; a bad plot must not crash the editor
            self.ax.text(0.5, 0.5, f'Plot error:\n{exc}',
                         ha='center', va='center',
                         transform=self.ax.transAxes, fontsize=10, color='red')

    def _replot_overlays(self, samples, x, y, mode):
        """The auto-clean removed events and the backgated populations over
        the base plot; each one that fails is noted and skipped."""
        # Overlay auto-clean-removed events (red, on top) when requested.
        try:
            self._overlay_removed_events(samples, x, y, mode)
        except Exception as exc:  # noqa: BLE001 - noted; a failed cleaned-out overlay must not break the plot
            note("cleaned-out overlay not drawn", exc)
        # Backgating: project selected populations onto the current plot.
        try:
            self._overlay_backgate(samples, x, y)
        except Exception as exc:  # noqa: BLE001 - noted; a failed backgate overlay must not break the plot
            note("backgate overlay not drawn", exc)

    def _replot_axes(self, samples, mode, x, y):
        """Axis labels, then each axis's display scale and range, anchored on
        the first plotted sample's data (or, for a histogram, on the array it
        binned)."""
        self.ax.set_xlabel(self._fmt_channel(x), fontsize=9)
        if mode != 'histogram' and y:
            self.ax.set_ylabel(self._fmt_channel(y), fontsize=9)

        # Apply per-channel scale + range. Sample data from the FIRST
        # plotted sample (when one exists) gives the symlog linthresh a
        # data-driven anchor. Done AFTER plotting so the underlying
        # density / scatter has been drawn into linear coords; the
        # scale change is purely a display transform.
        first = samples[0] if samples else None
        sample_data = None
        if mode == 'histogram' and getattr(self, '_hist_x_anchor', None) is not None:
            # Anchor the symlog cofactor on the SAME array the histogram binned
            # on, so the screen-uniform bins and the axis transform agree.
            sample_data = self._hist_x_anchor
        elif first and x and first in self._samples:
            sdf = self._samples[first].data
            if x in sdf.columns:
                sample_data = sdf[x].values
        self._apply_axis_to_ax(x, 'x', sample_data)
        if mode != 'histogram' and y:
            ydata = None
            if first and y and first in self._samples:
                sdf = self._samples[first].data
                if y in sdf.columns:
                    ydata = sdf[y].values
            self._apply_axis_to_ax(y, 'y', ydata)

    def _replot_finish(self, samples, mode, x, y):
        """Everything drawn on the scaled axes, in order: highlight overlays,
        gates and the gate list, layout and home view, the kept zoom, gate
        labels, theme, the draw, the legend position, the gate tool and the
        slider panel."""
        # Highlight overlays sit on top of the base population. No-op
        # unless the user has switched to 'Highlight gated'.
        self._draw_highlight_overlays(
            samples, x, y if mode != 'histogram' else None)

        # Draw gates (shapes + threshold/interval lines) on top of the
        # overlays so they remain visible.
        self._draw_gates(x, y if mode != 'histogram' else None)
        self._refresh_gate_list()

        self.fig.tight_layout()
        self._home_view = (self.ax.get_xlim(), self.ax.get_ylim())
        self._apply_kept_zoom()            # the user's zoom, for this view
        # Gate names and frequencies, placed in each gate's visible part now
        # that the axes have their final layout and zoom.
        self._gate_label_artists = self._draw_gate_labels(
            x, y if mode != 'histogram' else None)
        self._apply_plot_theme()
        self.canvas.draw_idle()
        # A 'best' legend resolves during the draw — remember where it
        # landed so the next replot can reuse it (see _apply_legend).
        self._capture_legend_pos()

        # ax.clear() blew away any matplotlib Selector — reattach.
        self._activate_gate_tool()
        # Show/hide the histogram slider panel and resync ranges.
        self._sync_slider_panel()

    def _axis_view_funcs(self, channel, data_sample=None):
        """``(forward, inverse)`` callables mapping a channel's STORED data
        coordinate to screen position for its chosen display scale — or
        ``None`` when the channel's data is already linear (the caller then
        uses matplotlib's native linear/symlog/log scale, which has nicer
        tick locators).

        Fluor data is baked into a nonlinear transform space
        (``_channel_transform``, e.g. logicle). The underlying *linear
        intensity* is the canonical master; it is recovered with
        ``inverse_transform_values``. The chosen scale (linear / symlog /
        log) is then a pure VIEW of that intensity, composed as::

            forward(d) = view_forward(inverse_baked(d))
            inverse(p) = forward_baked(view_inverse(p))

        So every scale is an independent, equation-derived view of the same
        compensated intensity — no double-transform — and gates (kept in
        stored data coords) auto-follow the axis transform for free. symlog
        uses an arcsinh view whose cofactor is anchored on the data.
        """
        from .scales import view_funcs
        tm = self._channel_transform.get(channel, 'linear')
        scale = self._scale_of(channel)
        return view_funcs(tm, scale, data_sample)

    def _symlog_edges(self, lo, hi, n_bins, data_sample):
        """Bin edges uniform in matplotlib's symlog SCREEN transform (linear
        within ``linthresh``, log beyond), matching the native symlog display
        axis. Without this the density uses linear bins, which are far too
        coarse in the log decade (boxy artefacts ~10^3–10^4)."""
        from matplotlib.scale import SymmetricalLogTransform
        lt = self._symlog_linthresh(data_sample)
        t = SymmetricalLogTransform(10, lt, 1)
        slo = float(np.asarray(t.transform(np.array([float(lo)]))).ravel()[0])
        shi = float(np.asarray(t.transform(np.array([float(hi)]))).ravel()[0])
        if not (np.isfinite(slo) and np.isfinite(shi)) or shi <= slo:
            return self._hist_bin_edges(lo, hi, 'linear', n_bins)
        screen = np.linspace(slo, shi, int(n_bins) + 1)
        edges = np.unique(
            np.asarray(t.inverted().transform(screen), dtype=float).ravel())
        edges = edges[np.isfinite(edges)]
        if edges.size < 2:
            return self._hist_bin_edges(lo, hi, 'linear', n_bins)
        return edges.tolist()

    def _screen_uniform_edges(self, channel, lo, hi, n_bins, data_sample=None):
        """``n_bins + 1`` bin edges between data-coords ``lo`` and ``hi``,
        spaced uniformly in SCREEN space for the channel's display scale, so
        density bins aren't banded on a log / symlog / composite axis."""
        funcs = self._axis_view_funcs(channel, data_sample) if channel else None
        if funcs is None:
            scale = (self._scale_of(channel)
                     if channel else 'linear')
            if scale == 'symlog':
                return self._symlog_edges(lo, hi, n_bins, data_sample)
            return self._hist_bin_edges(lo, hi, scale, n_bins)
        fwd, inv = funcs
        slo = float(np.asarray(fwd(np.array([lo], dtype=float)))[0])
        shi = float(np.asarray(fwd(np.array([hi], dtype=float)))[0])
        if not (np.isfinite(slo) and np.isfinite(shi)) or shi <= slo:
            return self._hist_bin_edges(lo, hi, 'linear', n_bins)
        screen = np.linspace(slo, shi, int(n_bins) + 1)
        edges = np.unique(np.asarray(inv(screen), dtype=float))
        edges = edges[np.isfinite(edges)]
        if edges.size < 2:
            return self._hist_bin_edges(lo, hi, 'linear', n_bins)
        return edges.tolist()

    def _axis_bin_edges(self, vals, channel, n_bins):
        """Bin edges for `vals` in the channel's *display* space, over the
        effective view range (explicit per-channel range if set, else a
        robust 0.5–99.5 percentile). So density bins are visually uniform
        on log/symlog and track the zoom instead of the full data extent."""
        rng = self._channel_range.get(channel) if channel else None
        if rng is not None:
            lo, hi = float(rng[0]), float(rng[1])
        else:
            finite = vals[np.isfinite(vals)]
            if finite.size:
                lo, hi = (float(v) for v in np.percentile(finite, [0.5, 99.5]))
            else:
                lo, hi = 0.0, 1.0
        if hi <= lo:
            lo = float(np.min(vals)) if vals.size else 0.0
            hi = float(np.max(vals)) if vals.size else 1.0
            if hi <= lo:
                hi = lo + 1.0
        return np.asarray(
            self._screen_uniform_edges(channel, lo, hi, n_bins, data_sample=vals),
            dtype=float)

    def _density_scatter(self, xs, ys, xch=None, ych=None):
        """Density-coloured scatter.

        Two modes, controlled by the 'True Gaussian KDE' checkbox:
          • Off (default, FlowJo-style): O(n) 2D histogram + smoothing
            + per-event lookup. Handles tens of millions of events in
            sub-second on CPU.
          • On: scipy.stats.gaussian_kde — mathematically smoother but
            O(n^2). Subsamples aggressively and warns the user.

        `xch`/`ych` (channel names) let the histogram bin in the axis's own
        space (log/symlog/linear) so density isn't banded on a log view.
        """
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        finite = np.isfinite(xs) & np.isfinite(ys)
        xs = xs[finite]; ys = ys[finite]
        if xs.size == 0:
            return

        true_kde = (hasattr(self, 'true_kde_var')
                    and self.true_kde_var.get())

        if true_kde:
            self._density_scatter_truekde(xs, ys)
        else:
            self._density_scatter_histogram(xs, ys, xch, ych)

    def _density_scatter_histogram(self, xs, ys, xch=None, ych=None):
        from .density import event_density
        from .theme import density_cmap
        BINS         = 256
        # No second cap here: _get_df already caps each sample at Max points
        # (while downsampling is on), as the tip and the tree rows say. A cap
        # on the pooled events would split one sample's share among all.
        try:
            # Bin in each axis's display space over the effective view
            # range — uniform linear bins would band on a log/symlog axis.
            x_edges = self._axis_bin_edges(xs, xch, BINS)
            y_edges = self._axis_bin_edges(ys, ych, BINS)
            # Smoothed per-event density (histogram2d → pad → gaussian → cubic
            # interpolation); see openflo.density.event_density.
            z = event_density(xs, ys, x_edges, y_edges)
            xs_d, ys_d, z_d = xs, ys, z
            order = z_d.argsort()
            self.ax.scatter(xs_d[order], ys_d[order], c=z_d[order],
                            cmap=density_cmap(), s=2, alpha=0.85, linewidths=0,
                            norm=self._density_norm(z_d), rasterized=True)
        except Exception as exc:  # noqa: BLE001 - noted; density failure falls back to a flat scatter
            note("pseudocolor: density failed; flat scatter fallback", exc)
            self.ax.scatter(xs, ys, s=2, alpha=0.4,
                            color='steelblue', linewidths=0,
                            rasterized=True)

    def _density_scatter_truekde(self, xs, ys):
        """True scipy gaussian_kde path. The subsample + KDE maths lives in
        openflo.density.kde_density; here we post the trade-off status and draw
        (with a flat-scatter fallback)."""
        from .density import kde_density
        from .prefs import load_density_binned
        from .theme import density_cmap
        try:
            binned = load_density_binned()
            xs_d, ys_d, z, n_src = kde_density(xs, ys, binned=binned)
            if n_src < xs.size:
                try:
                    form = "Binned KDE" if binned else "True KDE"
                    self.status_var.set(
                        f"{form} on {n_src:,} source / {xs_d.size:,} "
                        f"display events (subsampled from {xs.size:,}).")
                except TclError:
                    pass
            order = z.argsort()
            self.ax.scatter(xs_d[order], ys_d[order], c=z[order],
                            cmap=density_cmap(), s=2, alpha=0.7, linewidths=0,
                            norm=self._density_norm(z), rasterized=True)
        except Exception as exc:  # noqa: BLE001 - noted; KDE failure falls back to a flat scatter
            note("pseudocolor/KDE failed; flat scatter fallback", exc)
            self.ax.scatter(xs, ys, s=2, alpha=0.4,
                            color='steelblue', linewidths=0,
                            rasterized=True)

    def _plot_contour(self, samples, x, y):
        """Smoothed density contours with outlier scatter underneath.

        Same O(n) histogram-based density as the pseudocolor path —
        gaussian_kde is overkill for flow data and doesn't scale.

        Each sample contributes:
          • A 128×128 2D histogram density, smoothed with gaussian_filter,
            rendered as 8 contour levels from 5% → 95% of peak so the
            outer line traces the population edge, not just the dense core.
          • A faint per-event scatter beneath the lines (master 'Contour
            scatter' toggle). Events below the lowest contour level are
            'outliers'; the 'Outliers' sub-toggle gates just those, so the
            scatter can show the within-population points only.
        """
        if not y:
            return
        from scipy.ndimage import gaussian_filter

        GRID            = 128
        SMOOTH_SIGMA    = 1.5
        LEVELS_FROM     = 0.05
        LEVELS_TO       = 0.95
        N_LEVELS        = 8
        MAX_OUTLIER_PTS = 30_000

        rng = np.random.default_rng(42)

        for name in samples:
            df = self._get_df(name, x, y)
            if df.empty or x not in df.columns or y not in df.columns:
                continue
            xv = np.asarray(df[x].values, dtype=float)
            yv = np.asarray(df[y].values, dtype=float)
            finite = np.isfinite(xv) & np.isfinite(yv)
            xv = xv[finite]; yv = yv[finite]
            if xv.size < 10:
                note(f"contour: {name}: only {xv.size} finite points, skipped", None)
                continue
            try:
                xmin, xmax = float(xv.min()), float(xv.max())
                ymin, ymax = float(yv.min()), float(yv.max())
                if xmin == xmax or ymin == ymax:
                    note(f"contour: {name}: degenerate range, skipped", None)
                    continue

                # 2% padding so outliers don't sit on the axis edge.
                xpad = (xmax - xmin) * 0.02
                ypad = (ymax - ymin) * 0.02
                xmin -= xpad; xmax += xpad
                ymin -= ypad; ymax += ypad

                color = self._color_for(name)

                # 1) Histogram-based density on the FULL population
                #    (O(n) — no subsampling needed). Bin in each axis's
                #    display space so the grid (and the contour lines) are
                #    even on a log/symlog axis.
                x_edges = self._axis_bin_edges(xv, x, GRID)
                y_edges = self._axis_bin_edges(yv, y, GRID)
                hist, x_edges, y_edges = np.histogram2d(
                    xv, yv, bins=[x_edges, y_edges])
                hist = gaussian_filter(hist, sigma=SMOOTH_SIGMA)
                fmax = float(hist.max())
                if fmax <= 0:
                    note(f"contour: {name}: zero-density grid, skipped", None)
                    continue

                # 2) Scatter beneath the contours (master 'Contour scatter'
                #    toggle). Each event's density classifies it as inside the
                #    contoured population (>= the lowest contour level) or an
                #    outlier below it; the 'Outliers' sub-toggle gates only the
                #    latter, so it can show just the within-population points.
                show_scatter = (getattr(self, 'contour_scatter_var', None)
                                is None or self.contour_scatter_var.get())
                show_outliers = (getattr(self, 'contour_outliers_var', None)
                                 is None or self.contour_outliers_var.get())
                if show_scatter:
                    nbx, nby = len(x_edges) - 1, len(y_edges) - 1
                    ex = np.clip(np.searchsorted(x_edges, xv, side='right') - 1,
                                 0, nbx - 1)
                    ey = np.clip(np.searchsorted(y_edges, yv, side='right') - 1,
                                 0, nby - 1)
                    zev = hist[ex, ey]
                    keep = (np.ones(xv.size, dtype=bool) if show_outliers
                            else (zev >= fmax * LEVELS_FROM))
                    sx, sy = xv[keep], yv[keep]
                    if sx.size > MAX_OUTLIER_PTS:
                        out_idx = rng.choice(sx.size, MAX_OUTLIER_PTS,
                                             replace=False)
                        sx, sy = sx[out_idx], sy[out_idx]
                    if sx.size:
                        self.ax.scatter(sx, sy, s=1.5, alpha=0.18,
                                        color=color, linewidths=0,
                                        rasterized=True)

                # 3) Convert edges to centres for matplotlib.contour, then
                #    surround the density with a ring of zeros so every level
                #    forms a CLOSED loop (a population running to the binning
                #    edge would otherwise produce open contours).
                xc = 0.5 * (x_edges[:-1] + x_edges[1:])
                yc = 0.5 * (y_edges[:-1] + y_edges[1:])
                hist = np.pad(hist, 1, mode='constant', constant_values=0.0)
                xc = np.concatenate([[xc[0] - (xc[1] - xc[0])], xc,
                                     [xc[-1] + (xc[-1] - xc[-2])]])
                yc = np.concatenate([[yc[0] - (yc[1] - yc[0])], yc,
                                     [yc[-1] + (yc[-1] - yc[-2])]])
                xx, yy = np.meshgrid(xc, yc, indexing='ij')
                levels = np.linspace(fmax * LEVELS_FROM,
                                     fmax * LEVELS_TO,
                                     N_LEVELS)
                self.ax.contour(xx, yy, hist, levels=levels,
                                colors=[color], linewidths=1.1, alpha=0.9)

                # Legend stub.
                self.ax.plot([], [], color=color, label=name)
            except Exception as exc:
                import traceback
                note(f"contour: {name} not drawn", exc)
                traceback.print_exc()
                raise
        if len(samples) > 1:
            self._apply_legend(fontsize=8)

    def _backgate_color(self, sname, gid, idx):
        """Backgate overlay colour for a population: its gate colour if one is
        set (so 'Set colour…' from the tree or the legend swatch applies here
        too), else a stable fallback from the backgate palette."""
        from .group_palettes import SAFE_GATE_COLORS, safe_gate_color
        from .theme import gate_look
        g = self._sample_gates.get(sname, {}).get(gid) or {}
        if gate_look()[0]:
            # Preferences > Color-blind safe colors: Okabe-Ito instead of
            # the red/green-adjacent fallback set and automatic gate colours.
            return (safe_gate_color(g.get('color'))
                    or SAFE_GATE_COLORS[idx % len(SAFE_GATE_COLORS)])
        return g.get('color') or self._BACKGATE_COLORS[idx % len(self._BACKGATE_COLORS)]

    def _overlay_backgate(self, samples, x, y):
        """Project each backgate target population onto the current plot in its
        own colour, on top. The population's cumulative gate mask is computed
        on its sample's full data, then those events are drawn at the current
        x/y — so you can see where a downstream population sits on any axes.
        Each target gets a clickable legend row (on/off · density · colour)."""
        targets = self._backgate
        if not targets:
            return
        from . import plotcache as _pcm
        rng = np.random.default_rng(42)
        CAP = 60_000
        full = self._gate_density_full or set()
        hidden = self._backgate_hidden or set()
        rows = []                 # legend rows: one per resolvable target
        for i, (sname, gid) in enumerate(targets):
            match = (sname, gid) not in full     # default: scaled to the cloud
            on = (sname, gid) not in hidden
            s = self._samples.get(sname)
            if s is None:
                continue
            sample_gates = self._sample_gates.get(sname, {})
            if gid not in sample_gates:
                continue
            alias = self._axis_alias_for_sample(s, [x, y])
            cols = self._plotcache_cols(s, [x, y], alias)
            if not cols:
                continue
            # The population's mask on ALL events (cached), then the rows with
            # a value on these axes — counted, not copied.
            try:
                spec = self._plotcache_popspec(sname, gid)
                n_full = self._plotcache_counts(sname, [gid])[gid]
                elig = self._plotcache_and(len(s.data), self._plotcache_valid(sname, cols),
                                    self._plotcache_population(sname, spec))
            except Exception as exc:  # noqa: BLE001 - noted; one population that cannot be backgated is skipped
                note(f"backgate: {sname}/{gid} skipped", exc)
                continue
            ntot = elig[1]
            if ntot == 0:
                continue
            color = self._backgate_color(sname, gid, i)
            label = self._population_path(
                sample_gates, gid,
                transforms=self._display_transforms(sname))
            if len(samples) > 1:
                label = f'{sname} › {label}'
            n_shown = n_full
            if on:
                # Match the cloud's display fraction so the overlay's dot
                # density is comparable to the background, not always full/60k.
                if match:
                    shown, total = self._sample_display_count(sname)
                    frac = (shown / total) if total else 1.0
                    draw_cap = min(CAP, max(1, int(round(ntot * frac))))
                else:
                    draw_cap = CAP
                cap = draw_cap if ntot > draw_cap else None
                pick = self._plotcache_rows(sname, cols, spec, cap,
                                     _pcm.stable_seed(sname, x, y, cap, 'bg'),
                                     eligible=elig, tag='backgate')
                sub = self._plotcache_frame(s, pick, alias)
                n_shown = len(sub)
                if y:
                    self.ax.scatter(sub[x].to_numpy(dtype=float),
                                    sub[y].to_numpy(dtype=float),
                                    s=8, c=color, alpha=0.9, linewidths=0,
                                    marker='o', zorder=6, rasterized=True)
                else:
                    # Histogram mode: rug ticks at the population's x-values.
                    xv = sub[x].to_numpy(dtype=float)
                    xv = xv[np.isfinite(xv)]
                    if xv.size > draw_cap:
                        xv = rng.choice(xv, draw_cap, replace=False)
                    ybot, ytop = self.ax.get_ylim()
                    self.ax.vlines(xv, ybot, ybot + (ytop - ybot) * 0.04,
                                   color=color, alpha=0.5, linewidth=0.5,
                                   zorder=6)
            if on and match and n_shown < n_full:
                cnt = f'{n_shown:,} of {n_full:,}'
            else:
                cnt = f'n={n_full:,}'
            rows.append({'target': (sname, gid), 'color': color, 'on': on,
                         'match': match, 'label': f'{label} ({cnt})'})
        self._draw_backgate_legend(rows)

    def _draw_backgate_legend(self, rows):
        """Custom clickable legend: per backgate a colour swatch (→ Set
        colour), an on/off dot, and a ☑/☐ density box. Draggable by its header
        and collapsible (▾/▸). Picks route through _on_canvas_pick via the
        artist→(action, target) map; the box's bbox is recorded so plot clicks
        over it don't fall through to gate creation."""
        self._backgate_legend_pick = {}
        self._backgate_legend_artists = []
        self._backgate_legend_rows = rows
        self._backgate_legend_bbox = None
        self._backgate_legend_header = None
        if not rows:
            return
        import matplotlib.patches as mpatches
        ax = self.ax
        ax0, top = self._backgate_legend_anchor
        collapsed = self._backgate_legend_collapsed
        ROW_H, GREY = 0.046, '#9a9a9a'
        # Theme-aware neutrals so the legend reads on a dark plot too.
        _pp = current_palette()
        INK = _pp.get('plot_fg', '#222222')        # header / glyphs / on-text
        BOX_FACE = _pp.get('plot_bg', 'white')
        BOX_EDGE = _pp.get('plot_spine', '#cfcfcf')
        HEAD_H, W = 0.034, 0.46
        n = 0 if collapsed else len(rows)
        x_sw = ax0
        x_on, x_den, x_lbl = ax0 + 0.032, ax0 + 0.064, ax0 + 0.096
        body_h = n * ROW_H
        box_top = top + 0.004
        box_bot = top - HEAD_H - body_h - 0.006

        def _keep(artist):
            self._backgate_legend_artists.append(artist)
            return artist

        bg = mpatches.FancyBboxPatch(
            (ax0 - 0.012, box_bot), W, box_top - box_bot,
            transform=ax.transAxes, boxstyle='round,pad=0.004',
            facecolor=BOX_FACE, edgecolor=BOX_EDGE, alpha=0.88, zorder=9)
        _keep(ax.add_patch(bg))
        # Header (drag handle): collapse glyph + title + count.
        hy = top - HEAD_H * 0.4
        col_glyph = _keep(ax.text(
            x_sw, hy, '▸' if collapsed else '▾', transform=ax.transAxes,
            fontsize=9, va='center', ha='center', color=INK,
            picker=True, zorder=10))
        self._backgate_legend_pick[col_glyph] = ('collapse', None)
        _keep(ax.text(x_sw + 0.022, hy, f'backgate ({len(rows)})',
                      transform=ax.transAxes, fontsize=8, fontweight='bold',
                      color=INK, va='center', ha='left', zorder=10))
        self._backgate_legend_header = (ax0 - 0.012, top - HEAD_H,
                                        ax0 - 0.012 + W, box_top)
        for r, row in enumerate(rows if not collapsed else []):
            y = top - HEAD_H - (r + 0.5) * ROW_H
            on, match, color, tgt = (row['on'], row['match'],
                                     row['color'], row['target'])
            sw = _keep(ax.text(x_sw, y, '■', color=(color if on else GREY),
                       transform=ax.transAxes, fontsize=11, va='center',
                       ha='center', picker=True, zorder=10))
            ong = _keep(ax.text(x_on, y, '◉' if on else '◯', color=INK,
                        transform=ax.transAxes, fontsize=10, va='center',
                        ha='center', picker=True, zorder=10))
            deng = _keep(ax.text(x_den, y, '☑' if match else '☐',
                         color=(INK if on else GREY),
                         transform=ax.transAxes, fontsize=10, va='center',
                         ha='center', picker=True, zorder=10))
            lt = _keep(ax.text(x_lbl, y, row['label'],
                       color=(INK if on else GREY),
                       transform=ax.transAxes, fontsize=8, va='center',
                       ha='left', picker=True, zorder=10))
            self._backgate_legend_pick[sw] = ('color', tgt)
            self._backgate_legend_pick[ong] = ('toggle', tgt)
            self._backgate_legend_pick[deng] = ('density', tgt)
            self._backgate_legend_pick[lt] = ('toggle', tgt)
        self._backgate_legend_bbox = (ax0 - 0.012, box_bot,
                                      ax0 - 0.012 + W, box_top)

    def _draw_highlight_overlays(self, samples, x, y):
        """For EVERY enabled gate (root, intermediate, or leaf) in each
        sample's own gate tree, overlay its cumulative-chain events on
        the base plot in the gate's colour. Parents drawn first so
        children's smaller, more-specific populations sit on top —
        FlowJo-style nested-population rendering. No-op outside
        'highlight' mode."""
        if (not hasattr(self, 'gate_display_var')
                or self.gate_display_var.get() != 'highlight'):
            return
        from .gate_eval import cumulative_gate_mask
        from .group_palettes import safe_gate_color
        from .theme import gate_look

        is_hist = (y is None)
        safe = gate_look()[0]      # Preferences > Color-blind safe colors

        for name in samples:
            sample_gates = self._sample_gates.get(name, {})
            if not sample_gates:
                continue
            order = [gid for gid in self._gates_topological_for(sample_gates)
                     if sample_gates[gid].get('enabled', True)]
            if not order:
                continue
            # A histogram bins the events its curve is drawn from (no scatter
            # 'Max points' cap), so a gate's Count is of those same events.
            df = self._get_df(name, x, y, for_hist=is_hist)
            if df.empty or x not in df.columns or (y and y not in df.columns):
                continue
            # Use the same full-data auto-clean masks as filter mode so a
            # cleaning gate flags the SAME events here (otherwise the time-
            # binned methods would recompute on this downsampled / dropna'd
            # subset and disagree with the filtered view).
            overrides = self._autoclean_overrides(name, df)
            cache = {}                             # one chain walk per sample
            df_full = None                         # lazy full-density df
            for gid in order:
                # Population marked full-density (☐ in the density column) draws
                # from the un-downsampled data; the default scaled view uses the
                # same downsampled cloud as the background.
                # A histogram's gate curves come from the histogram's events,
                # so a Count reads against the curve under them.
                if not is_hist and (name, gid) in self._gate_density_full:
                    if df_full is None:
                        df_full = self._get_df(name, x, y, downsample=False)
                    gdf = df_full
                    if gdf.empty or x not in gdf.columns or (y and y not in gdf.columns):
                        continue
                    # The population's mask on all events is cached; take the
                    # rows this frame holds instead of re-gating every event.
                    mask = self._plotcache_mask_on(name, gid, gdf)
                else:
                    gdf = df
                    if gdf.empty or x not in gdf.columns or (y and y not in gdf.columns):
                        continue
                    mask = cumulative_gate_mask(sample_gates, gid, gdf,
                                                overrides=overrides, cache=cache)
                if not mask.any():
                    continue
                color = sample_gates[gid].get('color', '#e6194b')
                if safe:
                    color = safe_gate_color(color)
                lbl = f'{name}:{gid}' if len(samples) > 1 else f'gate {gid}'
                if is_hist:
                    self._draw_hist_highlight(name, gdf[x].values[mask], color,
                                              lbl)
                else:
                    xv = np.asarray(gdf[x].values[mask])
                    yv = np.asarray(gdf[y].values[mask])
                    self.ax.scatter(xv, yv, s=4, alpha=0.85,
                                    color=color, linewidths=0,
                                    rasterized=True, label=lbl)
        handles, _ = self.ax.get_legend_handles_labels()
        if handles:
            self._apply_legend(fontsize=8, framealpha=0.85)

    def _draw_hist_highlight(self, name, values, color, lbl):
        """One gate's curve over sample ``name``'s histogram: binned on the
        histogram's own edges, smoothed with the sample curve's kernel (so
        on Count it never rises above the curve it is part of) and scaled
        for the histogram's Y mode (``_hist_curve``) as FlowJo draws a gated
        population over its parent: Count is the gate's events per bin,
        % of Max puts the gate's own tallest bin at 100, Fraction is per bin
        over the gate's events. Nothing is drawn without finite values or
        without a histogram."""
        edges = getattr(self, '_hist_edges', None)
        size = (getattr(self, '_hist_sizes', None) or {}).get(name)
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if edges is None or arr.size == 0:
            return
        from scipy.ndimage import gaussian_filter1d
        counts = np.histogram(arr, bins=edges)[0]
        yprof = self._hist_curve(counts, arr.size, len(edges) - 1,
                                 self._hist_y_mode(), gaussian_filter1d,
                                 kernel_size=size)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.ax.fill_between(centers, yprof, color=color, alpha=0.40,
                             linewidth=0)
        self.ax.plot(centers, yprof, color=color, linewidth=1.3, label=lbl)

    # ── a zoom that survives redraws ─────────────────────────────────────
    #
    # A replot clears the axes and refits them, which would throw the user's
    # zoom away on every gate edit, sample toggle or tab switch. The zoom is kept
    # for the view it was made on (axes, mode and their scales) and put
    # back after each replot of that same view; Reset forgets it.

    def _zoom_key(self):
        try:
            x = resolve_channel(self.x_combo.get())
            y = resolve_channel(self.y_combo.get())
            mode = self.mode_var.get()
        except (TclError, AttributeError):  # no zoom key while widgets are rebuilding (gone, or not built yet)
            return None
        y = None if mode == 'histogram' else y
        return (x, y, mode, self._channel_scale.get(x),
                self._channel_scale.get(y) if y else None)

    def _remember_zoom(self):
        """Keep the live axes' limits for this view."""
        try:
            self._kept_zoom = {'key': self._zoom_key(),
                               'xlim': [float(v) for v in self.ax.get_xlim()],
                               'ylim': [float(v) for v in self.ax.get_ylim()]}
        except Exception:  # noqa: BLE001 - remembering zoom is best-effort
            pass

    def _keep_zoom(self, view):
        """Keep a zoom given as a view dict (``x``, ``y``, ``mode``,
        ``xlim``, ``ylim``, scales) -- a tab's -- for its view."""
        if not view or not (view.get('xlim') or view.get('ylim')):
            self._kept_zoom = None
            return
        mode = view.get('mode')
        y = None if mode == 'histogram' else view.get('y')
        self._kept_zoom = {
            'key': (view.get('x'), y, mode,
                    view.get('xscale') or self._channel_scale.get(
                        view.get('x')),
                    (view.get('yscale') or self._channel_scale.get(y))
                    if y else None),
            'xlim': view.get('xlim'), 'ylim': view.get('ylim')}

    def _apply_kept_zoom(self):
        kz = getattr(self, '_kept_zoom', None)
        if not kz or kz.get('key') != self._zoom_key():
            return
        try:
            if kz.get('xlim'):
                self.ax.set_xlim(*kz['xlim'])
            if kz.get('ylim') and kz['key'][2] != 'histogram':
                self.ax.set_ylim(*kz['ylim'])
        except Exception:  # noqa: BLE001 - restoring remembered zoom is best-effort
            pass

    def _reset_plot_view(self):
        """Restore the data-fit view (recomputes scales/limits from scratch)."""
        self._kept_zoom = None
        self._schedule_replot(0)
        self.status_var.set("Plot view reset.")

    def _toggle_zoom_tool(self):
        """Enter/leave zoom-to mode: grey out the gating tools while active so
        a drag zooms (rectangle) instead of creating a gate."""
        self._zoom_mode = bool(self._zoom_mode_var.get())
        for w in getattr(self, '_gate_tool_widgets', []):
            try:
                w.state(['disabled'] if self._zoom_mode else ['!disabled'])
            except TclError:
                pass
        self.status_var.set(
            "Zoom tool ON — drag a rectangle on the plot to zoom in "
            "(gating is paused)." if self._zoom_mode
            else "Zoom tool off — gating tools re-enabled.")

    def _zoomed_lims(self, axis, factor, centre=None):
        """``axis``'s ('x' or 'y') limits scaled by ``factor`` around
        ``centre`` (data units; the visible middle when None), in the axis's
        own display scale -- log, symlog, logicle or asinh as drawn -- so a
        zoom keeps its centre in place and never asks for a negative limit
        on a log axis. Zooming out stops at MAX_ZOOM_OUT times the span of
        the plot as drawn (``_home_view``); limits that would not be finite
        numbers are left as they are."""
        ax_obj = self.ax.xaxis if axis == 'x' else self.ax.yaxis
        lims = self.ax.get_xlim() if axis == 'x' else self.ax.get_ylim()
        tr = ax_obj.get_transform()          # data -> display-scale units
        with np.errstate(all='ignore'):
            lo, hi = (float(v) for v in tr.transform(
                _scale_safe_lims(ax_obj, lims)))
            c = ((lo + hi) / 2 if centre is None
                 else float(tr.transform(np.asarray([centre], float))[0]))
            home = self._home_span(axis, tr)
            if factor > 1 and np.isfinite(home) and abs(hi - lo) > 0:
                factor = max(1.0, min(factor,
                                      MAX_ZOOM_OUT * home / abs(hi - lo)))
            new = np.asarray([c + (lo - c) * factor, c + (hi - c) * factor])
            out = tr.inverted().transform(new)
        if not np.all(np.isfinite(out)):
            return float(lims[0]), float(lims[1])
        return float(out[0]), float(out[1])

    def _home_span(self, axis, tr):
        """The span of ``axis``'s limits as last drawn (``_home_view``), in
        display-scale units through ``tr``; NaN when unknown. A non-positive
        limit on a log axis counts as the smallest positive data value, as
        in ``_zoomed_lims``."""
        home = self._home_view
        if not home:
            return float('nan')
        lims = home[0] if axis == 'x' else home[1]
        ax_obj = self.ax.xaxis if axis == 'x' else self.ax.yaxis
        a, b = tr.transform(_scale_safe_lims(ax_obj, lims))
        span = abs(float(b) - float(a))
        return span if np.isfinite(span) and span > 0 else float('nan')

    def _zoom_about(self, factor, cx=None, cy=None):
        """Zoom both axes by ``factor`` (<1 in, >1 out) around (cx, cy), in
        each axis's own scale. Shared by +/-, Ctrl+/- and the mouse wheel."""
        self.ax.set_xlim(*self._zoomed_lims('x', factor, cx))
        self.ax.set_ylim(*self._zoomed_lims('y', factor, cy))

    def _zoom_step(self, factor, cx=None, cy=None):
        """Zoom in/out around (cx, cy), the current plot centre when None
        (for the +/- buttons, since the cursor isn't over the plot)."""
        try:
            self._zoom_about(factor, cx, cy)
            self._remember_zoom()
            self.canvas.draw_idle()
        except Exception:  # noqa: BLE001 - wheel zoom is best-effort
            pass

    def _swap_axes(self):
        """Swap the X and Y axis channels and replot. Scale/range follow
        because they're keyed by channel name, not axis slot."""
        try:
            x, y = self.x_combo.get(), self.y_combo.get()
        except TclError:
            return
        if not x or not y or x == y:
            return
        self.x_combo.set(y)
        self.y_combo.set(x)
        self._schedule_replot(0)
        self.status_var.set(f"Axes swapped — X: {y}   Y: {x}")

    def _apply_axis_to_ax(self, channel, axis_letter, data_sample=None):
        """Apply this channel's display scale + range to the matplotlib axes.

        Called at the end of ``_replot`` for both X and Y (when present).

        For a channel whose data is baked into a nonlinear transform
        (logicle/hyperlog/asinh/log), linear/symlog/log are rendered as
        composite FuncScale VIEWS of the underlying linear intensity (see
        ``_axis_view_funcs``) — proper, independent views with no double-
        transform, and gates auto-follow. Linear-data channels (scatter)
        use matplotlib's native linear/symlog/log scale; for symlog we pick
        a ``linthresh`` from the data (5th percentile of |data|), else 1.0.
        """
        scale = self._scale_of(channel)
        set_scale = (self.ax.set_xscale if axis_letter == 'x'
                     else self.ax.set_yscale)
        set_lim   = (self.ax.set_xlim if axis_letter == 'x'
                     else self.ax.set_ylim)
        funcs = self._axis_view_funcs(channel, data_sample)
        try:
            if funcs is not None:
                set_scale('function', functions=funcs)
                # matplotlib ticks a FuncScale in the STORED coordinate: a
                # logicle axis would read 0.0 .. 1.2, and '0.6' is an
                # intensity of ~4,250. Tick at round intensities and say them.
                from .scales import intensity_ticker
                ticker = intensity_ticker(
                    self._channel_transform.get(channel, 'linear'),
                    self._scale_of(channel),
                    data_sample)
                if ticker is not None:
                    axis = (self.ax.xaxis if axis_letter == 'x'
                            else self.ax.yaxis)
                    axis.set_major_locator(ticker[0])
                    axis.set_major_formatter(ticker[1])
            elif scale == 'log':
                set_scale('log')
                # Decades as 10^k; zoomed inside a decade, round values
                # rather than matplotlib's overprinted minor-tick labels.
                from matplotlib.ticker import NullFormatter

                from .scales import native_log_ticker
                axis = self.ax.xaxis if axis_letter == 'x' else self.ax.yaxis
                loc, fmt = native_log_ticker()
                axis.set_major_locator(loc)
                axis.set_major_formatter(fmt)
                axis.set_minor_formatter(NullFormatter())
            elif scale == 'symlog':
                # Same linthresh the density binning uses → bins align with
                # the axis (no boxy artefacts in the log decade).
                set_scale('symlog',
                          linthresh=self._symlog_linthresh(data_sample))
            else:
                set_scale('linear')
                # Native linear axis (scatter, Time): '50K', '100K' rather
                # than matplotlib's '50000' or an offset '1e5' in the corner.
                from .scales import linear_tick_formatter
                axis = self.ax.xaxis if axis_letter == 'x' else self.ax.yaxis
                axis.set_major_formatter(linear_tick_formatter())
        except Exception:  # noqa: BLE001 - bad scale for the data (e.g. log of non-positives); falls back to linear
            # E.g. log scale with non-positive data — fall back silently
            # to linear rather than crashing the plot.
            try:
                set_scale('linear')
            except Exception:  # noqa: BLE001 - scale fallback is best-effort
                pass
        rng = self._channel_range.get(channel)
        if rng is not None:
            try:
                set_lim(rng[0], rng[1])
            except Exception:  # noqa: BLE001 - invalid range for this scale; keep automatic limits
                pass

    def _overlay_removed_events(self, samples, x, y, mode):
        """Draw the auto-clean-removed events on TOP of the current plot in
        red, so cleaning artefacts stay visible against the full sample even
        at a tiny error rate. Bypasses the display cap (surfacing the few
        dropped events is the whole point). Toggled by ``show_removed_var``.

        Scatter modes overlay the removed events as red dots; histogram mode
        overlays their channel distribution as a red curve scaled to the axis
        height (location, not magnitude — labelled as such)."""
        if not (getattr(self, 'show_removed_var', None)
                and self.show_removed_var.get()):
            return
        if mode == 'histogram':
            _overlay_removed_histogram(self, samples, x)
        else:
            _overlay_removed_scatter(self, samples, x, y)

    def _plot_histogram(self, samples, x):
        """Overlay per-sample density histograms of channel ``x``.

        Two failure modes the naïve ``ax.hist(df[x].values, bins=200,
        density=True)`` hits and that this implementation works around:

        1. **Non-finite values.** If any sample's column contains NaN /
           ±inf, matplotlib's histogram silently skips the offending
           bin or renders empty. Filter them up-front.
        2. **Vastly different ranges across samples / channels.** When
           sample A has data on logicle scale (~0–1) and sample B has
           raw scale (0–262144), matplotlib auto-ranges to the union →
           sample A collapses into a single bin at zero, sample B's
           bars become invisibly short. Use a robust per-sample percentile
           clip (0.1–99.9) unioned across samples, then pin every
           sample's bins to the same edges so the overlay is comparable.
        """
        # Per sample: the robust range, the bin counts and the unplottable
        # count come from editor_plotcache, keyed by the sample's data
        # version, population, cap, channel and the exact bin edges — the
        # values are computed on the same events as an uncached pass, so the
        # curves and numbers match it; a repeat view (or a sample the background
        # warm-up reached) skips the pass over every event.
        from . import plotcache as _pcm
        # What the highlight overlay draws each gate on: this plot's bin
        # edges and each sample's event count (its smoothing kernel).
        self._hist_edges = None
        self._hist_sizes = {}
        store = self._plotcache_store()
        series = []          # [name, spec, (size, lo, hi), finite values|None]
        # The FMO control of this channel (FMO gating), drawn in grey behind
        # the samples, with each one's % at or above the channel's threshold
        # gate in the legend: the FMO-overlay histogram flow figures show.
        fmo = self._hist_fmo(samples, x)
        for name in list(samples) + ([fmo] if fmo else []):
            hs = self._plotcache_hist_spec(name, x)
            if hs is None:
                continue
            skey = self._plotcache_hist_key(name, hs, 'hstat')
            st = store.get(skey)
            arr = None
            if st is None:
                arr = self._plotcache_hist_values(name, hs)
                st = self._plotcache_hist_stats(arr)
                store.put(skey, st, 128)
            if not st[0]:
                continue
            series.append([name, hs, st, arr])

        if not series:
            self._hist_x_anchor = None
            self.ax.text(0.5, 0.5,
                         f'No finite data for "{x}" — nothing to plot.',
                         ha='center', va='center', transform=self.ax.transAxes,
                         fontsize=10, color='#888')
            return

        # Union of robust per-sample [p0.1, p99.9] ranges, then a small
        # symmetric pad so the tails are visible. Falls back to (min,max)
        # for very small samples.
        native_log = self._hist_native_log(x)
        lo, hi = self._plotcache_hist_range([it[2] for it in series],
                                            native_log)

        # Bin edges spaced uniformly in SCREEN space for the channel's
        # display scale (composite FuncScale view for nonlinear-baked
        # channels, else log/linear), so bins look even on the axis.
        NBINS = 256
        # A symlog view anchors its cofactor on the data: stash the exact
        # array the bins are built on so _replot anchors the axis on the SAME
        # data (otherwise the symlog bins/axis disagree — banding). No other
        # scale reads it, so it is only materialised for symlog.
        if self._plotcache_needs_anchor(x):
            if series[0][3] is None:
                series[0][3] = self._plotcache_hist_values(series[0][0], series[0][1])
            self._hist_x_anchor = series[0][3]
        else:
            self._hist_x_anchor = None
        bin_edges = np.asarray(self._screen_uniform_edges(
            x, lo, hi, NBINS, data_sample=self._hist_x_anchor), dtype=float)
        edges_key = _pcm.edges_digest(bin_edges)
        self._hist_edges = bin_edges
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        # Y-axis mode (user-selectable):
        #   Fraction (default) — events per bin ÷ sample total (sums to 1).
        #   Count              — raw events per bin.
        #   % of Max           — each curve scaled so its tallest bin = 100.
        # Counts (not density=True): density divides by the bar's DATA-space
        # width, but bins are uniform in SCREEN space, so on a log/symlog/
        # composite axis their data widths vary enormously and density would
        # crush the bright tail while spiking the dim peak. Raw counts keep
        # the shape true and overlaid samples comparable.
        #
        # Each profile is rendered as a kernel-SMOOTHED filled curve rather
        # than raw step bars — the bars read as chunky/jagged, the smoothed
        # curve matches the FlowJo look (and the smooth pseudocolor).
        # Smoothing is adaptive: sparse populations get a wider kernel.
        from scipy.ndimage import gaussian_filter1d
        ymode = self._hist_y_mode()
        hist_scale = (self._scale_of(x)
                      if x else 'linear')
        hidden = 0
        total = 0
        cuts = self._hist_thresholds(x) if fmo else []
        for item in series:
            name, hs, st, arr = item
            size = st[0]
            self._hist_sizes[name] = size
            above = ''
            if cuts:
                if arr is None:
                    arr = self._plotcache_hist_values(name, hs)
                above = self._hist_above_text(name, x, arr, cuts)
            counts, hid = self._hist_series_counts(
                store, name, hs, arr, bin_edges, edges_key, hist_scale)
            item[3] = None                 # don't hold every sample's array
            hidden += hid
            total += size
            y = self._hist_curve(counts, size, NBINS, ymode,
                                 gaussian_filter1d)
            if name == fmo:
                self.ax.fill_between(centers, y, color=_FMO_GREY, alpha=0.22,
                                     linewidth=0)
                self.ax.plot(centers, y, color=_FMO_GREY, linewidth=1.2,
                             linestyle='--', label=f'FMO: {name}{above}')
                continue
            color = self._color_for(name)
            self.ax.fill_between(centers, y, color=color, alpha=0.30,
                                 linewidth=0)
            self.ax.plot(centers, y, color=color, linewidth=1.4,
                         label=f'{name}{above}')

        self.ax.set_ylabel(
            {'Count': 'count', '% of Max': '% of max'}.get(ymode, 'fraction'))
        # The x range is the bins'. On matplotlib's own log axis a
        # non-positive ``lo`` is not a place on the axis: kept as the limit,
        # it reads as 10^-1000 and the curve is a sliver at the right edge
        # of an axis about a thousand decades wide.
        if native_log:
            self.ax.set_xlim(float(bin_edges[0]), float(bin_edges[-1]))
        else:
            self.ax.set_xlim(lo, hi)

        # Say how many events the SCALE cannot place. A log axis cannot show a
        # non-positive value at all — on a compensated channel that is
        # routinely a third of the sample — and the curve looks exactly the
        # same whether it omitted none of them or all of them. Drawn on the
        # axes rather than the status line so it survives into an exported
        # panel. Deliberately not "outside the plotted range": the view is a
        # robust percentile, so that would fire on every plot and mean nothing.
        if hidden and total:
            self.ax.text(
                0.99, 0.01,
                f'{hidden:,} of {total:,} events '
                f'({100.0 * hidden / total:.1f}%) are non-positive and '
                'cannot be shown on a log axis',
                transform=self.ax.transAxes, ha='right', va='bottom',
                fontsize=7, color='#888')

        if len(series) > 1:
            self._apply_legend(fontsize=8)

    def _hist_series_counts(self, store, name, hs, arr, bin_edges, edges_key,
                            hist_scale):
        """``(counts, hidden)`` for one histogram series: its counts in
        ``bin_edges`` and how many of its events ``hist_scale`` cannot place,
        each from the plot cache when there, else worked out (fetching the
        series' values only then, when ``arr`` is None) and cached."""
        ckey = self._plotcache_hist_key(name, hs, 'hcnt', edges_key)
        hkey = self._plotcache_hist_key(name, hs, 'hhid', hist_scale)
        counts = store.get(ckey)
        hid = store.get(hkey)
        if counts is None or hid is None:
            if arr is None:
                arr = self._plotcache_hist_values(name, hs)
            if counts is None:
                counts = np.histogram(arr, bins=bin_edges)[0]
                store.put(ckey, counts)
            if hid is None:
                hid = int(_pm.unplottable_count(arr, hist_scale))
                store.put(hkey, hid, 64)
        return counts, hid

    def _hist_y_mode(self):
        """The histogram Y axis chosen: Fraction, Count or % of Max."""
        var = getattr(self, 'hist_y_mode', None)
        return var.get() if var is not None else 'Fraction'

    @staticmethod
    def _hist_curve(counts, size, nbins, ymode, smooth, kernel_size=None):
        """One series' curve: its bin counts smoothed (a wider kernel for a
        sparse series: ``kernel_size`` events, default ``size``) and put on
        the y mode's scale (Count, % of Max, or else Fraction of the
        series' ``size`` events)."""
        counts = np.asarray(counts).astype(float)
        per_bin = (size if kernel_size is None else kernel_size) / float(nbins)
        sigma = float(np.clip(np.sqrt(1.0 / max(per_bin, 1e-6)) * 1.5,
                              1.0, 4.0))
        sm = smooth(counts, sigma=sigma, mode='constant')
        if ymode == 'Count':
            y = sm
        elif ymode == '% of Max':
            peak = float(sm.max()) if sm.size else 0.0
            y = sm * (100.0 / peak) if peak > 0 else sm
        else:   # Fraction
            y = sm / size if size else sm
        return y

    def _hist_fmo(self, samples, x):
        """The FMO control to draw behind a histogram of ``x``: the one FMO
        gating recorded for it, when it is loaded, not already plotted and
        View → FMO on histograms is on; else None."""
        var = self._fmo_hist_var
        if var is None or not var.get() or not x:
            return None
        finder = getattr(self, '_fmo_for_channel', None)
        fmo = finder(x) if finder is not None else None
        return fmo if fmo and fmo not in samples else None

    def _hist_thresholds(self, x):
        """``[(label, value)]`` of the enabled threshold gates on ``x`` among
        the gates drawn, in their sample's coordinates."""
        out = []
        for gid, g in (self._gates or {}).items():
            if (g.get('kind') == 'threshold' and g.get('channel') == x
                    and g.get('enabled', True) and g.get('value') is not None):
                out.append((str(g.get('name') or f'{x}+ ({gid})'),
                            float(g['value'])))
        return out

    def _hist_cut_for(self, name, x, value):
        """Threshold ``value`` (in the gates' sample's coordinates) in sample
        ``name``'s coordinates for ``x``; None when a scale is unknown."""
        from .channel_transforms import (
            is_unknown_spec,
            to_linear,
            transform_params,
            transform_values,
        )
        src = self._samples.get(self._gates_sample() or '')
        dst = self._samples.get(name)
        a = (getattr(src, 'data_transforms', None) or {}).get(x) if src else None
        b = (getattr(dst, 'data_transforms', None) or {}).get(x) if dst else None
        if src is None or a == b:
            return value
        if is_unknown_spec(a) or is_unknown_spec(b):
            return None
        lin = to_linear(np.array([value], dtype=float), a)
        return float(transform_values(lin, **transform_params(b))[0]
                     if b else lin[0])

    def _hist_above_text(self, name, x, arr, cuts):
        """``'; ≥ CD3+: 12.3%'`` for each threshold, on the events drawn."""
        parts = []
        for label, value in cuts:
            cut = self._hist_cut_for(name, x, value)
            if cut is None or arr is None or not arr.size:
                parts.append(f'≥ {label}: NA')
                continue
            parts.append(f'≥ {label}: '
                         f'{100.0 * np.count_nonzero(arr >= cut) / arr.size:.1f}%')
        return ('; ' + '; '.join(parts)) if parts else ''

    def _render_into(self, ax, samples, x, y, mode, color,
                     draw_gates=True, draw_overlays=True,
                     population='auto', gates=None, painter=None):
        """Render one plot panel into an arbitrary matplotlib ``Axes``,
        reusing the live plotting pipeline.

        The ``_plot_*`` / ``_overlay_*`` / ``_draw_gates`` / ``_apply_axis``
        helpers all draw into ``self.ax`` on ``self.fig``. Rather than
        duplicate their logic, this temporarily points those attributes
        (plus the gate-artist registries and the colorbar handle) at the
        supplied ``ax`` and its parent figure, renders, then restores live
        state in a ``finally`` so the on-screen plot is never disturbed.
        Colorbars are suppressed in panels (see ``_suppress_panel_cbar``).

        ``population`` picks the events drawn, as ``_get_df``'s
        ``gate_parent`` does ('auto' = what the live plot shows, None = the
        whole sample, a gate id = that gate's population). ``gates`` (a gate
        dict) replaces the active sample's gates as the outlines drawn.
        ``painter`` (a callable) draws the data into ``self.ax`` instead of
        the plot mode; the axes, scales and gates are applied as above.
        """
        state = _enter_panel(self, ax, population, gates)
        try:
            if not samples or not x:
                ax.text(0.5, 0.5, '(nothing to plot)', ha='center',
                        va='center', transform=ax.transAxes,
                        fontsize=9, color='grey')
                return
            _paint_panel(self, ax, samples, x, y, mode, color, painter)
            if draw_overlays:
                _panel_data_overlays(self, samples, x, y, mode)
            _panel_axes(self, ax, samples, x, y, mode)
            y2 = y if mode != 'histogram' else None
            if draw_overlays:
                _panel_highlights(self, samples, x, y2)
            if draw_gates:
                _panel_gates(self, x, y2)
            ax.tick_params(labelsize=7)
        finally:
            _leave_panel(self, state)

    def _plot_dot(self, samples, x, y, color):
        if not y:
            return
        if color == 'By sample':
            for name in samples:
                df = self._get_df(name, x, y)
                if df.empty or x not in df.columns or y not in df.columns:
                    continue
                self.ax.scatter(df[x].values, df[y].values,
                                c=self._color_for(name),
                                s=2, alpha=0.35, linewidths=0,
                                rasterized=True, label=name)
            if len(samples) > 1:
                self._apply_legend(fontsize=8, markerscale=4,
                                   framealpha=0.85)
        elif color == 'By density':
            xs, ys = [], []
            for name in samples:
                df = self._get_df(name, x, y)
                if x not in df.columns or y not in df.columns:
                    continue
                xs.append(df[x].values); ys.append(df[y].values)
            if not xs:
                return
            xs = np.concatenate(xs); ys = np.concatenate(ys)
            self._density_scatter(xs, ys, x, y)
        else:
            cch = resolve_channel(color)
            xs, ys, cs = [], [], []
            for name in samples:
                df = self._get_df(name, x, y)
                if (cch not in df.columns or x not in df.columns
                        or y not in df.columns):
                    continue
                xs.append(df[x].values); ys.append(df[y].values)
                cs.append(df[cch].values)
            if xs:
                xs = np.concatenate(xs); ys = np.concatenate(ys)
                cs = np.concatenate(cs)
                if self._is_label_column(cch, cs):
                    # Not one continuous scale: neighbouring cluster ids
                    # would get neighbouring shades and look alike.
                    self._plot_label_scatter(xs, ys, cs, cch, samples)
                    return
                finite = cs[np.isfinite(cs)]
                clim = {}
                if finite.size >= 2:
                    lo, hi = np.percentile(finite, [0.5, 99.5])
                    if hi > lo:
                        clim = {'vmin': float(lo), 'vmax': float(hi)}
                sc = self.ax.scatter(xs, ys, c=cs, cmap='viridis',
                                     s=2, alpha=0.55, linewidths=0,
                                     rasterized=True, **clim)
                # Suppress the colorbar when rendering small-multiple panels
                # for the figure exporter — it steals axes space and clutters
                # a grid. The live plot (flag unset) keeps it.
                if not getattr(self, '_suppress_panel_cbar', False):
                    self._cbar = self.fig.colorbar(
                        sc, ax=self.ax, label=self._fmt_channel(cch))
                    # The bar is in the colour channel's STORED units: a
                    # logicle channel read 0.2 .. 1.0 where the axes say
                    # 100 .. 10^5. Tick it at round intensities, as the axes.
                    from .scales import intensity_ticker
                    ticker = intensity_ticker(
                        self._channel_transform.get(cch, 'linear'), 'stored')
                    if ticker is not None:
                        self._cbar.locator, self._cbar.formatter = ticker

    # Label columns: a colour per population, never a continuous scale.
    _LABEL_COLOUR_COLUMNS = ('cluster', 'leiden', 'flowsom', 'flowsom_meta',
                             'cell_cycle')

    @classmethod
    def _is_label_column(cls, col, values) -> bool:
        """True when colouring by `col` means one colour per population: a
        clustering / phase label column, or any non-numeric one."""
        if col in cls._LABEL_COLOUR_COLUMNS:
            return True
        kind = np.asarray(values).dtype.kind
        return kind not in 'fiuc'

    @staticmethod
    def _resolve_label_color(col, v, idx, g, sentinel, phases, safe):
        """Return display color for one distinct value of a label column."""
        from .cluster_labels import GATE_PALETTE, NOISE_CLUSTER_COLOR
        from .group_palettes import safe_gate_color
        if v == sentinel:
            return NOISE_CLUSTER_COLOR
        is_phase = (col == 'cell_cycle' and v in phases)
        if is_phase:
            colour = phases[v]
        elif isinstance(v, (int, float)) and float(v).is_integer():
            # By id, as the importer colours a cluster population (a
            # cluster column read back from a CSV may be float).
            colour = GATE_PALETTE[int(v) % len(GATE_PALETTE)]
        else:
            colour = GATE_PALETTE[idx % len(GATE_PALETTE)]
        if g is not None and g.get('color'):
            colour = g['color']
        if safe and not is_phase:
            colour = safe_gate_color(colour) or colour
        return colour

    def _label_colours(self, col, values, samples):
        """``[(value, colour, name)]`` for the distinct `values` of label
        column `col`, the unassigned sentinel last. Each value takes the
        colour and name of its population in the tree when one exists (the
        first of `samples` that has it), so a cluster's dots match its row;
        otherwise the same colour the importer would give it (GATE_PALETTE by
        cluster id, the phase colours for a cell-cycle phase), and the
        noise / unclassified bucket is grey."""
        from .theme import gate_look
        safe = (gate_look()[0]
                and not getattr(self, '_panel_keep_gate_look', False))
        sentinel = getattr(self, 'LABEL_COLUMNS', {}).get(col, (col, -1))[1]
        try:
            uniq = sorted(set(np.asarray(values).tolist()))
        except TypeError:
            uniq = sorted(set(np.asarray(values).tolist()), key=str)
        uniq = [v for v in uniq if v == v]               # no NaN bucket
        uniq = [v for v in uniq if v != sentinel] + (
            [sentinel] if sentinel in uniq else [])
        pops = {}
        for name in samples:
            for g in (self._sample_gates.get(name, {}) or {}).values():
                if g.get('kind') == 'cluster' and col == g.get(
                        'channel', 'cluster'):
                    pops.setdefault(g.get('cluster_id'), g)
                elif g.get('kind') == 'category' and g.get('channel') == col:
                    pops.setdefault(g.get('value'), g)
        phases = getattr(self, 'PHASE_COLORS', {}) or {}
        out = []
        for i, v in enumerate(uniq):
            g = pops.get(v)
            colour = self._resolve_label_color(
                col, v, i, g, sentinel, phases, safe)
            if g is not None and g.get('name'):
                label = str(g['name'])
            elif col == 'cluster' and samples:
                label = self._cluster_display_name(samples[0], v)
            else:
                label = self._population_label(col, v)
            out.append((v, colour, label))
        return out

    def _plot_label_scatter(self, xs, ys, cs, col, samples):
        """Dots coloured by population for label column `col`, with a legend
        naming them (up to 20; past that the colours repeat anyway)."""
        cats = self._label_colours(col, cs, samples)
        if not cats:
            return
        for v, colour, label in cats:
            sel = np.asarray(cs == v, dtype=bool)
            if not sel.any():
                continue
            self.ax.scatter(xs[sel], ys[sel], c=colour, s=2, alpha=0.55,
                            linewidths=0, rasterized=True, label=label)
        if len(cats) <= 20:
            self._apply_legend(fontsize=7, markerscale=4, framealpha=0.85)

    def _plot_pseudocolor(self, samples, x, y):
        if not y:
            return
        xs, ys = [], []
        for name in samples:
            df = self._get_df(name, x, y)
            if x not in df.columns or y not in df.columns:
                continue
            xs.append(df[x].values); ys.append(df[y].values)
        if not xs:
            return
        xs = np.concatenate(xs); ys = np.concatenate(ys)
        self._density_scatter(xs, ys, x, y)

    def _default_scale_for(self, channel):
        """Default display scale for a channel with no explicit choice, as
        flow papers draw them: the fluorescence default (logicle) for a
        fluorescence channel -- one stored transformed, or one a loaded
        sample lists as fluorescence -- and linear for everything else:
        scatter (FSC/SSC), Time, embedding axes (UMAP1/2/3, TSNE1/2, ...) and
        other derived columns."""
        if not channel:
            return 'linear'
        cu = str(channel).upper()
        from .channel_roles import embedding_prefix
        if embedding_prefix(cu) is not None:
            return 'linear'
        if cu.startswith(('FSC', 'SSC')) or cu == 'TIME':
            return 'linear'
        tm = self._channel_transform.get(channel, 'linear')
        if tm not in ('linear', 'unknown'):
            return self._default_channel_scale
        for s in (self._samples or {}).values():
            if channel in (getattr(s, 'fluor_channels', None) or ()):
                return self._default_channel_scale
        return 'linear'

    def _scale_of(self, channel):
        """The display scale `channel` is drawn with: the user's choice, else
        the default for its kind (``_default_scale_for``)."""
        return self._channel_scale.get(channel) or self._default_scale_for(
            channel)

    def _removed_events(self, name, x, y):
        """The events the auto-clean recipe REMOVES for ``name``, as a
        DataFrame carrying the (aliased) plot columns. Computed on the FULL
        sample — uncapped and ungated — so a small error rate isn't
        subsampled away before it can be shown. ``None`` when the sample has
        no auto-clean gate or nothing is removed."""
        s = self._samples.get(name)
        if s is None:
            return None
        alias = self._axis_alias_for_sample(s, [x, y])
        cols = self._plotcache_cols(s, [x, y], alias)
        if not cols:
            return None
        overrides = self._plotcache_overrides(name)
        if not overrides:
            return None
        store = self._plotcache_store()
        ver = self._plotcache_version(name)
        from .autoclean import autoclean_methods_signature
        gates = self._sample_gates.get(name, {}) or {}
        key = (name, ver, 'removed', tuple(cols),
               tuple(sorted((g, autoclean_methods_signature(gates[g]))
                            for g in overrides)))
        rows = store.get(key)
        if rows is None:
            n = len(s.data)
            keep = np.ones(n, dtype=bool)
            for m in overrides.values():
                keep &= np.asarray(m, dtype=bool)
            valid = self._plotcache_valid(name, cols)
            removed = ~keep
            if valid[0] is not None:
                from .plotcache import unpack
                removed &= unpack(valid[0], n)
            rows = np.flatnonzero(removed)
            store.put(key, rows)
        if rows.size == 0:
            return None
        return self._plotcache_frame(s, rows, alias)

    def _backgate_selected(self):
        """Set the backgate targets from the selected gate row(s): their
        populations get projected onto the current plot. Multi-select adds
        several, each its own colour."""
        targets = []
        for iid in self.gate_tv.selection():
            p = self._parse_iid(iid)
            if p and p[0] == 'gate':
                targets.append((p[1], p[2]))
        if not targets:
            self.status_var.set("Select a gate/population to backgate.")
            return
        self._backgate = targets
        self.status_var.set(
            f"Backgating {len(targets)} population(s) — shown in color on the "
            f"plot. Right-click → Clear backgating to remove.")
        self._schedule_replot(0)

    def _clear_backgate(self):
        # Density preferences are a per-population property, not backgate state,
        # so they persist across clearing the backgate overlay.
        self._backgate = []
        self._backgate_hidden.clear()
        self._backgate_legend_pick = {}
        self.status_var.set("Backgating cleared.")
        self._schedule_replot(0)

    def _reposition_backgate_legend(self):
        """Cheap legend-only redraw (no full replot): remove the current
        legend artists and re-draw at the current anchor / collapsed state.
        Used for dragging and collapse so big scatters aren't re-rendered."""
        for a in list(self._backgate_legend_artists):
            try:
                a.remove()
            except Exception:  # noqa: BLE001 - legend artist may already be removed
                pass
        self._draw_backgate_legend(self._backgate_legend_rows)
        try:
            self.canvas.draw_idle()
        except Exception:  # noqa: BLE001 - canvas may already be gone
            pass

    def _event_axes_frac(self, event):
        """Pixel event → (fx, fy) in axes-fraction coords, or None."""
        if getattr(event, 'x', None) is None or event.y is None:
            return None
        try:
            fx, fy = self.ax.transAxes.inverted().transform((event.x, event.y))
            return (float(fx), float(fy))
        except Exception:  # noqa: BLE001 - pointer position is optional
            return None
