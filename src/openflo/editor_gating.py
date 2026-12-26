"""Gate drawing, mouse interaction (create / edit / pan / zoom-rect / legend),
hit-testing, and gate-model CRUD — editor mixin.

The interactive-gating half of ViewGateEditorWindow. Methods call plot/model
helpers on ``self``; see editor_base.EditorMixin.
"""
from __future__ import annotations

import functools
from tkinter import TclError
from types import SimpleNamespace
from typing import Any

import numpy as np

from .editor_base import EditorMixin
from .errors import note as note_handled
from .gate_move import axis_move_fns, display_delta, move_gate
from .gate_record import gate_record_problem
from .gate_store import (
    add_gate,
    clear_gates,
    highest_quad_set_number,
    quad_set_ids,
    quad_set_key,
    remove_gate,
    separate_quad_sets,
)
from .group_palettes import safe_gate_color
from .scales import OPEN
from .theme import gate_look, gate_style
from .ui_logic import resolve_channel


@functools.lru_cache(maxsize=1)
def _ellipse_outline_patch():
    """A Patch drawing an ellipsoid gate's boundary as its true image on the
    axes' scale (plotmath.ellipse_outline). The outline is traced when the
    patch is DRAWN: _draw_gates runs while a symlog or logicle-view axis still
    has its autoscale pending, so the view, and with it the pixel tolerance,
    is only final then. Settling it early instead would change which
    gates the autoscale takes in."""
    import matplotlib.patches as mpatches
    from matplotlib.path import Path

    from .plotmath import ellipse_outline

    class _EllipseOutline(mpatches.Patch):
        def __init__(self, params, **kwargs):
            super().__init__(**kwargs)
            self._params = params

        def get_path(self):
            ax = self.axes
            if ax is None:                     # not on an axes: no screen yet
                verts = ellipse_outline(self._params, np.asarray,
                                        max_rounds=0)
            else:
                bb = ax.bbox
                verts = ellipse_outline(
                    self._params, ax.transData.transform,
                    window=(bb.x0 - bb.width, bb.x1 + bb.width,
                            bb.y0 - bb.height, bb.y1 + bb.height))
            return Path(np.vstack([verts, verts[:1]]), closed=True)

    return _EllipseOutline


# A coordinate at or beyond OPEN is an open side, not a place: the sentinel
# the quadrant tool, an imported max-only range and an imported open-sided
# rectangle (parse_quadrant) or a FlowJo ellipse cut at a biex axis end use.
def _is_open(*values):
    return any(abs(float(v)) >= OPEN for v in values)


@functools.lru_cache(maxsize=1)
def _open_sided_patch():
    """A Patch for a rect or polygon gate with an open side (a ±1e12
    coordinate). Through transData that sentinel has no usable screen
    position on a logicle channel's views, where the axis is a FuncScale
    (scales.view_funcs): +inf on the log view, ±inf on symlog, ~1e304 px on
    the linear-intensity one. Agg drops those segments: on the default
    view a quadrant would draw only the part below and left of its origin,
    and on symlog nothing. When the patch is DRAWN, each open coordinate is moved to
    the data value an axes-width beyond the view on its axis, so the open
    sides run off the axes and the finite ones show in full. The gate keeps
    its sentinels."""
    import matplotlib.patches as mpatches
    from matplotlib.path import Path

    class _OpenSided(mpatches.Patch):
        def __init__(self, verts, **kwargs):
            super().__init__(**kwargs)
            self._verts = np.asarray(verts, dtype=float)

        def get_path(self):
            v = self._verts.copy()
            ax = self.axes
            if ax is not None:
                bb = ax.bbox
                with np.errstate(invalid='ignore', over='ignore'):
                    far = ax.transData.inverted().transform(
                        [[bb.x0 - bb.width, bb.y0 - bb.height],
                         [bb.x1 + bb.width, bb.y1 + bb.height]])
                for k, view in ((0, ax.get_xlim()), (1, ax.get_ylim())):
                    ends = far[:, k] if np.isfinite(far[:, k]).all() else view
                    lo, hi = sorted(float(e) for e in ends)
                    col = v[:, k]
                    col[col <= -OPEN] = lo
                    col[col >= OPEN] = hi
            return Path(np.vstack([v, v[:1]]), closed=True)

    return _OpenSided


class GatingMixin(EditorMixin):
    """Gate overlays, canvas mouse handlers (gating + pan + zoom-rectangle +
    backgate-legend), hit-testing, vertex editing, and gate add/clear/purge."""

    def _add_gate(self, gate, parent_id=None, audit=True, replace_1d=True,
                  checkpoint=True):
        """Register `gate` and return its id.

        Fills in defaults for `parent_id` (the currently-selected gate, or
        None for a root) and `color` (next palette entry) if the caller
        didn't supply them.

        Threshold/interval gates are *unique per (channel, parent)*: if a
        matching one already exists, this call replaces it in place — that's
        how a histogram slider live-updates a single gate, and how repeated
        double-clicks on the plot move the same threshold instead of
        stacking new ones (gate_store.add_gate keeps that rule).

        ``audit`` records a ``gate.add`` provenance entry for genuinely-new
        gates (suppressed during bulk import / session restore via
        ``_suspend_undo``, and by callers that log their own summary — e.g.
        auto-gate). Threshold/interval *replacements* are never logged (they'd
        flood from slider drags).

        ``replace_1d`` limits that replacement for bulk installs (.wsp import,
        template, session restore), whose sibling 1-D gates on one channel are
        distinct populations: False never replaces, and a set of gate ids
        replaces only those (the gates that existed before the install), each
        at most once -- a replaced id is removed from the set.
        Replacing within an import would keep 3 of a workspace's 5 gates --
        "FL1 neg" and "FL1 dim" overwritten by "FL1 bright" and a child
        re-parented under it.
        """
        if checkpoint:
            self._checkpoint()
        self._fill_new_gate(gate, parent_id)
        gid, replaced = add_gate(self._gates, self._gate_id_order, gate,
                                 self._next_gate_id, replace_1d=replace_1d)
        if audit and not replaced and not self._suspend_undo:
            from .gate_text import describe_gate
            self._audit('gate.add', sample=self._active_sample, id=gid,
                        kind=gate.get('kind'),
                        gate=describe_gate(gate))
        return gid

    def _fill_new_gate(self, gate, parent_id=None):
        """Give `gate` what a gate added here has when it names none: a
        parent (`parent_id`, else the selected gate of the active sample,
        else none) and the next palette colour."""
        if 'parent_id' not in gate:
            gate['parent_id'] = (parent_id
                                 if parent_id is not None
                                 else self._selected_gate_id())
        if 'color' not in gate:
            gate['color'] = self._next_color()

    def _gate_targets_for_new(self):
        """Samples a newly-created gate should land on: every displayed sample
        when the 'apply to all displayed' toggle is on; otherwise the tree
        multi-selection when more than one sample is selected; otherwise just
        the active sample. Active is always first."""
        if (getattr(self, '_gate_all_var', None) is not None
                and self._gate_all_var.get()):
            extra = self._target_samples('enabled')
        else:
            sel = self._target_samples('selected')
            extra = sel if len(sel) > 1 else []
        out = [n for n in extra if n in self._samples]
        active = self._active_sample
        if active in self._samples and active not in out:
            out.insert(0, active)
        return out

    def _add_gate_multi(self, gate, parent_id=None, audit=True):
        """Add ``gate`` to the active sample and — when 'apply to all displayed'
        is on or several samples are selected — replicate the SAME gate (fresh
        per-sample id, re-parented by population path) onto each other
        target. Used by the gate tools and auto-gate so a drawn/proposed gate
        lands on every chosen sample. A threshold or interval replaces each
        target's twin (same channel, same parent), as `_add_gate` does on the
        active sample, so re-placing one moves it everywhere instead of
        stacking. Returns the active sample's gid."""
        import copy as _copy
        gid = self._add_gate(gate, parent_id=parent_id, audit=audit)
        targets = [n for n in self._gate_targets_for_new()
                   if n != self._active_sample]
        if not targets:
            return gid
        template = self._gates.get(gid)
        if template is None:
            return gid
        # Where the original landed, as a population PATH. Gate ids are
        # per-sample, so the id itself is meaningless on a target — but the
        # path ("Cells/Singlets") usually is, because gate trees are built
        # from the same panel.
        from .gating import population_path
        parent_path = (population_path(self._gates, template['parent_id'])
                       if template.get('parent_id') else None)

        orphaned = []
        for name in targets:
            self._sample_gates.setdefault(name, {})
            self._sample_gate_order.setdefault(name, [])
            g = _copy.deepcopy(template)
            # Re-parent by PATH, not by id. Rooting unconditionally would mean
            # that with a parent selected the active sample gets the gate
            # nested while every other sample gets it at root — so one gate
            # name measures a DIFFERENT population per sample, silently
            # invalidating any cross-sample frequency comparison. Falling back
            # to root is correct when the target genuinely lacks that
            # population, and is reported rather than silent.
            tgt_gates = self._sample_gates[name]
            match = None
            if parent_path:
                for cand_id in tgt_gates:
                    if population_path(tgt_gates, cand_id) == parent_path:
                        match = cand_id
                        break
                if match is None:
                    orphaned.append(name)
            g['parent_id'] = match
            # The same rule as the active sample's own add: a threshold or
            # interval is one per (channel, parent), so re-placing it moves
            # the target's twin instead of stacking a new one beside it. A
            # replica rooted because its parent is missing here is not the
            # same population, so it never takes over a root gate of the
            # target's own.
            added = add_gate(tgt_gates, self._sample_gate_order[name], g,
                             functools.partial(self._next_gate_id_for, name),
                             replace_1d=match is not None or not parent_path)
            tgt_gates[added.id]['id'] = added.id
        # Show the replicated gates on the other samples in the tree.
        self._refresh_gate_list()
        msg = f"Gate applied to {len(targets) + 1} samples."
        if orphaned:
            # Matched above on the stored-coordinate path (identical
            # coordinates, identical text); said in intensity.
            shown = population_path(
                self._gates, template['parent_id'],
                transforms=self._display_transforms(self._active_sample))
            msg += (f"  ⚠ {len(orphaned)} lack '{shown}' — rooted there "
                    f"({', '.join(self._short_sample(n, 14) for n in orphaned[:3])}"
                    f"{'…' if len(orphaned) > 3 else ''}); they measure a "
                    "different population.")
        self.status_var.set(msg)
        return gid

    def _ordered_gate_ids(self):
        """All gate ids in insertion order, with any dangling ids
        (added via _add_gate's 1D replacement path) sorted at the end."""
        seen = set(self._gate_id_order)
        return list(self._gate_id_order) + [g for g in self._gates if g not in seen]

    def _legend_press(self, event):
        """If a press lands on the backgate legend, swallow it (return True so
        the plot doesn't create/select a gate underneath) and start a drag when
        it's on the header strip. Glyph clicks are handled separately by the
        pick event."""
        if not self._backgate_legend_bbox:
            return False
        fr = self._event_axes_frac(event)
        if not self._in_box(fr, self._backgate_legend_bbox):
            return False
        if getattr(event, 'button', 1) == 1 and self._in_box(
                fr, self._backgate_legend_header):
            self._legend_drag = {'sx': event.x, 'sy': event.y,
                                 'anchor': tuple(self._backgate_legend_anchor)}
        return True

    def _on_canvas_pick(self, event):
        """A clickable backgate legend glyph was clicked. Dispatch by action:
        'color' opens the colour chooser, 'toggle' shows/hides the backgate,
        'density' flips scaled↔full (and mirrors into the tree)."""
        entry = self._backgate_legend_pick.get(event.artist)
        if entry is None:
            return
        action, tgt = entry
        if action == 'collapse':
            self._backgate_legend_collapsed = not self._backgate_legend_collapsed
            self._reposition_backgate_legend()
            return
        if action == 'color':
            self._pick_gate_color(*tgt)          # updates colour + replots
            return
        if action == 'toggle':
            if tgt in self._backgate_hidden:
                self._backgate_hidden.discard(tgt)
            else:
                self._backgate_hidden.add(tgt)
            self._schedule_replot(0)
            return
        if action == 'density':
            tgt_full = self._gate_density_full
            if tgt in tgt_full:
                tgt_full.discard(tgt)
            else:
                tgt_full.add(tgt)
            self._schedule_replot(0)

    def _draw_gates(self, x, y):
        """Render every gate that intersects the current axes, in the gate's
        own colour. Lines for 1D gates (vertical when channel == x;
        horizontal when == y); a matplotlib Patch for rect/polygon. One
        ``_draw_<kind>_gate`` per kind draws it and fills the
        ``_vlines`` / ``_hlines`` / ``_shape_artists`` keys the drag code
        reads."""
        self._vlines, self._hlines, self._shape_artists = {}, {}, {}
        # Preferences > Appearance: safe colours swap a gate's automatic
        # colour for its Okabe-Ito one; high contrast thickens the lines.
        # Layout panels opt out so publication layouts keep each gate's own look.
        if getattr(self, '_panel_keep_gate_look', False):
            safe, self._gate_hc = False, False
        else:
            safe, self._gate_hc = gate_look()

        for gid, g in self._gates.items():
            color = g.get('color', 'red')
            if safe:
                color = safe_gate_color(color)
            k = g.get('kind')
            # A gate of a kind this version does not know, or missing a
            # field its kind needs, has no region to draw (its population
            # reads as unknown in Statistics).
            if gate_record_problem(g):
                continue
            if k == 'threshold' and _is_open(g['value']):
                continue
            if k == 'threshold':
                self._draw_threshold_gate(gid, g, color, x, y)
            elif k == 'interval':
                self._draw_interval_gate(gid, g, color, x, y)
            elif k == 'rect':
                self._draw_rect_gate(gid, g, color, x, y)
            elif k == 'polygon':
                self._draw_polygon_gate(gid, g, color, x, y)
            elif k == 'ellipsoid':
                self._draw_ellipsoid_gate(gid, g, color, x, y)

    def _gate_line(self, width, alpha):
        """``{'lw', 'alpha'}`` for a gate line normally ``width`` wide at
        ``alpha``, thicker and solid under high contrast (theme.gate_style)."""
        lw, a = gate_style(width, alpha, getattr(self, '_gate_hc', False))
        return {'lw': lw, 'alpha': a}

    def _gate_patch_style(self, width, alpha):
        """``{'linewidth', 'alpha'}`` for a gate outline patch, as
        ``_gate_line``."""
        lw, a = gate_style(width, alpha, getattr(self, '_gate_hc', False))
        return {'linewidth': lw, 'alpha': a}

    def _draw_threshold_gate(self, gid, g, color, x, y):
        """Draw a (closed) threshold gate `gid` as a dashed line: vertical,
        in ``_vlines[gid]``, when its channel is `x`; horizontal, in
        ``_hlines[gid]``, when it is `y`; nothing otherwise."""
        ch = g['channel']
        if ch == x:
            self._vlines[gid] = self.ax.axvline(
                float(g['value']), color=color, ls='--',
                **self._gate_line(1.3, 0.85))
        elif ch == y:
            self._hlines[gid] = self.ax.axhline(
                float(g['value']), color=color, ls='--',
                **self._gate_line(1.3, 0.85))

    def _draw_interval_gate(self, gid, g, color, x, y):
        """Draw an interval gate `gid` as a dashed line per closed bound,
        ``lo`` then ``hi``: vertical, in ``_vlines['<gid>:<side>']``, when
        its channel is `x`; horizontal, in ``_hlines``, when it is `y`."""
        ch = g['channel']
        lo, hi = float(g['lo']), float(g['hi'])
        # An open bound (an imported max-only range's -1e12) is no
        # line to draw or drag. Drawn, it put ±1e12 in the autoscale
        # (a linear view spanned -1.05e12..5e10) and a stray line at
        # the edge of a logicle channel's log view.
        ends = [(side, v) for side, v in (('lo', lo), ('hi', hi))
                if not _is_open(v)]
        if ch == x:
            for side, v in ends:
                self._vlines[f'{gid}:{side}'] = self.ax.axvline(
                    v, color=color, ls='--', **self._gate_line(1.2, 0.85))
        elif ch == y:
            for side, v in ends:
                self._hlines[f'{gid}:{side}'] = self.ax.axhline(
                    v, color=color, ls='--', **self._gate_line(1.2, 0.85))

    def _draw_rect_gate(self, gid, g, color, x, y):
        """Draw a rect gate `gid` on the `x` / `y` plot into
        ``_shape_artists[gid]``: a Rectangle patch (in the autoscale), or,
        with an open side, an open-sided patch kept out of ``dataLim``."""
        import matplotlib.patches as mpatches

        if g.get('x_channel') == x and g.get('y_channel') == y:
            x0, x1 = sorted([float(g['x0']), float(g['x1'])])
            y0, y1 = sorted([float(g['y0']), float(g['y1'])])
            style: dict[str, Any] = {
                'fill': False, 'edgecolor': color, 'linestyle': '-',
                **self._gate_patch_style(1.4, 0.95)}
            if _is_open(x0, x1, y0, y1):
                # An open side (a quadrant's) is drawn by
                # _open_sided_patch, and added with add_artist to stay
                # out of the autoscale: add_patch put ±1e12 in
                # dataLim, and a linear view then spanned ±1.1e12
                # (measured) with every event in one pixel.
                patch = _open_sided_patch()(
                    [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], **style)
                self.ax.add_artist(patch)
            else:
                patch = mpatches.Rectangle(
                    (x0, y0), x1 - x0, y1 - y0, **style)
                self.ax.add_patch(patch)
            self._shape_artists[gid] = patch

    def _draw_polygon_gate(self, gid, g, color, x, y):
        """Draw a polygon gate `gid` of at least three 2-D vertices on the
        `x` / `y` plot into ``_shape_artists[gid]``: a closed Polygon patch,
        or, opened at an axis end, an open-sided patch kept out of
        ``dataLim``."""
        import matplotlib.patches as mpatches

        if g.get('x_channel') == x and g.get('y_channel') == y:
            verts = np.asarray(g['vertices'], dtype=float)
            if verts.ndim == 2 and verts.shape[1] == 2 and len(verts) >= 3:
                style: dict[str, Any] = {
                    'fill': False, 'edgecolor': color, 'linestyle': '-',
                    **self._gate_patch_style(1.4, 0.95)}
                if _is_open(*verts.ravel()):
                    # Opened at an axis end (a drawn polygon, or a
                    # FlowJo ellipse cut at its axis) runs out to
                    # ±1e12: drawn as an open-sided rect is, and kept
                    # out of the autoscale.
                    patch = _open_sided_patch()(verts, **style)
                    self.ax.add_artist(patch)
                else:
                    patch = mpatches.Polygon(verts, closed=True,
                                             **style)
                    self.ax.add_patch(patch)
                self._shape_artists[gid] = patch

    def _draw_ellipsoid_gate(self, gid, g, color, x, y):
        """Draw an ellipsoid gate `gid` on the `x` / `y` plot: its outline
        patch (``_ellipse_patch``; none when degenerate) in
        ``_shape_artists[gid]`` and its rotation-grip marker in
        ``_shape_artists['<gid>:rot']``."""
        if g.get('x_channel') == x and g.get('y_channel') == y:
            patch = self._ellipse_patch(g, color)
            if patch is not None:
                self.ax.add_patch(patch)
                self._shape_artists[gid] = patch
                # Rotation-grip marker just beyond the rim, so the
                # Edit tool's rotate handle is discoverable.
                geom = self._ellipse_geom(g)
                if geom is not None:
                    _c, _inv, _r0, (hx, hy) = geom
                    (handle,) = self.ax.plot(
                        [hx], [hy], marker='o', markersize=5,
                        markerfacecolor=color, markeredgecolor='white',
                        markeredgewidth=0.6, linestyle='None',
                        alpha=0.9, zorder=6)
                    self._shape_artists[f'{gid}:rot'] = handle

    def _set_density_cmap(self):
        """View → Density colors: remember the map and redraw."""
        from .prefs import write_pref
        write_pref('density_cmap', str(self._density_cmap_var.get()))
        if gate_look()[0]:
            self.status_var.set(
                "Saved. Density stays Viridis while Preferences > "
                "Color-blind safe colors is on.")
        self._schedule_replot(0)

    def _toggle_gate_labels(self):
        """View → Gate labels on plots: remember the choice and redraw."""
        from .prefs import write_pref
        write_pref('gate_labels', bool(self._gate_labels_var.get()))
        self._schedule_replot(0)

    def _toggle_fmo_histograms(self):
        """View → FMO on histograms: remember the choice and redraw."""
        from .prefs import write_pref
        write_pref('fmo_on_histograms', bool(self._fmo_hist_var.get()))
        self._schedule_replot(0)

    def _gates_sample(self):
        """The sample whose gates ``_gates`` holds (the active one, or the
        panel being rendered), or None when it belongs to none."""
        for name, gates in (self._sample_gates or {}).items():
            if gates is self._gates:
                return name
        return None

    def _draw_gate_labels(self, x, y):
        """Print each drawn gate's name and frequency on the plot, as flow
        figures label gates: inside the top-left of a rectangle, the top of
        a polygon or ellipse, the outer corner of a quadrant, the top of a
        1-D gate's line. The frequency is of the parent (of all events for a
        top-level gate), on all of the sample's events, one decimal; 'NA'
        when the population cannot be computed. Display only, and never
        allowed to break the plot.

        Called after the axes have their final layout and zoom (a label is
        placed inside the gate's visible part), so not from _draw_gates.
        Returns the text artists drawn."""
        drawn: list = []
        var = self._gate_labels_var
        if var is None or not var.get() or not x:
            return drawn
        try:
            self._draw_gate_labels_unsafe(x, y, drawn)
        except Exception as exc:                       # noqa: BLE001 - display only: noted, and the plot is drawn without labels
            note_handled("gate labels not drawn", exc)
        return drawn

    def _clear_gate_labels(self):
        """Remove the labels the main plot carries (a gate drag redraws the
        outlines alone; the labels come back with the next full replot)."""
        for art in getattr(self, '_gate_label_artists', None) or []:
            try:
                art.remove()
            except Exception:  # noqa: BLE001 - label artist may already be removed
                pass
        self._gate_label_artists = []

    def _gate_label_counts(self, name, gids):
        """``{gid: (n_gate, n_parent, why)}`` for `gids` of sample `name`."""
        from .gate_eval import unknown_population_reason
        s = self._samples.get(name)
        gates = self._sample_gates.get(name, {})
        if s is None:
            return {}
        out, need = {}, set()
        for gid in gids:
            why = unknown_population_reason(gates, gid,
                                            columns=s.data.columns)
            if why:
                out[gid] = (0, 0, why)
                continue
            need.add(gid)
            pid = gates[gid].get('parent_id')
            if pid and pid in gates:
                need.add(pid)
        counts = self._plotcache_counts(name, sorted(need)) if need else {}
        for gid in need & set(gids):
            if gid in out:
                continue
            pid = gates[gid].get('parent_id')
            n_parent = (counts.get(pid, 0) if pid and pid in gates
                        else len(s.data))
            out[gid] = (counts.get(gid, 0), n_parent, None)
        return out

    def _draw_gate_labels_unsafe(self, x, y, drawn):
        from matplotlib.transforms import blended_transform_factory

        from .gating import gate_label_text
        name = self._gates_sample()
        if name is None or name not in self._samples:
            return
        ax = self.ax
        shapes = self._shape_artists or {}
        lines = {}
        for key, art in list(self._vlines.items()) + list(
                self._hlines.items()):
            gid = str(key).split(':')[0]
            lines.setdefault(gid, []).append(art)
        gids = [g for g in self._gates
                if g in shapes or g in lines]
        if not gids:
            return
        stats = self._gate_label_counts(name, gids)
        bg = ax.get_facecolor()
        ax_box = ax.get_window_extent()
        to_data = ax.transData.inverted()

        from matplotlib.colors import to_rgb

        def lum(c):
            r, gg, b = to_rgb(c)
            return 0.2126 * r + 0.7152 * gg + 0.0722 * b

        dark_bg = lum(bg) < 0.5

        def readable(c):
            # A light gate colour (yellow) on a white plot, or a dark one on
            # a dark plot, is mixed toward black / white until it reads.
            try:
                rgb = np.asarray(to_rgb(c), dtype=float)
            except ValueError:
                return c
            target = np.ones(3) if dark_bg else np.zeros(3)
            for _ in range(6):
                if abs(lum(tuple(rgb)) - lum(bg)) >= 0.45:
                    break
                rgb = 0.7 * rgb + 0.3 * target
            return tuple(float(v) for v in rgb)

        def put(text, xy, ha, va, color, transform=None):
            color = readable(color)
            art = ax.text(
                xy[0], xy[1], text, ha=ha, va=va, fontsize=8.5,
                color=color, fontweight='bold', zorder=7, clip_on=True,
                transform=transform if transform is not None else ax.transData,
                bbox={'boxstyle': 'round,pad=0.18', 'fc': bg, 'ec': 'none',
                      'alpha': 0.75})
            drawn.append(art)

        pad = 4.0                                       # px inside the shape
        safe = gate_look()[0]        # labels in the colour the gate is drawn
        for gid in gids:
            g = self._gates[gid]
            if gid not in stats:
                continue
            n_gate, n_parent, why = stats[gid]
            # A quadrant names itself by position; the label is its share.
            label_name = g.get('name') if not g.get('quad_set') else None
            text = gate_label_text(label_name, n_gate, n_parent, why)
            color = g.get('color', 'red')
            if safe:
                color = safe_gate_color(color)
            art = shapes.get(gid)
            if art is not None:
                bb = art.get_window_extent()
                x0, x1 = max(bb.x0, ax_box.x0), min(bb.x1, ax_box.x1)
                y0, y1 = max(bb.y0, ax_box.y0), min(bb.y1, ax_box.y1)
                if x1 <= x0 or y1 <= y0:
                    continue                            # off screen
                if g.get('quad_set'):
                    # The corner away from the quadrant's origin.
                    ox, oy = ax.transData.transform(
                        (float(g.get('quad_origin_x', 0.0)),
                         float(g.get('quad_origin_y', 0.0))))
                    right = abs(x1 - ox) > abs(x0 - ox)
                    top = abs(y1 - oy) > abs(y0 - oy)
                    px = x1 - pad if right else x0 + pad
                    py = y1 - pad if top else y0 + pad
                    ha = 'right' if right else 'left'
                    va = 'top' if top else 'bottom'
                elif g.get('kind') == 'rect':
                    px, py, ha, va = x0 + pad, y1 - pad, 'left', 'top'
                else:
                    px, py, ha, va = (x0 + x1) / 2, y1 - pad, 'center', 'top'
                put(text, to_data.transform((px, py)), ha, va, color)
                continue
            # A 1-D gate: at the top of its (first) line, in axes height.
            line = lines[gid][0]
            xs = line.get_xdata()
            if line in self._vlines.values() and len(xs):
                xv = float(np.mean([float(ln.get_xdata()[0])
                                    for ln in lines[gid]]))
                put(text, (xv, 0.98), 'center', 'top', color,
                    transform=blended_transform_factory(ax.transData,
                                                        ax.transAxes))
            else:
                yv = float(line.get_ydata()[0])
                put(text, (0.98, yv), 'right', 'bottom', color,
                    transform=blended_transform_factory(ax.transAxes,
                                                        ax.transData))

    def _ellipse_patch(self, gate, color):
        """Build a matplotlib Ellipse patch for an ellipsoid gate,
        or None if the geometry is degenerate."""
        import matplotlib.patches as mpatches
        params = self._ellipse_params(gate)
        if params is None:
            return None
        style = {'fill': False, 'edgecolor': color, 'linestyle': '-',
                 **self._gate_patch_style(1.4, 0.95)}
        if not self.ax.transData.is_affine:
            # An Ellipse patch is a bezier whose control points alone are
            # transformed, so on a log axis it drew a shape that disagreed
            # with the gate's own region on 16.7% of the selected screen area
            # (a 2-decade ellipse; GMM auto-gates are drawn here too). Trace
            # the level set itself instead. Display only: the gate is
            # untouched.
            return _ellipse_outline_patch()(params, **style)
        cx, cy, width, height, angle = params
        return mpatches.Ellipse((cx, cy), width, height, angle=angle, **style)

    def _hit_test(self, event):
        """Find a draggable handle near the cursor. Priority order:
          1. 1D axis lines (threshold / interval)
          2. Quadrant origin / x-axis / y-axis (so the central cross of a
             4-rect quadrant set wins over each rect's individual corner)
          3. Rect corners, then edges (non-quadrant rects)
          4. Polygon vertices, then edges (edge hits will INSERT a new
             vertex at the click point in _on_press).
        Returns a drag-state tuple or None. Tolerance is axis-fraction
        (2.5% of the current view span on each axis)."""
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return None
        xl, xh = self.ax.get_xlim()
        yl, yh = self.ax.get_ylim()
        tol = 0.025
        span_x = max(xh - xl, 1e-9)
        span_y = max(yh - yl, 1e-9)
        tol_x = span_x * tol
        tol_y = span_y * tol
        cx, cy = float(event.xdata), float(event.ydata)

        # 1) 1D axis lines (existing behaviour)
        hit = self._hit_axis_lines(cx, cy, tol_x, tol_y)
        if hit is not None:
            return hit

        # Only 2-D shapes actually DRAWN are hit-testable — keyed by gid in
        # _shape_artists by _draw_gates. In histogram mode (or for a degenerate
        # <3-vertex polygon) nothing 2-D is drawn, so its invisible handles must
        # not be grabbable (else a drag silently corrupts the gate's bounds).
        h = SimpleNamespace(cx=cx, cy=cy, tol=tol, tol_x=tol_x, tol_y=tol_y,
                            x_ch=resolve_channel(self.x_combo.get()),
                            y_ch=resolve_channel(self.y_combo.get()),
                            drawn=self._shape_artists)
        # 2) .. 5): the stages in priority order; the first handle found wins.
        for stage in (self._hit_quadrants, self._hit_rect_handles,
                      self._hit_polygon_handles, self._hit_ellipse_handles,
                      self._hit_interior):
            hit = stage(h)
            if hit is not None:
                return hit
        return None

    def _hit_axis_lines(self, cx, cy, tol_x, tol_y):
        """_hit_test stage 1: a 1-D gate's threshold / interval line."""
        for key, line in self._vlines.items():
            val = line.get_xdata()[0]
            if abs(cx - val) < tol_x:
                return ('v', key)
        for key, line in self._hlines.items():
            val = line.get_ydata()[0]
            if abs(cy - val) < tol_y:
                return ('h', key)
        return None

    @staticmethod
    def _hit_on_view(gid, g, h):
        """Whether 2-D gate ``g`` is on the plotted channels and drawn
        (_hit_test's context ``h``)."""
        if g.get('x_channel') != h.x_ch or g.get('y_channel') != h.y_ch:
            return False
        return gid in h.drawn

    def _hit_quadrants(self, h):
        """_hit_test stage 2: quadrant-set handles. Drag the centre to move
        both axes; drag a divider line to move only that axis. The hit is
        ``(kind, quad_set, parent_id)``: with the plotted axes, the set's
        ``gate_store.quad_set_key``, so the drag moves that set only."""
        cx, cy, tol_x, tol_y = h.cx, h.cy, h.tol_x, h.tol_y
        seen = set()
        for g in self._gates.values():
            qs = g.get('quad_set')
            if not qs or quad_set_key(g) in seen:
                continue
            if g.get('x_channel') != h.x_ch or g.get('y_channel') != h.y_ch:
                continue
            seen.add(quad_set_key(g))
            parent = g.get('parent_id')
            x_o = g.get('quad_origin_x')
            y_o = g.get('quad_origin_y')
            if x_o is None or y_o is None:
                continue
            x_o, y_o = float(x_o), float(y_o)
            if abs(cx - x_o) < tol_x and abs(cy - y_o) < tol_y:
                return ('quad_origin', qs, parent)
            if abs(cx - x_o) < tol_x:
                return ('quad_x', qs, parent)
            if abs(cy - y_o) < tol_y:
                return ('quad_y', qs, parent)
        return None

    def _hit_rect_handles(self, h):
        """_hit_test stage 3: non-quadrant rect corners / edges."""
        for gid, g in self._gates.items():
            if g.get('kind') != 'rect' or g.get('quad_set'):
                continue
            if not self._hit_on_view(gid, g, h):
                continue
            hit = self._hit_rect_gate(gid, g, h)
            if hit is not None:
                return hit
        return None

    @staticmethod
    def _hit_rect_gate(gid, g, h):
        """A corner, then an edge, of rect gate ``g`` near the cursor."""
        cx, cy, tol_x, tol_y = h.cx, h.cy, h.tol_x, h.tol_y
        x0, x1 = sorted([float(g['x0']), float(g['x1'])])
        y0, y1 = sorted([float(g['y0']), float(g['y1'])])
        for cn, hx, hy in (('bl', x0, y0), ('br', x1, y0),
                            ('tl', x0, y1), ('tr', x1, y1)):
            if abs(cx - hx) < tol_x and abs(cy - hy) < tol_y:
                return ('rect_corner', gid, cn)
        if abs(cy - y0) < tol_y and x0 <= cx <= x1:
            return ('rect_edge', gid, 'bottom')
        if abs(cy - y1) < tol_y and x0 <= cx <= x1:
            return ('rect_edge', gid, 'top')
        if abs(cx - x0) < tol_x and y0 <= cy <= y1:
            return ('rect_edge', gid, 'left')
        if abs(cx - x1) < tol_x and y0 <= cy <= y1:
            return ('rect_edge', gid, 'right')
        return None

    def _hit_polygon_handles(self, h):
        """_hit_test stage 4: polygon vertices, then edges. Measured in axes
        fractions (on screen), and the NEAREST vertex wins. Measured in data
        units, the tolerance on a log axis spanned decades at the low end and
        the first vertex inside it won: a click exactly on a corner of a
        triangle drawn there (stored with points along its edges,
        _vertices_as_drawn) grabbed a point along the hypotenuse. On a
        linear axis the tolerance is what it was. Nearest of ALL the
        polygons, too: where they overlap, the first one drawn with any
        vertex in reach won, and a click exactly on another's corner
        grabbed its corner ~9 px away. An edge only when no polygon has
        a vertex in reach.

        Leaves the axes-fraction transform and the cursor in it on ``h``
        (``to_frac``, ``fx``, ``fy``) for the ellipsoid stage."""
        to_frac = self.ax.transData + self.ax.transAxes.inverted()
        fx, fy = (float(v) for v in to_frac.transform((h.cx, h.cy)))
        h.to_frac, h.fx, h.fy = to_frac, fx, fy
        vertex_hit, edge_hit = (np.inf, None), (np.inf, None)
        for gid, g in self._gates.items():
            if g.get('kind') != 'polygon':
                continue
            if not self._hit_on_view(gid, g, h):
                continue
            verts = g.get('vertices') or []
            if not verts:
                continue
            vertex_hit, edge_hit = self._nearest_polygon_handles(
                gid, verts, h, vertex_hit, edge_hit)
        if vertex_hit[1] is not None:
            return vertex_hit[1]
        if edge_hit[1] is not None:
            return edge_hit[1]
        return None

    def _nearest_polygon_handles(self, gid, verts, h, vertex_hit, edge_hit):
        """``(vertex_hit, edge_hit)``, each ``(distance, drag state)``, updated
        with polygon ``gid``'s vertices / edges where they are nearer."""
        to_frac, fx, fy, tol = h.to_frac, h.fx, h.fy, h.tol
        with np.errstate(invalid='ignore'):
            fv = to_frac.transform(np.asarray(verts, dtype=float))
            dx, dy = np.abs(fv[:, 0] - fx), np.abs(fv[:, 1] - fy)
            near = np.where((dx < tol) & (dy < tol), np.hypot(dx, dy),
                            np.inf)
        i = int(np.argmin(near))
        if near[i] < vertex_hit[0]:
            vertex_hit = (float(near[i]), ('poly_vertex', gid, i))
        n = len(fv)
        for i in range(n):
            ax, ay = float(fv[i][0]), float(fv[i][1])
            bx, by = float(fv[(i + 1) % n][0]), float(fv[(i + 1) % n][1])
            d = self._point_segment_dist(fx, fy, ax, ay, bx, by, 1.0, 1.0)
            if d < tol and d < edge_hit[0]:
                edge_hit = (d, ('poly_edge', gid, i))
        return vertex_hit, edge_hit

    def _hit_ellipse_handles(self, h):
        """_hit_test stage 4b: ellipsoid rotation handle, then rim (resize),
        then interior (translate, stage 5). Mahalanobis radius
        md = sqrt((p-µ)ᵀ Σ⁻¹ (p-µ)); the rim is md == sqrt(distance_sq). The
        handle is measured in axes fractions, as polygon vertices are. On a
        non-linear view the rim is too (_ellipse_rim_distance): the band
        0.6..1.5 r0 in data reaches decades past one side there (a click
        80 px off the outline would take the rim), and the handle, 18% of
        the height beyond the rim in data, can sit a few pixels from it (a
        click on the rim would take rotate), so the nearer of the two
        wins."""
        affine = self.ax.transData.is_affine
        for gid, g in self._gates.items():
            if g.get('kind') != 'ellipsoid':
                continue
            if not self._hit_on_view(gid, g, h):
                continue
            geom = self._ellipse_geom(g)
            if geom is None:
                continue
            hit = self._hit_ellipse_gate(gid, g, geom, affine, h)
            if hit is not None:
                return hit
        return None

    def _hit_ellipse_gate(self, gid, g, geom, affine, h):
        """The rotation handle or the rim of ellipsoid gate ``g`` (its
        _ellipse_geom ``geom``) near the cursor, or None."""
        cx, cy, tol, to_frac, fx, fy = h.cx, h.cy, h.tol, h.to_frac, h.fx, h.fy
        (mx, my), inv, r0, (hx, hy) = geom
        # Rotation handle (small marker offset beyond the rim).
        gx, gy = (float(v) for v in to_frac.transform((hx, hy)))
        on_grip = abs(gx - fx) < tol and abs(gy - fy) < tol
        if affine:
            if on_grip:
                return ('ellipse_rotate', gid)
            d = np.array([cx - mx, cy - my])
            md = float(np.sqrt(max(d @ inv @ d, 0.0)))
            if 0.6 * r0 <= md <= 1.5 * r0:
                return ('ellipse_rim', gid)
            return None
        rim = self._ellipse_rim_distance(g, to_frac, fx, fy)
        if on_grip and np.hypot(gx - fx, gy - fy) <= rim:
            return ('ellipse_rotate', gid)
        if rim < tol:
            return ('ellipse_rim', gid)
        if on_grip:
            return ('ellipse_rotate', gid)
        # interior handled in section 5
        return None

    def _hit_interior(self, h):
        """_hit_test stage 5: interior translate. Lowest priority so
        corners/edges/vertices above still win when the cursor is near a
        handle. Quadrant rects are excluded — the quad-origin / quad-x /
        quad-y handles already cover translation for those."""
        for gid, g in self._gates.items():
            if g.get('quad_set'):
                continue
            if not self._hit_on_view(gid, g, h):
                continue
            kind = g.get('kind')
            if kind == 'rect':
                hit = self._hit_rect_interior(gid, g, h)
            elif kind == 'polygon':
                hit = self._hit_polygon_interior(gid, g, h)
            elif kind == 'ellipsoid':
                hit = self._hit_ellipse_interior(gid, g, h)
            else:
                hit = None
            if hit is not None:
                return hit
        return None

    @staticmethod
    def _hit_rect_interior(gid, g, h):
        x0, x1 = sorted([float(g['x0']), float(g['x1'])])
        y0, y1 = sorted([float(g['y0']), float(g['y1'])])
        if x0 <= h.cx <= x1 and y0 <= h.cy <= y1:
            return ('rect_translate', gid)
        return None

    @staticmethod
    def _hit_polygon_interior(gid, g, h):
        verts = g.get('vertices') or []
        if len(verts) >= 3:
            try:
                from matplotlib.path import Path as _MplPath
                if _MplPath(np.asarray(verts, dtype=float)
                            ).contains_point((h.cx, h.cy)):
                    return ('poly_translate', gid)
            except Exception:  # noqa: BLE001 - degenerate polygon counts as no hit
                pass
        return None

    def _hit_ellipse_interior(self, gid, g, h):
        geom = self._ellipse_geom(g)
        if geom is not None:
            (mx, my), inv, r0, _h = geom
            d = np.array([h.cx - mx, h.cy - my])
            md = float(np.sqrt(max(d @ inv @ d, 0.0)))
            # Inside the rim band on a linear axis; anywhere inside
            # on a non-linear one, whose rim band is on screen (4b).
            if md < (0.6 * r0 if self.ax.transData.is_affine else r0):
                return ('ellipse_translate', gid)
        return None

    def _ellipse_rim_distance(self, gate, to_frac, fx, fy):
        """Axes-fraction distance from ``(fx, fy)`` to the ellipsoid gate's
        outline as drawn on this view (plotmath.ellipse_outline, traced as
        _ellipse_outline_patch traces it); inf if it cannot be traced."""
        from .plotmath import ellipse_outline
        params = self._ellipse_params(gate)
        if params is None:
            return np.inf
        bb = self.ax.bbox
        with np.errstate(invalid='ignore', divide='ignore'):
            v = to_frac.transform(ellipse_outline(
                params, self.ax.transData.transform,
                window=(bb.x0 - bb.width, bb.x1 + bb.width,
                        bb.y0 - bb.height, bb.y1 + bb.height)))
            a, ab = v, np.roll(v, -1, axis=0) - v
            ap = np.array([fx, fy]) - a
            t = np.clip((ap * ab).sum(axis=1)
                        / np.maximum((ab * ab).sum(axis=1), 1e-18), 0.0, 1.0)
            dist = np.hypot(*(ap - t[:, None] * ab).T)
        dist = dist[np.isfinite(dist)]
        return float(dist.min()) if dist.size else np.inf

    def _delete_polygon_vertex(self, gid, vi):
        """Delete vertex ``vi`` from polygon ``gid``, as one undo step.
        Refuses to drop the polygon below 3 vertices (degenerate), and a
        refusal records no undo step."""
        g = self._gates.get(gid)
        if g is None or g.get('kind') != 'polygon':
            return
        verts = list(g.get('vertices') or [])
        if len(verts) <= 3:
            return  # would degenerate
        if not (0 <= vi < len(verts)):
            return
        ax = getattr(self, 'ax', None)
        if ax is not None and not ax.transData.is_affine:
            # On a non-linear axis the points along the corner's two edges
            # go with it, and its neighbouring corners are joined straight
            # on screen (reroute_on_screen); refused, as below, when fewer
            # than 3 corners would remain.
            from .plotmath import reroute_on_screen
            tr = ax.transData
            kept = reroute_on_screen(verts, vi, None, tr.transform,
                                     tr.inverted().transform)
            if kept is None:
                return
            verts = kept.tolist()
        else:
            del verts[vi]
        self._checkpoint()
        g['vertices'] = verts
        self._redraw_only_gates()
        self._refresh_gate_list()

    def _is_point_along_edge(self, gid, vi):
        """Whether stored point ``vi`` of polygon ``gid`` is one added along
        a bent edge on this non-linear view (_vertices_as_drawn), rather than
        a corner: not a vertex the user placed or can see."""
        g = self._gates.get(gid)
        if g is None or self.ax.transData.is_affine:
            return False
        from .plotmath import screen_corners
        verts = g.get('vertices') or []
        return (0 <= vi < len(verts)
                and not screen_corners(verts, self.ax.transData.transform)[vi])

    def _begin_poly_vertex_drag(self, gid, i, on_edge=False):
        """Start dragging polygon vertex ``i`` -- or, ``on_edge``, a new
        vertex on the edge from ``i`` to ``i + 1``. On a non-linear axis,
        keep the vertices as they are now, so each motion re-routes the
        vertex's edges from them (_move_poly_vertex): a polygon drawn there
        is stored as its corners plus points along each screen-straight edge
        (_vertices_as_drawn), and moving one stored point alone left a notch
        whose edges, straight in data, bent on screen (a dragged triangle
        corner: 4,541 events drawn, 4,957 selected, 862 in one and not the
        other)."""
        g = self._gates.get(gid)
        self._drag_poly_vertices = None
        if g is not None and not self.ax.transData.is_affine:
            self._drag_poly_vertices = (
                [list(v) for v in g.get('vertices') or []], int(i), on_edge)

    def _move_poly_vertex(self, g, vi, point):
        """One step of a vertex drag: re-route from the vertices at press
        time on a non-linear axis (_begin_poly_vertex_drag), else move stored
        vertex ``vi``. Returns False when a re-route was refused (too few
        corners) and nothing moved."""
        if self._drag_poly_vertices is not None:
            from .plotmath import reroute_on_screen
            base, i, on_edge = self._drag_poly_vertices
            tr = self.ax.transData
            moved = reroute_on_screen(base, i, point, tr.transform,
                                      tr.inverted().transform,
                                      on_edge=on_edge)
            if moved is None:
                return False
            g['vertices'] = moved.tolist()
            return True
        verts = list(g.get('vertices') or [])
        if 0 <= vi < len(verts):
            verts[vi] = [float(point[0]), float(point[1])]
            g['vertices'] = verts
        return True

    def _on_press(self, event):
        btn = getattr(event, 'button', 1)
        # The backgate legend swallows clicks over it (so a stray click can't
        # create/select a gate underneath) and starts a drag on its header.
        if self._legend_press(event):
            return
        # A click gives the plot keyboard focus, for the arrow keys.
        try:
            self.canvas.get_tk_widget().focus_set()
        except TclError:
            pass
        key = (getattr(event, 'key', None) or '').lower()
        is_shift = 'shift' in key
        is_alt   = 'alt'   in key

        if self._on_press_zoom(event, btn) or self._on_press_pan(event, btn):
            return

        # ── Right-click gestures (work in any tool) ───────────────────────
        if btn == 3:
            self._on_press_right(event)
            return

        if self._on_press_alt_vertex(event, btn, is_alt):
            return

        # 1) Hit-test for any draggable gate handle (line, corner, edge,
        #    vertex, quadrant centre/axis). If something hits, start a
        #    drag and pick a cursor that hints what the gesture does.
        hit = self._hit_test(event)

        # ── Shift+left-drag: force translate-the-whole-gate even if the
        #    click landed on a vertex / edge / corner. Only meaningful
        #    for gates that have a translate mode (rect, polygon). ──────
        if btn == 1 and is_shift and hit:
            hit = self._shift_translate_hit(hit)

        if hit:
            self._on_press_grab(event, hit)
            return

        if event.inaxes is not self.ax:
            return
        self._on_press_quadrant_tool(event)

    def _on_press_zoom(self, event, btn):
        """Zoom-to tool: left-drag draws a zoom rectangle (gating is off).
        True when the press started one."""
        if (self._zoom_mode and btn == 1 and event.inaxes is self.ax
                and event.xdata is not None):
            self._zoom_start = (event.xdata, event.ydata)
            return True
        return False

    def _on_press_pan(self, event, btn):
        """Middle-button drag = pan (records a fixed press-time reference
        so the pan can't feed back on itself). True when the press was
        one."""
        if btn == 2 and event.inaxes is self.ax:
            try:
                bbox = self.ax.get_window_extent()
                self._pan_start = (event.x, event.y, self.ax.get_xlim(),
                                   self.ax.get_ylim(), bbox.width, bbox.height)
                self.canvas.get_tk_widget().config(cursor='fleur')
            except Exception:  # noqa: BLE001 - pan gesture state only
                self._pan_start = None
            return True
        return False

    def _on_press_right(self, event):
        """Smart "±vertex" — on a polygon vertex it deletes, on a polygon
        edge it inserts. Anywhere else the right-click is a no-op so it
        doesn't accidentally pan / open a menu / etc. Each takes its own
        undo step, and only when it changes the polygon."""
        hit = self._hit_test(event)
        if hit:
            kind = hit[0]
            if kind == 'poly_vertex':
                _, gid, vi = hit   # type: ignore[misc]
                if self._is_point_along_edge(gid, int(vi)):
                    # The nearest stored point on a bent edge: a click
                    # on the edge, which adds a vertex. Deleting the
                    # point re-routed the edge as it was, a no-op.
                    self._insert_polygon_vertex(
                        gid, int(vi) + 1, event.xdata, event.ydata)
                else:
                    self._delete_polygon_vertex(gid, int(vi))
                return
            if kind == 'poly_edge':
                _, gid, edge_idx = hit   # type: ignore[misc]
                self._insert_polygon_vertex(
                    gid, int(edge_idx) + 1,
                    event.xdata, event.ydata)
                return

    def _on_press_alt_vertex(self, event, btn, is_alt):
        """Alt+left-click: drop a new vertex in the polygon under the
        cursor (or nearest polygon when no polygon contains it). True when
        one was added."""
        if (btn == 1 and is_alt and event.inaxes is self.ax
                and event.xdata is not None and event.ydata is not None):
            gid = self._polygon_under_point(event.xdata, event.ydata)
            if gid is not None:
                self._checkpoint()
                g = self._gates[gid]
                verts = list(g.get('vertices') or [])
                verts.append([float(event.xdata), float(event.ydata)])
                g['vertices'] = verts
                self._redraw_only_gates()
                self._refresh_gate_list()
                return True
        return False

    def _shift_translate_hit(self, hit):
        """The translate drag of the gate `hit` grabbed, for a shift-press;
        `hit` itself for a gate without one."""
        gid = self._gid_from_hit(hit)
        if gid and gid in self._gates:
            g = self._gates[gid]
            k = g.get('kind')
            if k == 'rect':
                hit = ('rect_translate', gid)
            elif k == 'polygon':
                hit = ('poly_translate', gid)
            elif k == 'ellipsoid':
                hit = ('ellipse_translate', gid)
            # threshold/interval/quadrant have no translate kind —
            # fall through to existing behaviour.
        return hit

    def _on_press_grab(self, event, hit):
        """A press on a gate handle (`hit`, from _hit_test): start its drag."""
        kind = hit[0]
        # poly_edge is special: insert a new vertex at the click
        # position and become a poly_vertex drag immediately. That
        # matches FlowJo's "click an edge to add a point and shape it".
        if kind == 'poly_edge':
            self._on_press_poly_edge(event, hit)
            return
        # A handle was grabbed — snapshot the pre-drag geometry so the
        # whole drag is one undo step (motion mutates in place).
        self._checkpoint()
        self._drag_state = hit
        if kind == 'poly_vertex':
            self._begin_poly_vertex_drag(hit[1], int(hit[2]))
        if (kind in ('rect_translate', 'poly_translate', 'ellipse_translate',
                     'ellipse_rim', 'ellipse_rotate')
                and not self._begin_drag_translate(event, hit)):
            return
        # From here to the release, a mouse move redraws the outlines
        # alone over a saved picture of the plot (see _redraw_only_gates).
        self._drag_blit = True
        self._drag_bg = None
        self._redraw_only_gates()
        self.canvas.get_tk_widget().config(cursor=self._drag_cursor(hit))

    def _on_press_poly_edge(self, event, hit):
        """A press on a polygon edge: insert a vertex at the click and drag
        it."""
        _, gid, edge_idx = hit
        g = self._gates.get(gid)
        if g is not None and event.xdata is not None and event.ydata is not None:
            self._checkpoint()
            new_i = int(edge_idx) + 1
            click = (float(event.xdata), float(event.ydata))
            # On a non-linear axis the edge is re-routed through the
            # new vertex from the corners around it, found before it
            # is added: put in between two points along a drawn edge,
            # it would make them corners, and the drag would raise a
            # tent between them.
            self._begin_poly_vertex_drag(gid, int(edge_idx), on_edge=True)
            if (self._drag_poly_vertices is None
                    or not self._move_poly_vertex(g, new_i, click)):
                self._drag_poly_vertices = None
                verts = list(g.get('vertices') or [])
                verts.insert(new_i, list(click))
                g['vertices'] = verts
            self._drag_state = ('poly_vertex', gid, new_i)
            self._drag_blit = True
            self._drag_bg = None
            self._redraw_only_gates()
            self.canvas.get_tk_widget().config(cursor='fleur')

    def _begin_drag_translate(self, event, hit):
        """Translate / resize / rotate drags cache the press anchor + a deep
        copy of the gate at start, so motion applies the delta to the
        *original* geometry — no rounding drift over the drag. False (and
        the drag dropped) when there is no gate or no press point."""
        import copy as _copy
        kind = hit[0]
        _, gid_t = hit
        g_t = self._gates.get(gid_t)
        if g_t is None or event.xdata is None or event.ydata is None:
            self._drag_state = None
            return False
        ctx = {
            'anchor_x': float(event.xdata),
            'anchor_y': float(event.ydata),
            'orig':     _copy.deepcopy(g_t),
        }
        # Rotation needs the press direction from the centre so
        # motion can measure the swept angle.
        if kind == 'ellipse_rotate':
            om = g_t.get('mean', [0.0, 0.0])
            ctx['rot_anchor_angle'] = float(np.arctan2(
                float(event.ydata) - float(om[1]),
                float(event.xdata) - float(om[0])))
        self._drag_translate_ctx = ctx
        return True

    # Cursor hint per drag kind; rect_corner / poly_vertex / quad_origin and
    # the translates get 'fleur', a rect edge the arrow across it.
    _DRAG_CURSORS = {'v': 'sb_h_double_arrow', 'quad_x': 'sb_h_double_arrow',
                     'h': 'sb_v_double_arrow', 'quad_y': 'sb_v_double_arrow',
                     'ellipse_rotate': 'exchange'}

    def _drag_cursor(self, hit):
        """The Tk cursor that hints what dragging `hit` does."""
        kind = hit[0]
        if kind == 'rect_edge':
            return ('sb_v_double_arrow' if hit[2] in ('top', 'bottom')
                    else 'sb_h_double_arrow')
        return self._DRAG_CURSORS.get(kind, 'fleur')

    def _on_press_quadrant_tool(self, event):
        """A press on empty plot (no handle grabbed)."""
        # 2) Region-shape tools (rect/polygon/lasso) are handled by their
        #    matplotlib Selector — we don't intercept those clicks here.
        tool = (self.gate_tool_var.get() if hasattr(self, 'gate_tool_var')
                else 'quadrant')
        if tool != 'quadrant':
            return

        # 3) Quadrant tool: double-click or shift-click → add gate(s).
        is_add = (event.dblclick
                  or 'shift' in (getattr(event, 'key', None) or '').lower())
        if not is_add:
            return
        x = resolve_channel(self.x_combo.get())
        y = resolve_channel(self.y_combo.get())
        mode = self.mode_var.get()
        if mode == 'histogram':
            # 1D: single threshold gate on the click x position.
            if x and event.xdata is not None:
                self._add_gate_multi({'kind': 'threshold', 'channel': x,
                                      'value': float(event.xdata)})
        elif not self._add_quadrant_set_at(event, x, y):
            return
        self._schedule_replot(0)

    def _add_quadrant_set_at(self, event, x, y):
        """2D: emit 4 quadrant rect gates centred on the click. Each
        quadrant is a separate rect so the user can toggle / colour
        them independently. The outer sides are OPEN (the ±1e12
        sentinel, as parse_quadrant writes an imported QuadrantGate),
        so the four partition the parent. They must not be the axis
        view at the moment of the click: every event outside the view
        would then fall in no quadrant, on the default log axes every
        event <= 0 (measured: 37% of a compensated sample), and after
        a zoom whatever lies off-screen. False when there is no place
        or no channel to put them on."""
        if (not x or not y
                or event.xdata is None or event.ydata is None):
            return False
        xc, yc = float(event.xdata), float(event.ydata)
        xl, xh = -OPEN, OPEN
        yl, yh = -OPEN, OPEN
        parent = self._selected_gate_id()
        # Shared identifier so the 4 quadrant rects can be moved
        # together (drag the origin or one of the dividing axes) at
        # hit-test / motion time.
        qs_id = self._new_quad_set_id()
        for label, x0, x1, y0, y1 in [
                ('Q++ (x>, y>)', xc, xh, yc, yh),
                ('Q+- (x>, y<)', xc, xh, yl, yc),
                ('Q-+ (x<, y>)', xl, xc, yc, yh),
                ('Q-- (x<, y<)', xl, xc, yl, yc)]:
            self._add_gate_multi({'kind': 'rect',
                                  'x_channel': x, 'y_channel': y,
                                  'x0': float(x0), 'x1': float(x1),
                                  'y0': float(y0), 'y1': float(y1),
                                  'label': label,
                                  'quad_set':       qs_id,
                                  'quad_origin_x':  float(xc),
                                  'quad_origin_y':  float(yc)},
                                 parent_id=parent)
        return True

    def _new_quad_set_id(self):
        """A quadrant-set id no gate here has: past the counter and past
        every ``qsN`` in the live gates, each sample's and each tab's, which
        a reopened session, template, paste or undo may have brought in
        above the counter. The counter is raised to it."""
        sets = list(self._sample_gates.values())     # the live ones too
        for t in self._tabs().tabs:
            sets.extend((t.gates or {}).values())
        ids = set().union(*(quad_set_ids(g.values()) for g in sets))
        self._quad_set_seq = max(self._quad_set_seq,
                                 highest_quad_set_number(ids)) + 1
        return f'qs{self._quad_set_seq}'

    def _separate_quad_sets(self, gates, touched):
        """After gates ``touched`` (ids) came into one sample's ``gates`` by
        a paste, copy, move or template, give each quadrant set among them
        that shares its id with another set there a new id
        (gate_store.separate_quad_sets). Returns how many changed."""
        touched = [i for i in dict.fromkeys(touched) if i in gates]
        mine = set(touched)
        taken = quad_set_ids(g for i, g in gates.items() if i not in mine)
        return separate_quad_sets([gates[i] for i in touched], taken,
                                  self._new_quad_set_id)

    def _on_scroll(self, event):
        """Mouse-wheel zoom around the cursor (no effect off the axes)."""
        if event.inaxes is not self.ax or event.xdata is None:
            return
        f = 1 / 1.2 if event.button == 'up' else 1.2
        self._zoom_step(f, event.xdata, event.ydata)

    def _on_release(self, event):
        # Finish a zoom-to drag: set the limits to the rectangle (ignore a
        # zero-area click).
        if self._zoom_mode and self._zoom_start is not None:
            x0, y0 = self._zoom_start
            self._zoom_start = None
            if self._zoom_rect_artist is not None:
                try:
                    self._zoom_rect_artist.remove()
                except Exception:  # noqa: BLE001 - artist may already be removed
                    pass
                self._zoom_rect_artist = None
            if (getattr(event, 'xdata', None) is not None
                    and abs(event.xdata - x0) > 1e-9
                    and abs(event.ydata - y0) > 1e-9):
                self.ax.set_xlim(min(x0, event.xdata), max(x0, event.xdata))
                self.ax.set_ylim(min(y0, event.ydata), max(y0, event.ydata))
                self._remember_zoom()
            self.canvas.draw_idle()
            return
        if self._pan_start is not None:
            self._pan_start = None
            self._remember_zoom()
            try:
                self.canvas.get_tk_widget().config(cursor='')
            except TclError:
                pass
            return
        if self._legend_drag is not None:
            self._legend_drag = None
            return
        was_dragging = self._drag_state is not None
        drag = self._drag_state
        self._drag_state = None
        self._drag_translate_ctx = None    # always clear; cheap if unset
        self._drag_poly_vertices = None
        self.canvas.get_tk_widget().config(cursor='')
        self._end_drag_blit()
        if drag is not None and drag[0] in ('rect_corner', 'rect_edge'):
            # An edge dragged to the end of the axis opens, as one drawn
            # there does (see _axis_ends).
            self._open_rect_at_axis_ends(drag[1])
        # Refresh the gate tree once at end-of-drag so the description
        # text (rect bounds, polygon vert count, etc.) reflects the new
        # geometry. We skipped this during motion for performance.
        if was_dragging or event is None or event.inaxes is None:
            self._refresh_gate_list()
        if was_dragging:
            self._recount_after_drag()

    def _recount_after_drag(self):
        """A gate was moved: count its populations again off the window
        thread (the plot cache's background worker, active sample first),
        then replot once so the labels and a gated view show the new counts.
        Without the worker (turned off) the replot counts them itself."""
        name = self._active_sample
        if (name not in self._samples or getattr(self, '_plotcache_closed', False)
                or not getattr(self, '_plotcache_warm_enabled', True)):
            self._schedule_replot(0)
            return
        self._replot_when_warm = name
        self._warm_schedule(0)

    def _open_rect_at_axis_ends(self, gid):
        """Open the sides of rect `gid` that sit at an end of the plotted
        axes (scales.open_rect_edges), when it is drawn on them."""
        g = self._gates.get(gid)
        if g is None or g.get('kind') != 'rect':
            return
        x = resolve_channel(self.x_combo.get())
        y = resolve_channel(self.y_combo.get())
        if (g.get('x_channel'), g.get('y_channel')) != (x, y):
            return
        from .scales import open_rect_edges
        before = (g['x0'], g['x1'], g['y0'], g['y1'])
        g['x0'], g['x1'] = open_rect_edges(float(g['x0']), float(g['x1']),
                                           self._axis_ends('x', x))
        g['y0'], g['y1'] = open_rect_edges(float(g['y0']), float(g['y1']),
                                           self._axis_ends('y', y))
        if (g['x0'], g['x1'], g['y0'], g['y1']) != before:
            self._redraw_only_gates()
            if self._filters_to_gated():
                self._schedule_replot(0)

    def _on_motion(self, event):
        # Zoom-to rubber-band rectangle while dragging in zoom mode.
        if self._zoom_mode and self._zoom_start is not None:
            self._motion_zoom_band(event, self._zoom_start)
            return
        # Middle-button pan in progress: shift the limits by the pixel delta
        # mapped through the press-time scale (stable, no feedback).
        if self._pan_start is not None:
            self._motion_pan(event, self._pan_start)
            return
        # Dragging the backgate legend by its header → move its anchor and do a
        # cheap legend-only redraw (no full scatter re-render).
        if self._legend_drag is not None:
            self._motion_legend(event, self._legend_drag)
            return
        if self._drag_state is None or event.inaxes is not self.ax:
            return
        kind = self._drag_state[0]
        cx = event.xdata
        cy = event.ydata
        if cx is None and cy is None:
            return
        # Each drag kind's handler mutates the gate; it returns True when
        # the outlines are to be redrawn.
        drag = self._MOTION_DRAGS.get(kind)
        if drag is None or not getattr(self, drag)(kind, cx, cy):
            return

        # All non-line drags redraw the outlines from the mutated gate dict
        # (blitted, see _redraw_only_gates). The tree, the counts and a
        # gated view wait for the release (_recount_after_drag).
        self._redraw_only_gates()

    # _on_motion's handler (a method name) per drag-state kind.
    _MOTION_DRAGS = {
        'v': '_motion_drag_line', 'h': '_motion_drag_line',
        'rect_corner': '_motion_drag_rect', 'rect_edge': '_motion_drag_rect',
        'poly_vertex': '_motion_drag_poly_vertex',
        'rect_translate': '_motion_drag_translate',
        'poly_translate': '_motion_drag_translate',
        'ellipse_translate': '_motion_drag_translate',
        'ellipse_rim': '_motion_drag_ellipse_rim',
        'ellipse_rotate': '_motion_drag_ellipse_rotate',
        'quad_origin': '_motion_drag_quad', 'quad_x': '_motion_drag_quad',
        'quad_y': '_motion_drag_quad',
    }

    def _motion_zoom_band(self, event, start):
        """Redraw the zoom-to rubber band from the press to the cursor."""
        if getattr(event, 'xdata', None) is None or event.inaxes is not self.ax:
            return
        x0, y0 = start
        ex, ey = float(event.xdata), float(event.ydata)
        if self._zoom_rect_artist is not None:
            try:
                self._zoom_rect_artist.remove()
            except Exception:  # noqa: BLE001 - artist may already be removed
                pass
        from matplotlib.patches import Rectangle
        self._zoom_rect_artist = Rectangle(
            (min(x0, ex), min(y0, ey)),
            abs(ex - x0), abs(ey - y0), fill=False,
            edgecolor='#4f8cff', lw=1.2, ls='--', zorder=20)
        self.ax.add_patch(self._zoom_rect_artist)
        self.canvas.draw_idle()

    def _motion_pan(self, event, start):
        """One step of a middle-button pan."""
        if getattr(event, 'x', None) is None or event.y is None:
            return
        ex, ey, xl, yl, bw, bh = start
        if bw and bh:
            # Moved in each axis's own scale (decades on log): a linear step
            # took a log axis's lower limit to zero or below.
            from .editor_plot import panned_lims
            self.ax.set_xlim(*panned_lims(self.ax.xaxis, xl,
                                          (event.x - ex) / bw))
            self.ax.set_ylim(*panned_lims(self.ax.yaxis, yl,
                                          (event.y - ey) / bh))
            self.canvas.draw_idle()

    def _motion_legend(self, event, d):
        """One step of a backgate-legend drag."""
        if getattr(event, 'x', None) is not None and event.y is not None:
            try:
                inv = self.ax.transAxes.inverted()
                f0 = inv.transform((d['sx'], d['sy']))
                f1 = inv.transform((event.x, event.y))
                ax0, ay0 = d['anchor']
                nx = min(0.92, max(0.0, ax0 + (f1[0] - f0[0])))
                ny = min(1.0, max(0.10, ay0 + (f1[1] - f0[1])))
                self._backgate_legend_anchor = (nx, ny)
                self._reposition_backgate_legend()
            except Exception:  # noqa: BLE001 - legend drag is cosmetic
                pass

    def _motion_drag_line(self, kind, cx, cy):
        """1D axis line drag (existing): moves the gate and its line, and
        blits; returns False (no outline redraw)."""
        _, key = self._drag_state   # type: ignore[misc]
        if ':' in key:
            gid, side = key.split(':', 1)
        else:
            gid, side = key, None
        g = self._gates.get(gid)
        if g is None:
            return False
        if kind == 'v' and cx is not None:
            new_val = float(cx)
            if g['kind'] == 'threshold':
                g['value'] = new_val
            elif g['kind'] == 'interval':
                g['lo' if side == 'lo' else 'hi'] = new_val
                if g['lo'] > g['hi']:
                    g['lo'], g['hi'] = g['hi'], g['lo']
            line = self._vlines.get(key)
            if line is not None:
                line.set_xdata([new_val, new_val])
        elif kind == 'h' and cy is not None:
            new_val = float(cy)
            if g['kind'] == 'threshold':
                g['value'] = new_val
            elif g['kind'] == 'interval':
                g['lo' if side == 'lo' else 'hi'] = new_val
                if g['lo'] > g['hi']:
                    g['lo'], g['hi'] = g['hi'], g['lo']
            line = self._hlines.get(key)
            if line is not None:
                line.set_ydata([new_val, new_val])
        # No _refresh_gate_list() here: this fires on every raw mousemove,
        # and the rebuild is O(total tree rows) across ALL samples — 8 ms
        # at 20 samples x 30 gates, which at the ~60 mousemove events a
        # second a drag generates is ~480 ms of Tk work per second of
        # dragging. (The 8 ms is a measurement and is not currently
        # regenerable; the rest is arithmetic from it, and the
        # O(total rows) shape is verifiable by reading
        # _refresh_gate_list.) Line gates, like every other drag kind,
        # rely on _on_release to refresh once at end-of-drag (see the
        # comment there). The moved line itself is redrawn
        # above, so the plot still tracks the cursor; the events are not
        # redrawn or recounted until the release (_recount_after_drag).
        self._blit_drag_frame()
        return False

    def _motion_drag_rect(self, kind, cx, cy):
        """Rect corner / edge drag."""
        _, gid, which = self._drag_state   # type: ignore[misc]
        g = self._gates.get(gid)
        if g is None or g.get('kind') != 'rect':
            return False
        x0, x1 = sorted([float(g['x0']), float(g['x1'])])
        y0, y1 = sorted([float(g['y0']), float(g['y1'])])
        if kind == 'rect_corner' and cx is not None and cy is not None:
            x0, x1, y0, y1 = self._rect_corner_to(which, x0, x1, y0, y1,
                                                  cx, cy)
        elif kind == 'rect_edge':
            x0, x1, y0, y1 = self._rect_edge_to(which, x0, x1, y0, y1, cx, cy)
        if x0 > x1: x0, x1 = x1, x0
        if y0 > y1: y0, y1 = y1, y0
        g['x0'], g['x1'], g['y0'], g['y1'] = x0, x1, y0, y1
        return True

    @staticmethod
    def _rect_corner_to(which, x0, x1, y0, y1, cx, cy):
        """Rect bounds with corner `which` moved to (cx, cy)."""
        if which == 'bl':   x0, y0 = float(cx), float(cy)
        elif which == 'br': x1, y0 = float(cx), float(cy)
        elif which == 'tl': x0, y1 = float(cx), float(cy)
        elif which == 'tr': x1, y1 = float(cx), float(cy)
        return x0, x1, y0, y1

    @staticmethod
    def _rect_edge_to(which, x0, x1, y0, y1, cx, cy):
        """Rect bounds with edge `which` moved to the cursor (cx or cy)."""
        if which == 'top'    and cy is not None: y1 = float(cy)
        elif which == 'bottom' and cy is not None: y0 = float(cy)
        elif which == 'left'   and cx is not None: x0 = float(cx)
        elif which == 'right'  and cx is not None: x1 = float(cx)
        return x0, x1, y0, y1

    def _motion_drag_poly_vertex(self, kind, cx, cy):
        """Polygon vertex drag."""
        if cx is None or cy is None:
            return False
        _, gid, vi = self._drag_state   # type: ignore[misc]
        g = self._gates.get(gid)
        if g is None or g.get('kind') != 'polygon':
            return False
        if not self._move_poly_vertex(g, int(vi), (float(cx), float(cy))):
            # Too few corners to re-route: move the one stored point.
            self._drag_poly_vertices = None
            self._move_poly_vertex(g, int(vi), (float(cx), float(cy)))
        return True

    def _motion_drag_translate(self, kind, cx, cy):
        """Translate the whole shape (rect / polygon / ellipsoid) in display
        space, as FlowJo and the phone do (gate_move): the gate keeps its
        look on a log or logicle axis while its stored size changes."""
        if cx is None or cy is None:
            return False
        _, gid = self._drag_state   # type: ignore[misc]
        g = self._gates.get(gid)
        ctx = self._drag_translate_ctx or {}
        orig = ctx.get('orig')
        if g is None or orig is None:
            return False
        want = {'rect_translate': 'rect', 'poly_translate': 'polygon',
                'ellipse_translate': 'ellipsoid'}.get(kind)
        if g.get('kind') != want:
            return True
        fx, fy = axis_move_fns(self.ax.xaxis), axis_move_fns(self.ax.yaxis)
        dx = display_delta(fx, ctx['anchor_x'], cx)
        dy = display_delta(fy, ctx['anchor_y'], cy)
        moved = move_gate(orig, dx, dy, fx, fy)
        if moved is not None:
            g.update(moved)
        return True

    def _motion_drag_ellipse_rim(self, kind, cx, cy):
        """Ellipsoid resize (drag the rim). Uniformly scale the covariance so the rim passes through the
        cursor: if the cursor sits at Mahalanobis radius md (under the
        ORIGINAL Σ), scaling Σ by (md/r0)² moves the rim onto it."""
        if cx is None or cy is None:
            return False
        _, gid = self._drag_state   # type: ignore[misc]
        g = self._gates.get(gid)
        ctx = self._drag_translate_ctx or {}
        orig = ctx.get('orig')
        if g is None or orig is None or g.get('kind') != 'ellipsoid':
            return False
        mean = np.asarray(orig['mean'], dtype=float)
        cov0 = np.asarray(orig['cov'], dtype=float)
        dist_sq = float(orig.get('distance_sq', 4.0))
        try:
            inv0 = np.linalg.inv(cov0)
        except np.linalg.LinAlgError:
            return False
        d = np.array([float(cx) - mean[0], float(cy) - mean[1]])
        md_sq = float(d @ inv0 @ d)
        r0_sq = max(dist_sq, 1e-12)
        scale = md_sq / r0_sq                 # = (md/r0)²
        scale = max(scale, 1e-6)              # never collapse to zero
        g['cov'] = (cov0 * scale).tolist()
        return True

    def _motion_drag_ellipse_rotate(self, kind, cx, cy):
        """Ellipsoid rotate (drag the top handle). Rotate Σ by the angle swept between the handle's original
        direction and the cursor direction, both measured from centre."""
        if cx is None or cy is None:
            return False
        _, gid = self._drag_state   # type: ignore[misc]
        g = self._gates.get(gid)
        ctx = self._drag_translate_ctx or {}
        orig = ctx.get('orig')
        if g is None or orig is None or g.get('kind') != 'ellipsoid':
            return False
        mean = np.asarray(orig['mean'], dtype=float)
        cov0 = np.asarray(orig['cov'], dtype=float)
        a0 = float(ctx.get('rot_anchor_angle', 0.0))
        a1 = float(np.arctan2(float(cy) - mean[1], float(cx) - mean[0]))
        dtheta = a1 - a0
        c, s = np.cos(dtheta), np.sin(dtheta)
        rot = np.array([[c, -s], [s, c]])
        g['cov'] = (rot @ cov0 @ rot.T).tolist()
        return True

    def _motion_drag_quad(self, kind, cx, cy):
        """Quadrant centre / divider drag: the set on the plotted axes
        (_hit_quadrants found it there)."""
        _, qs, parent = self._drag_state   # type: ignore[misc]
        key = (qs, resolve_channel(self.x_combo.get()),
               resolve_channel(self.y_combo.get()), parent)
        if kind == 'quad_origin' and cx is not None and cy is not None:
            self._update_quad_set(qs, new_x=float(cx), new_y=float(cy),
                                  key=key)
        elif kind == 'quad_x' and cx is not None:
            self._update_quad_set(qs, new_x=float(cx), new_y=None,
                                  key=key)
        elif kind == 'quad_y' and cy is not None:
            self._update_quad_set(qs, new_x=None, new_y=float(cy),
                                  key=key)
        else:
            return False
        return True

    def _clear_selected_gate(self):
        """Clear button. Removes gates based on the current selection — the
        samples themselves are never removed (use Remove for that):
          • gate row   → that gate AND all its descendants (cascade)
          • sample row → every gate on that sample (the sample stays)
          • trial row  → every gate on all samples in that trial
        In a tab other than All, a sample or trial row reaches only what
        the row shows: the trial's members the tab shows, and of each the
        gates the tab shows (``_purge_tab_gates``).
        Handles a multi-row selection as a single undo step."""
        sel = self.gate_tv.selection()
        if not sel:
            self.status_var.set("Select a gate, sample, or trial to clear.")
            return
        gate_targets = []        # (sample_name, gid) → cascade
        sample_targets = []      # sample_name → all gates
        for iid in sel:
            p = self._parse_iid(iid)
            if p is None:
                continue
            if p[0] == 'gate':
                gate_targets.append((p[1], p[2]))
            elif p[0] == 'sample':
                sample_targets.append(p[1])
            elif p[0] == 'trial':
                # In a tab: only the members the row lists.
                sample_targets.extend(self._row_members(p))
        if not gate_targets and not sample_targets:
            self.status_var.set("Select a gate, sample, or trial to clear.")
            return
        self._checkpoint()
        removed = 0
        # Whole-sample clears first; a gate caught by both (its sample is also
        # selected) is then a no-op rather than a double-count.
        hidden = 0
        for name in dict.fromkeys(sample_targets):
            gone, kept = self._purge_tab_gates(name)
            removed += gone
            hidden += kept
        for name, gid in gate_targets:
            removed += self._purge_gate_subtree(name, gid)
        self._refresh_gate_list()
        self._schedule_replot(0)
        if removed:
            self._audit('gate.remove', n_gates=removed,
                        samples=sorted(set(sample_targets)
                                       | {n for n, _ in gate_targets}))
        note = self._broken_boolean_note(n for n, _ in gate_targets)
        if hidden:
            note += (f"; kept {hidden} gate(s) this tab doesn't show, or "
                     f"that those gates need")
        self.status_var.set(
            f"Cleared {removed} gate(s){note} — Ctrl+Z to undo." if removed
            else f"No gates to clear{note}.")

    def _broken_boolean_note(self, sample_names):
        """Status-line suffix naming boolean gates in ``sample_names`` that
        have lost an operand, or ''. Deleting an operand leaves the boolean in
        place, and gate_to_mask then admits no events (dropping the missing
        operand instead would silently widen an AND or a NOT); this says so
        rather than leave an empty population to be noticed. A boolean built
        on one (NOT over it, OR with it) selects nothing too, and is named
        with it (gate_text.broken_boolean_names)."""
        from .gate_text import broken_boolean_names
        lost, built_on = [], []
        for name in dict.fromkeys(sample_names):
            more_lost, more_built = broken_boolean_names(
                self._sample_gates.get(name, {}))
            lost += more_lost
            built_on += more_built
        return self._lost_operand_note(lost, built_on)

    @staticmethod
    def _lost_operand_note(names, built_on=()):
        """gate_text.lost_operand_note: the status-line suffix naming the
        boolean gates that select nothing, or ''."""
        from .gate_text import lost_operand_note
        return lost_operand_note(names, built_on)

    def _remove_gate_cascade_in(self, sample_name, gid):
        """Cascade-delete a gate + its descendants from any sample's tree
        (not just the active one). Undoable."""
        self._checkpoint()
        self._purge_gate_subtree(sample_name, gid)

    def _purge_gate_subtree(self, sample_name, gid):
        """Remove ``gid`` and every descendant from ``sample_name``'s gate tree,
        in place (the caller owns the undo checkpoint). Mutating the existing
        dict/list — not rebinding them — keeps the active sample's ``self._gates``
        / ``_gate_id_order`` references valid. Returns the number removed."""
        return len(remove_gate(self._sample_gates.get(sample_name, {}),
                               self._sample_gate_order.get(sample_name, []),
                               gid))

    def _purge_all_gates(self, sample_name):
        """Remove every gate from ``sample_name`` in place (caller owns the undo
        checkpoint), leaving the sample itself loaded. Clears the dict/list in
        place so the active sample's ``self._gates`` / ``_gate_id_order``
        references stay valid. Returns the number removed."""
        gates = self._sample_gates.get(sample_name)
        if not gates:
            return 0
        order = self._sample_gate_order.get(sample_name)
        return clear_gates(gates, order if order is not None else [])

    def _tab_gate_victims(self, name, keep=None):
        """Ids of ``name``'s gates that clearing the whole sample removes in
        the active tab, and how many of its gates a tab-wide clear keeps for
        the gates the tab hides, as ``(victims, n_kept)``. Victims are the
        gates the tab shows, less those ``keep(gate)`` spares and less every
        gate a hidden gate needs (``gate_closure``: the gates it sits under,
        and the operands of a hidden boolean gate, with theirs); removing one
        of those would take the hidden gate with it or leave a boolean that
        selects nothing. ``n_kept`` counts the hidden gates and the shown
        ones held for them. Victims are closed under children apart from the
        gates ``keep`` spares, so removing each without cascade never strands
        a hidden gate. On the All tab every gate is shown, so this is every
        gate ``keep`` doesn't spare and ``n_kept`` is 0."""
        from .view_tabs import gate_closure
        gates = self._sample_gates.get(name) or {}
        shown = self._tab_shown_gates(name, gates)
        if shown is None:
            shown = set(gates)
        hold: set = set()
        for gid in gates:
            if gid not in shown:
                hold.update(gate_closure(gates, gid))
        victims = [gid for gid, g in gates.items()
                   if gid in shown and gid not in hold
                   and not (keep and keep(g))]
        return victims, len(hold & set(gates))

    def _purge_tab_gates(self, name):
        """Remove ``name``'s gates that the active tab shows (all of them on
        the All tab) in place; the caller owns the undo checkpoint. Returns
        ``(n_removed, n_kept)``: ``n_kept`` as in ``_tab_gate_victims``."""
        victims, hidden = self._tab_gate_victims(name)
        if not hidden:
            return self._purge_all_gates(name), 0
        gates = self._sample_gates.get(name, {})
        order = self._sample_gate_order.get(name, [])
        removed = sum(len(remove_gate(gates, order, gid, cascade=False))
                      for gid in victims)
        return removed, hidden

    def _clear_all(self):
        """Clear gates from EVERY loaded sample, leaving the samples themselves
        intact. In a tab other than All, "every" is the samples the tab shows
        and, of each, the gates it shows (``_tab_gate_victims``); the All tab
        clears them all. Auto-clean gates are PRESERVED by default (they're
        the cleaning foundation) — a checkbox in the confirm dialog opts into
        clearing them too. Confirmed (bulk wipe) but undoable. To remove
        samples, use Remove.
        """
        names = self._tab_samples()
        every = {n: self._tab_gate_victims(n)[0] for n in names}
        total = sum(len(v) for v in every.values())
        if total == 0:
            self.status_var.set("No gates to clear.")
            return
        n = sum(1 for v in every.values() if v)
        n_ac = sum(1 for nm, v in every.items() for gid in v
                   if self._sample_gates[nm][gid].get('kind') == 'autoclean')
        include_ac = self._ask_clear_all(total, n, n_ac)
        if include_ac is None:                 # cancelled
            return
        self._checkpoint()
        removed = 0

        def spare(g):
            return not include_ac and g.get('kind') == 'autoclean'
        for name in names:
            gates = self._sample_gates.get(name, {})
            order = self._sample_gate_order.get(name, [])
            for gid in self._tab_gate_victims(name, keep=spare)[0]:
                removed += len(remove_gate(gates, order, gid, cascade=False))
        self._refresh_gate_list()
        self._schedule_replot(0)
        kept = (" (auto-clean kept)" if n_ac and not include_ac else "")
        where = ("all samples" if self._tabs().active.is_all
                 else "the samples this tab shows")
        self.status_var.set(
            f"Cleared {removed} gate(s) from {where}{kept}; samples kept.")
