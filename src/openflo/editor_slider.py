"""Threshold-slider side panel and per-axis scale/range dialog.

Self-contained slice of ViewGateEditorWindow (see editor_base.EditorMixin).
"""
from __future__ import annotations

import numpy as np

from .editor_base import EditorMixin
from .gate_store import ONE_D_KINDS
from .ui_logic import resolve_channel


class SliderMixin(EditorMixin):
    """The 1-D threshold slider panel (kind, lo/hi) and the axis scale/range dialog that drives it."""

    def _show_slider_panel(self, show):
        if show:
            self.slider_panel.grid(row=2, column=0, sticky='ew', pady=(4, 0))
        else:
            self.slider_panel.grid_remove()

    def _sync_slider_panel(self):
        """Visibility + range for the slider panel, based on current mode
        and X channel. Called from _replot at the end."""
        self._update_mode_options()
        mode = self.mode_var.get()
        if mode != 'histogram':
            self._show_slider_panel(False)
            return
        x = resolve_channel(self.x_combo.get())
        if not x:
            self._show_slider_panel(False)
            return
        self._show_slider_panel(True)
        # Range: derived from the currently-displayed data's x range.
        try:
            xl, xh = self.ax.get_xlim()
        except Exception:  # noqa: BLE001 - slider range is cosmetic
            xl, xh = 0.0, 1.0
        if not np.isfinite(xl) or not np.isfinite(xh) or xh <= xl:
            xl, xh = 0.0, 1.0
        self.slider_lo.configure(from_=float(xl), to=float(xh))
        self.slider_hi.configure(from_=float(xl), to=float(xh))
        self._slider_axis_label.configure(
            text=f"channel: {self._fmt_channel(x)}")
        # If the X channel changed, seed the slider value(s) from the
        # current gate-on-this-channel (or the axis midpoint).
        if x != self._slider_channel:
            self._slider_dragging = False
            self._slider_channel = x
            self._slider_gate_id = self._find_1d_gate_id_for(x)
            self._seed_sliders_from_gate(xl, xh)
        # UI-only refresh: show/hide the hi slider, update labels. We
        # explicitly DO NOT call _commit_slider_to_gate here — the
        # slider panel should not create gates on its own when the user
        # merely switches mode or channel. Only a user-driven slider
        # drag commits.
        self._update_slider_ui()

    def _find_1d_gate_id_for(self, ch):
        for gid, g in self._gates.items():
            if g.get('channel') == ch and g.get('kind') in ONE_D_KINDS:
                return gid
        return None

    def _seed_sliders_from_gate(self, xl, xh):
        """Set slider positions from the existing gate, falling back to
        axis-midpoint quartiles when no gate exists yet."""
        self._slider_updating = True
        try:
            g = (self._gates.get(self._slider_gate_id)
                 if self._slider_gate_id else None)
            if g is None:
                mid = (xl + xh) * 0.5
                span = (xh - xl) * 0.25
                self.slider_lo.set(mid - span)
                self.slider_hi.set(mid + span)
            elif g['kind'] == 'threshold':
                self.slider_lo.set(float(g['value']))
                self.slider_hi.set(float(g['value']))
                self.slider_kind_var.set('threshold')
            elif g['kind'] == 'interval':
                self.slider_lo.set(float(g['lo']))
                self.slider_hi.set(float(g['hi']))
                self.slider_kind_var.set('interval')
        finally:
            self._slider_updating = False

    def _update_slider_ui(self):
        """Refresh the slider panel UI (hi slider visibility + labels).
        Touches NO gate state — safe to call when entering histogram mode
        or switching the Threshold/Interval radio. The user has to drag a
        slider to commit a gate; that path runs _commit_slider_to_gate."""
        kind = self.slider_kind_var.get()
        if kind == 'interval':
            self.slider_hi.grid(row=2, column=0, columnspan=3,
                                sticky='ew', padx=(0, 6), pady=(2, 4))
            self.slider_hi_lbl.grid(row=2, column=3, sticky='e', pady=(2, 4))
        else:
            self.slider_hi.grid_remove()
            self.slider_hi_lbl.grid_remove()
        lo = float(self.slider_lo.get())
        hi = float(self.slider_hi.get())
        if kind == 'threshold':
            self.slider_lo_lbl.configure(text=self._slider_value_text(lo))
            self.slider_hi_lbl.configure(text='—')
        else:
            if lo > hi:
                lo, hi = hi, lo
            self.slider_lo_lbl.configure(
                text=f"lo {self._slider_value_text(lo)}")
            self.slider_hi_lbl.configure(
                text=f"hi {self._slider_value_text(hi)}")

    def _slider_value_text(self, v):
        """A slider position (the channel's stored coordinate, which is what
        the gate gets) as the intensity it stands for, written as the axis
        under it writes it. A logicle slider read '0.453' at an intensity of
        ~1,000, beside an axis ticked 100 / 10^3 / 10^4."""
        from .channel_transforms import is_unknown_spec
        from .gate_text import gate_value_text
        spec = self._display_transforms(self._active_sample).get(
            self._slider_channel)
        text = gate_value_text(v, spec)
        # Stored units, said so: no intensity can be given for it.
        return f"{text} stored" if is_unknown_spec(spec) else text

    def _commit_slider_to_gate(self, refresh_tree=True, checkpoint=True):
        """Build (or update) the 1D gate that matches the current slider
        state. Only the user-drag handlers and the explicit kind-switch
        path (when an existing gate would be silently mis-interpreted)
        should call this — entering histogram mode does NOT.

        ``refresh_tree=False`` skips the samples-and-gates tree rebuild. The
        drag handlers pass it because ``ttk.Scale(command=...)`` fires
        continuously (tens of times a second) and the rebuild is O(total tree
        rows) across ALL loaded samples — 8 ms at 20 samples x 30 gates. The
        tree is refreshed once on ``<ButtonRelease-1>`` instead (see
        ``_on_slider_release``), matching how the plot drag handlers defer to
        ``_on_release``. The gate itself still updates every tick, so the plot
        keeps tracking the slider."""
        self._update_slider_ui()
        ch = self._slider_channel
        if not ch:
            return
        kind = self.slider_kind_var.get()
        lo = float(self.slider_lo.get())
        hi = float(self.slider_hi.get())
        if kind == 'threshold':
            new_gate = {'kind': 'threshold', 'channel': ch, 'value': lo}
        else:
            if lo > hi:
                lo, hi = hi, lo
            new_gate = {'kind': 'interval', 'channel': ch, 'lo': lo, 'hi': hi}
        # _add_gate replaces the existing 1D gate on this (channel, parent).
        self._slider_gate_id = self._add_gate(new_gate, checkpoint=checkpoint)
        if refresh_tree:
            self._refresh_gate_list()
        self._redraw_only_gates()

    def _on_slider_release(self, *_):
        """End of a slider drag: rebuild the gate tree once, so its rows show
        the final value. Bound to <ButtonRelease-1> on both scales."""
        self._slider_dragging = False
        if self._slider_channel:
            self._refresh_gate_list()

    def _on_slider_kind_changed(self):
        """Threshold ↔ Interval radio toggle. Updates the slider UI; only
        re-commits to a gate if one already exists for this channel (so
        the user's intent of 'change kind of my gate' takes effect)."""
        self._slider_dragging = False
        self._update_slider_ui()
        if self._slider_gate_id and self._slider_gate_id in self._gates:
            self._commit_slider_to_gate()

    def _on_slider_lo(self, *_):
        if self._slider_updating:
            return
        # Fires continuously while dragging -> checkpoint once on the first
        # tick and defer the tree rebuild to _on_slider_release.
        first = not getattr(self, '_slider_dragging', False)
        self._slider_dragging = True
        self._commit_slider_to_gate(refresh_tree=False, checkpoint=first)
        if self._filters_to_gated():
            self._schedule_replot(150)

    def _on_slider_hi(self, *_):
        if self._slider_updating:
            return
        # Fires continuously while dragging -> checkpoint once on the first
        # tick and defer the tree rebuild to _on_slider_release.
        first = not getattr(self, '_slider_dragging', False)
        self._slider_dragging = True
        self._commit_slider_to_gate(refresh_tree=False, checkpoint=first)
        if self._filters_to_gated():
            self._schedule_replot(150)

    def _open_axis_dialog(self, axis_letter):
        """Open the AxisConfigDialog for the channel currently bound to
        the X or Y combo. Updates per-channel state + replots on OK."""
        combo = self.x_combo if axis_letter == 'x' else self.y_combo
        other_combo = self.y_combo if axis_letter == 'x' else self.x_combo
        ch = resolve_channel(combo.get())
        if not ch:
            self.status_var.set(
                f"Pick a {axis_letter.upper()} channel before configuring its axis.")
            return
        other = resolve_channel(other_combo.get())
        from .ui_axis_config import AxisConfigDialog
        AxisConfigDialog(
            self,
            channel=ch,
            scale=self._scale_of(ch),
            # The dialog speaks intensity; the range is kept in the channel's
            # stored units (logicle for fluorescence), see _set_axis_config.
            rng=self._range_intensity(ch, self._channel_range.get(ch)),
            show_link=bool(other and other != ch),
            intensity=self._channel_transform.get(ch, 'linear') != 'linear',
            on_apply=lambda s, r, linked: self._set_axis_config(
                ch, s, r, other_channel=(other if linked else None)))

    def _range_intensity(self, channel, rng, to_stored=False):
        """A display range of `channel` between its stored units (what
        ``_channel_range`` and the axes hold: logicle for fluorescence) and
        linear intensity (what the axis labels and the range dialog show).
        The dialog must not show and take stored units: a typed
        100 .. 100000 on a logicle channel would become limits far off the
        data."""
        tm = self._channel_transform.get(channel, 'linear')
        if rng is None or tm == 'linear':
            return rng
        from .channel_transforms import inverse_transform_values, transform_values
        fn = transform_values if to_stored else inverse_transform_values
        lo, hi = (float(v) for v in fn(np.asarray(rng, dtype=float), method=tm))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(f"{channel} ({tm}) has no axis position for "
                             f"{rng[0]:g} .. {rng[1]:g}")
        return (lo, hi)

    def _set_axis_config(self, channel, scale, rng, other_channel=None):
        """Persist a channel's scale + range (optionally mirrored to the other
        axis's channel when the dialog's Link X & Y is on) and replot. `rng`
        is in linear intensity, as the dialog shows it; each channel keeps
        it in its own stored units."""
        stored = {chn: self._range_intensity(chn, rng, to_stored=True)
                  for chn in (channel, other_channel) if chn}
        for chn, r in stored.items():
            self._channel_scale[chn] = scale
            if r is None:
                self._channel_range.pop(chn, None)
            else:
                self._channel_range[chn] = (float(r[0]), float(r[1]))
        self._schedule_replot(0)
