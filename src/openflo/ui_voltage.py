"""Voltage-titration dialog for the OpenFlo editor.

A thin Tk front-end over :class:`openflo.voltage.VoltageTitration`. The user
points it at a folder of FCS files (one per PMT voltage of the same control),
picks a channel, and runs the Stain-Index voltage walk. The SI-vs-voltage
curve is embedded as a matplotlib figure and the recommended plateau voltage
is shown as text; the figure can be exported (respecting the editor's dark
preference).

The analysis runs in a background thread so the UI never freezes; results are
marshalled back onto the Tk thread with ``self.after(0, ...)``.

Open it from the editor with::

    from .ui_voltage import VoltageDialog
    VoltageDialog(self)
"""
from __future__ import annotations

import glob
import os
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .async_task import run_async
from .ui_tips import auto_tip
from .voltage import VoltageTitration

_FCS_GLOB = ('*.fcs', '*.FCS')


def _find_fcs(folder):
    """Sorted, de-duplicated list of FCS paths directly under `folder`."""
    seen, out = set(), []
    for pat in _FCS_GLOB:
        for p in glob.glob(os.path.join(folder, pat)):
            key = os.path.normcase(os.path.abspath(p))
            if key not in seen:
                seen.add(key)
                out.append(p)
    out.sort()
    return out


class VoltageDialog(tk.Toplevel):
    """Folder-driven voltage-titration / Stain-Index dialog.

    Constructed empty: ``VoltageDialog(editor)``. The user picks a folder and
    channel inside the dialog, so construction never blocks on a file picker.
    """

    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.title('Voltage optimization')
        self.transient(editor)
        self.resizable(True, True)
        # Paint the window dark up-front (belt-and-braces with the option DB) so
        # there's no white flash before the first figure draw under a dark theme.
        try:
            from .theme import current_palette
            self.configure(bg=current_palette()['bg'])
        except Exception:  # noqa: BLE001 - dialog background colour is cosmetic
            pass

        self._folder = None
        self._paths = []
        self._result = None
        self._running = False
        self._canvas = None
        # Populated by _populate_channels; initialised here so _selected_channel
        # can never hit an AttributeError if it is reached before a folder is
        # picked, or after _populate_channels returns early on an unreadable FCS.
        self._chan_lookup = {}

        # What the main window's status bar said before this window wrote
        # to it, put back on close unless something else has written since.
        self._last_status = None
        try:
            self._status_before = self.editor.status_var.get()
        except (tk.TclError, AttributeError):   # opened without an editor
            self._status_before = None
        self.bind('<Destroy>', self._on_destroy, add='+')

        self._build_ui()
        self._set_status('Pick a folder of FCS files (a voltage-titration '
                         'series), then choose a channel.')

    # ── UI construction ───────────────────────────────────────────────────

    def _build_ui(self):
        outer = ttk.Frame(self, padding=8)
        outer.pack(fill='both', expand=True)

        # Folder row
        top = ttk.Frame(outer)
        top.pack(fill='x')
        _fb = ttk.Button(top, text='Folder…', command=self._pick_folder)
        _fb.pack(side='left')
        auto_tip(_fb,
                 "Folder holding the voltage-titration series: one FCS per "
                 "PMT voltage, same sample throughout. The voltage is read "
                 "from each file's metadata.")
        self._folder_var = tk.StringVar(value='(no folder chosen)')
        ttk.Label(top, textvariable=self._folder_var).pack(
            side='left', padx=6)

        # Channel row
        mid = ttk.Frame(outer)
        mid.pack(fill='x', pady=(6, 0))
        ttk.Label(mid, text='Channel:').pack(side='left')
        self._channel_var = tk.StringVar()
        self._channel_box = ttk.Combobox(
            mid, textvariable=self._channel_var, state='disabled', width=28)
        self._channel_box.pack(side='left', padx=6)
        auto_tip(self._channel_box,
                 "Detector to titrate. Each detector has its own "
                 "optimal voltage, so this is run one channel at a "
                 "time.")

        self._run_btn = ttk.Button(
            mid, text='Run', default='active', command=self._run, state='disabled')
        self._run_btn.pack(side='left', padx=(6, 0))
        auto_tip(self._run_btn,
                 "Compute the Stain Index at each voltage and plot "
                 "the curve. The optimum is where it plateaus -- "
                 "past that, more voltage adds spread without adding "
                 "separation.")

        # Figure
        self._fig = Figure(figsize=(7.0, 4.2), dpi=100)
        self._ax = self._fig.add_subplot(111)
        self._ax.set_xlabel('PMT voltage (V)')
        self._ax.set_ylabel('Stain Index')
        self._canvas = FigureCanvasTkAgg(self._fig, master=outer)
        self._canvas.get_tk_widget().pack(fill='both', expand=True, pady=6)
        self._maybe_theme()        # dark the initial empty plot under Midnight

        # Recommendation text
        self._rec_var = tk.StringVar(value='')
        # The lines below are packed at the bottom and ahead of the plot
        # (before=): whatever the packer reaches last is what a short window
        # hides, and that must not be the button row. Bottom-up: buttons,
        # status, recommendation.
        _plot = self._canvas.get_tk_widget()
        _rec = ttk.Label(outer, textvariable=self._rec_var,
                         wraplength=620, justify='left')

        # Local status line (mirrors editor status; works even when detached)
        self._status_var = tk.StringVar(value='')
        _status = ttk.Label(outer, textvariable=self._status_var,
                            style='Muted.TLabel', wraplength=620,
                            justify='left')

        # Buttons
        btns = ttk.Frame(outer)
        btns.pack(side='bottom', fill='x', pady=(6, 0), before=_plot)
        _status.pack(side='bottom', fill='x', pady=(4, 0), before=_plot)
        _rec.pack(side='bottom', fill='x', before=_plot)
        self._export_btn = ttk.Button(
            btns, text='Export…', command=self._export_figure, state='disabled')
        self._export_btn.pack(side='left')
        auto_tip(self._export_btn,
                 "Save the Stain Index against voltage plot as PNG, PDF, "
                 "SVG or TIFF, for the instrument-QC record.")
        ttk.Button(btns, text='Close', command=self.destroy).pack(side='right')

    # ── Status helpers ────────────────────────────────────────────────────

    def _set_status(self, msg):
        """Update both the dialog's own line and the editor's status bar."""
        try:
            self._status_var.set(msg)
        except tk.TclError:
            pass
        try:
            self.editor.status_var.set(msg)
            self._last_status = msg
        except (tk.TclError, AttributeError):   # opened without an editor
            pass

    def _on_destroy(self, event):
        """Closing (Close, the close box, the editor closing) gives the main
        status bar back what it said before, if this window wrote last."""
        if event.widget is not self or self._status_before is None:
            return
        try:
            if self.editor.status_var.get() == self._last_status:
                self.editor.status_var.set(self._status_before)
        except (tk.TclError, AttributeError):   # the editor is closing too
            pass

    # ── Folder / channel selection ────────────────────────────────────────

    def _pick_folder(self):
        folder = filedialog.askdirectory(
            parent=self, title='Choose a folder of titration FCS files')
        if not folder:
            return
        paths = _find_fcs(folder)
        if not paths:
            self._folder = None
            self._paths = []
            self._folder_var.set('(no FCS files found)')
            self._channel_box.configure(values=(), state='disabled')
            self._channel_var.set('')
            self._run_btn.configure(state='disabled')
            self._set_status(f'No .fcs files directly under {folder}.')
            return
        self._folder = folder
        self._paths = paths
        self._folder_var.set(f'{os.path.basename(folder) or folder} '
                             f'({len(paths)} FCS)')
        self._populate_channels(paths[0])

    def _populate_channels(self, first_path):
        """Read one FCS to list its channels (detector + antibody label)."""
        try:
            from .flow_sample import FlowSample
            sample = FlowSample(first_path)
        except Exception as exc:  # noqa: BLE001 - an unreadable file is reported in the status line and the channel picker is disabled
            self._channel_box.configure(values=(), state='disabled')
            self._channel_var.set('')
            self._run_btn.configure(state='disabled')
            self._set_status(f'Could not read {os.path.basename(first_path)}: '
                             f'{exc}')
            return
        names = list(getattr(sample, 'channel_names', []) or [])
        labels = getattr(sample, 'channel_labels', {}) or {}
        # Prefer the fluor channels at the top; fall back to all names.
        fluor = list(getattr(sample, 'fluor_channels', []) or [])
        ordered = fluor + [n for n in names if n not in fluor]
        display, self._chan_lookup = [], {}
        for n in ordered:
            lbl = labels.get(n, n)
            shown = f'{n}  ({lbl})' if lbl and lbl != n else n
            display.append(shown)
            self._chan_lookup[shown] = n
        if not display:
            self._channel_box.configure(values=(), state='disabled')
            self._run_btn.configure(state='disabled')
            self._set_status('That FCS exposes no channels to titrate.')
            return
        self._channel_box.configure(values=display, state='readonly')
        # Default to the first fluor channel.
        self._channel_var.set(display[0])
        self._run_btn.configure(state='normal')
        self._set_status('Channel ready — click Run.')

    def _selected_channel(self):
        shown = self._channel_var.get()
        return self._chan_lookup.get(shown, shown) if shown else None

    # ── Run analysis (background thread) ──────────────────────────────────

    def _run(self):
        if self._running:
            return
        if not self._paths:
            self._set_status('Pick a folder of FCS files first.')
            return
        channel = self._selected_channel()
        if not channel:
            self._set_status('Choose a channel first.')
            return

        self._running = True
        self._busy_held = False
        self._run_btn.configure(state='disabled')
        self._export_btn.configure(state='disabled')
        try:
            self.editor._begin_busy('Voltage titration…')
            self._busy_held = True
        except Exception:  # noqa: BLE001 - busy indicator is cosmetic
            pass
        if not getattr(self, '_destroy_busy_bound', False):
            self._destroy_busy_bound = True
            self.bind('<Destroy>', self._on_destroy_busy, add='+')

        paths = list(self._paths)
        run_async(self,
                  lambda: VoltageTitration.analyze(paths, channels=[channel]),
                  on_done=lambda result: self._on_done(result, channel),
                  on_error=self._on_fail,
                  on_finally=self._finish_busy)

    def _release_busy(self):
        """Decrement the editor's busy counter at most once per run."""
        if not getattr(self, '_busy_held', False):
            return
        self._busy_held = False
        try:
            self.editor._end_busy()
        except Exception:  # noqa: BLE001 - busy indicator is cosmetic
            pass

    def _on_destroy_busy(self, event):
        if event.widget is self:
            self._release_busy()

    def _finish_busy(self):
        self._running = False
        self._run_btn.configure(state='normal')
        self._release_busy()

    def _on_fail(self, exc):
        self._set_status(f'Voltage analysis failed: {exc}')

    def _on_done(self, result, channel):
        self._result = result
        order = (result or {}).get('order') or []
        if not order:
            self._rec_var.set('')
            self._set_status(f'Channel {channel!r} was not found in any FCS '
                             'in that folder.')
            return
        self._draw(result)
        self._export_btn.configure(state='normal')

        parts = []
        for ch in order:
            res = result['results'][ch]
            rec = res.get('recommended_voltage')
            n_pts = len([r for r in res['rows'] if r['voltage'] is not None])
            if rec is not None:
                parts.append(f'{ch}: recommended {rec:g} V '
                             f'(>= {result.get("frac", 0.95) * 100:.0f}% of '
                             f'max SI, {n_pts} voltage point(s))')
            else:
                parts.append(f'{ch}: no recommendation (no usable SI / '
                             'voltages — is $PnV present in the FCS?)')
        self._rec_var.set('\n'.join(parts))
        self._set_status('Voltage titration done.')

    def _draw(self, result):
        from .theme import plot_ink
        self._fig.clear()
        ax = self._fig.add_subplot(111)
        VoltageTitration.plot(result, ax=ax)
        if not ax.has_data():
            ax.set_xlabel('PMT voltage (V)')
            ax.set_ylabel('Stain Index')
            ax.text(0.5, 0.5, 'No voltage points to plot\n'
                    '($PnV missing from FCS metadata?)',
                    ha='center', va='center', color=plot_ink(self),
                    transform=ax.transAxes)
        self._ax = ax
        self._maybe_theme()
        self._fig.tight_layout()
        if self._canvas is not None:
            self._canvas.draw_idle()

    def _maybe_theme(self):
        """Apply the dark figure palette when pop-ups should be dark (the
        'Dark figures in pop-ups' toggle, or the Midnight theme), and match the
        Tk canvas widget background so no white margin shows around the plot."""
        try:
            from .theme import THEMES, match_dialog
            dark = match_dialog(self._fig, self)
            if self._canvas is not None:
                self._canvas.get_tk_widget().configure(
                    bg=(THEMES['midnight']['plot_bg'] if dark else 'white'),
                    highlightthickness=0)
        except Exception:  # noqa: BLE001 - dialog theming is cosmetic
            pass

    # ── Export ────────────────────────────────────────────────────────────

    def _export_figure(self):
        if self._result is None:
            self._set_status('Run an analysis before exporting.')
            return
        path = filedialog.asksaveasfilename(
            parent=self, title='Export Stain-Index plot',
            defaultextension='.png',
            filetypes=[('PNG image', '*.png'), ('PDF', '*.pdf'),
                       ('SVG', '*.svg'), ('TIFF', '*.tiff')])
        if not path:
            return
        try:
            from .theme import savefig_background
            savefig_background(self._fig, path)
        except Exception as exc:  # noqa: BLE001 - report any failure
            self._set_status(f'Export failed: {exc}')
            return
        self._set_status(f'Saved plot → {os.path.basename(path)}')
