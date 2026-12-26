"""Window chrome: docking, pop-out, titlebar theming, and DPI scaling.

Self-contained slice of ViewGateEditorWindow (see editor_base.EditorMixin).
"""
from __future__ import annotations

import sys
from tkinter import TclError

from .editor_base import EditorMixin
from .errors import note
from .prefs import write_pref
from .theme import (
    CHROME_NAMES,
    PLOT_BACKGROUND_NAMES,
    current_palette,
    ensure_fonts,
    theme_key,
    theme_parts,
)
from .ui_logic import windows_are_dark
from .ui_style import apply_theme


class ChromeMixin(EditorMixin):
    """Dock / pop-out the side and workspace panels, theme the title bar, and rescale chrome with the OS DPI / theme."""

    def _freeze_plot_redraw(self, _event=None):
        """While a pane sash is being dragged, suppress the matplotlib canvas's
        per-pixel re-raster (the source of the resize lag) by no-op'ing
        draw_idle. One real redraw happens on release (_thaw_plot_redraw)."""
        if getattr(self, '_plot_frozen', False):
            return
        try:
            self._plot_frozen = True
            self._saved_draw_idle = self.canvas.draw_idle
            self.canvas.draw_idle = lambda *a, **k: None
        except Exception:  # noqa: BLE001 - resize freeze is cosmetic
            self._plot_frozen = False

    def _thaw_plot_redraw(self, _event=None):
        """Sash released — restore the canvas and do a single clean replot at
        the final size (correct margins/layout)."""
        if not getattr(self, '_plot_frozen', False):
            return
        self._plot_frozen = False
        try:
            self.canvas.draw_idle = self._saved_draw_idle
        except Exception:  # noqa: BLE001 - canvas may already be torn down
            pass
        self._schedule_replot(0)

    def _on_chrome_configure(self, event):
        """Debounced reaction to the main window resizing — rescale the ttk
        control font so the control rows fit smaller screens."""
        if event.widget is not self:
            return
        try:
            if self._chrome_resize_after:
                self.after_cancel(self._chrome_resize_after)
            self._chrome_resize_after = self.after(150, self._apply_chrome_scale)
        except TclError:
            pass

    def _apply_chrome_scale(self, force=False):
        """Pick a ttk control-font size from the window width (stepped, so the
        layout doesn't churn) and apply it to the base ttk style. The plot,
        data and pop-up figures are unaffected — this is chrome only."""
        self._chrome_resize_after = None
        try:
            w = self.winfo_width()
            if w <= 1:
                return
            from .prefs import text_size_points
            from .theme import chrome_font_size
            extra = text_size_points()
            size = chrome_font_size(w, extra)
            if not force and size == self._chrome_font_size:
                return
            self._chrome_font_size = size
            import tkinter.font as tkfont
            from tkinter import ttk
            fams = set(tkfont.families(self))
            fam = 'Segoe UI' if 'Segoe UI' in fams else 'TkDefaultFont'
            st = ttk.Style(self)
            st.configure('.', font=(fam, size))
            st.configure('Treeview.Heading', font=(fam, size, 'bold'))
            # Tree rows grow with the text, so a larger size is not clipped.
            line = tkfont.Font(root=self, family=fam, size=size).metrics(
                'linespace')
            st.configure('Treeview', rowheight=max(26, int(line) + 8))
            # The named fonts the windows use follow the chrome too.
            ensure_fonts(self, size)
            # Menus, text panes and lists use Tk's own named fonts: they
            # take the Text size preference's extra points.
            self._apply_text_size_to_tk_fonts(extra)
        except Exception:  # noqa: BLE001 - chrome font scaling is cosmetic
            pass

    _TK_TEXT_FONTS = ('TkDefaultFont', 'TkTextFont', 'TkMenuFont',
                      'TkHeadingFont', 'TkFixedFont')

    def _apply_text_size_to_tk_fonts(self, extra):
        """Set Tk's named fonts (menus, Text, Listbox, Entry) to their
        size when first seen plus ``extra`` points, so the Text size
        preference reaches widgets the ttk style does not. The first sizes
        are remembered, so Default puts them back."""
        import tkinter.font as tkfont
        base = getattr(self, '_tk_font_base', None)
        if base is None:
            base = self._tk_font_base = {}
        for name in self._TK_TEXT_FONTS:
            try:
                font = tkfont.nametofont(name, root=self)
            except TclError:
                continue
            if name not in base:
                base[name] = int(font.cget('size'))
            size = base[name]
            # Tk sizes are points when positive, pixels when negative; grow
            # either away from zero.
            font.configure(size=size + extra if size >= 0 else size - extra)

    def _ensure_workspace_panel(self):
        """Build the Pipeline Workspace panel into its host on first reveal.
        Deferred from __init__ because it costs tens of milliseconds to
        construct — 36 ms measured 2026-09-10 on an empty editor, more once a
        session has samples — so a session that never opens the workspace
        doesn't pay it at startup. The same figure is in gui.py; update both.
        Idempotent.
        """
        if getattr(self, '_workspace_panel', None) is not None:
            return self._workspace_panel
        from .workspace import WorkspacePanel
        self._workspace_panel = WorkspacePanel(self._ws_host, editor=self,
                                               on_before_change=self._checkpoint)
        self._workspace_panel.pack(fill='both', expand=True)
        return self._workspace_panel

    def _workspace_open(self):
        """True if there's a live drop target: the docked pane is shown, or a
        workspace tab has been popped out into its own window."""
        panel = getattr(self, '_workspace_panel', None)
        if panel is None:
            return False
        try:
            return bool(getattr(self, '_workspace_shown', False)) or panel.popped_count() > 0
        except Exception:  # noqa: BLE001 - panel may be mid-teardown; treated as no drop target
            return False

    def _theme_tree_tags(self, pal=None):
        """Recolour the theme-dependent gate-tree tags from the palette."""
        pal = pal or current_palette()
        for tag in ('off', 'loading', 'subgroup_row'):
            try:
                self.gate_tv.tag_configure(tag, foreground=pal['muted'])
            except TclError:
                pass
        try:
            self.gate_tv.tag_configure('drop_target',
                                       background=pal['highlight'],
                                       foreground=pal['highlight_fg'])
            self.gate_tv.tag_configure('pending_move',
                                       foreground=pal['accent'])
            self._log_text.configure(background=pal['console_bg'],
                                     foreground=pal['console_fg'],
                                     insertbackground=pal['console_fg'])
        except TclError:  # theme colours are cosmetic; widgets may be gone
            pass

    def _retheme_open_tk(self, pal):
        """After a live theme switch, recolour raw-tk widgets in this window and
        every already-open child window. The Tk option DB only themes widgets at
        *creation*, so open dialogs would otherwise keep their old backgrounds
        (ttk widgets restyle live on their own). Only greyscale/default backgrounds
        are touched, so intentional colours (gate swatches, etc.) are left alone."""
        log = getattr(self, '_log_text', None)

        def walk(w):
            try:
                cls = w.winfo_class()
                if cls == 'Menu':
                    w.configure(bg=pal['panel'], fg=pal['fg'],
                                activebackground=pal['accent'],
                                activeforeground=pal['accfg'],
                                disabledforeground=pal['muted'],
                                bd=0, relief='flat', activeborderwidth=0)
                elif cls == 'TCombobox':
                    pop = f'{w}.popdown'
                    lb = f'{pop}.f.l'
                    if int(w.tk.call('winfo', 'exists', lb)):
                        for frame in (pop, f'{pop}.f'):
                            if int(w.tk.call('winfo', 'exists', frame)):
                                try:
                                    w.tk.call(frame, 'configure',
                                              '-background', pal['panel'])
                                except Exception:  # noqa: BLE001 - ttk frame uses style, raw tk frame uses -background
                                    pass
                        w.tk.call(lb, 'configure',
                                  '-background', pal['panel'],
                                  '-foreground', pal['fg'],
                                  '-selectbackground', pal['accent'],
                                  '-selectforeground', pal['accfg'])
                else:
                    bg = w.cget('background')            # ttk widgets raise → skipped
                    if bg and w is not log:              # the log has its own colours
                        r, g, b = w.winfo_rgb(bg)        # 0..65535
                        spread = (max(r, g, b) - min(r, g, b)) / 65535.0
                        if spread < 0.06:                # a default grey/white, not a swatch
                            if cls == 'Text':
                                w.configure(bg=pal['panel'], fg=pal['fg'],
                                            insertbackground=pal['fg'],
                                            selectbackground=pal['accent'],
                                            selectforeground=pal['accfg'])
                            elif cls == 'Listbox':
                                w.configure(bg=pal['panel'], fg=pal['fg'],
                                            selectbackground=pal['accent'],
                                            selectforeground=pal['accfg'])
                            elif cls in ('Frame', 'Toplevel', 'Labelframe', 'Canvas'):
                                w.configure(bg=pal['bg'])
            except Exception:  # noqa: BLE001 - recolouring a stray raw-tk widget is cosmetic
                pass
            for c in getattr(w, 'winfo_children', list)():
                walk(c)
        try:
            for top in self._root().winfo_children():
                walk(top)
        except TclError:  # recolouring raw-tk widgets is cosmetic; windows may be gone
            pass

    def _set_theme(self):
        """View → Theme: switch the chrome palette live, persist the choice,
        and recolour the bits Tk doesn't restyle on its own. The plot stays
        white under Light/Dark; 'Midnight' darkens the plot too (_replot →
        _apply_plot_theme)."""
        mode = self._theme_var.get()
        chrome, plot = theme_parts(mode)
        for var, val in ((self._chrome_var, chrome),
                         (self._plot_bg_var, plot)):
            if var is not None and var.get() != val:
                var.set(val)
        pal = apply_theme(self, mode)
        write_pref('theme', mode)
        try:
            self.configure(bg=pal['bg'])  # type: ignore[call-arg]
            self._left_host.configure(bg=pal['bg'])
            self._ws_host.configure(bg=pal['bg'])
            self.canvas.get_tk_widget().configure(bg=pal['bg'])
        except Exception:  # noqa: BLE001 - recolouring the main window is cosmetic
            pass
        self._theme_tree_tags(pal)
        self._theme_menubar(pal)
        self._retheme_open_tk(pal)      # recolour raw-tk widgets in open dialogs
        self._apply_titlebar_theme()
        self._refresh_gate_list()       # re-tags sample/subgroup fg from palette
        self._apply_chrome_scale(force=True)   # apply_theme reset the base font
        self._schedule_replot(0)
        self.status_var.set(
            f"{CHROME_NAMES[chrome]} windows with a "
            f"{PLOT_BACKGROUND_NAMES[plot].lower()} plot background.")

    def _show_saved(self, path, text):
        """Say in the status bar that ``path`` was written, with an Open
        folder button that stays until the status says something else
        (ui_notice.report_saved)."""
        from . import ui_notice
        self._saved_path = path
        self._saved_text = text
        self.status_var.set(text)
        btn = getattr(self, '_saved_folder_btn', None)
        if btn is None:
            return
        btn.configure(command=lambda p=path: ui_notice.open_folder(p))
        btn.pack(side='left', padx=(8, 0))
        if getattr(self, '_saved_trace', None) is None:
            def _hide(*_a):
                if self.status_var.get() != getattr(self, '_saved_text', None):
                    try:
                        btn.pack_forget()
                    except TclError:
                        pass
            self._saved_trace = self.status_var.trace_add('write', _hide)

    def _set_theme_parts(self):
        """View, Theme or Plot background: the two choices name one theme
        (theme.theme_key), applied as Preferences would."""
        self._theme_var.set(theme_key(self._chrome_var.get(),
                                      self._plot_bg_var.get()))
        self._set_theme()

    def _toggle_left_popout(self):
        """Pop the Samples & Gates panel out into its own window (or re-dock
        it). Uses Tk 'wm manage' on the panel's tk.Frame host — the live tree
        and all its bindings move with the window, no rebuild needed."""
        host = self._left_host
        if self._left_popped:
            self._redock_left()
            return
        try:
            w = max(host.winfo_width(), 320)
            h = max(host.winfo_height(), 520)
            self._main_paned.forget(host)
            self.tk.call('wm', 'manage', host)
            self.tk.call('wm', 'title', host, 'OpenFlo — Samples & Gates')
            self.tk.call('wm', 'geometry', host, f'{w}x{h}')
            self.tk.call('wm', 'protocol', host, 'WM_DELETE_WINDOW',
                         self.register(self._redock_left))
            self._left_popped = True
            self._left_popbtn.configure(text="Dock")
            # Reveal the "On top" toggle (only meaningful while floating) and
            # apply its current state to the new window.
            try:
                self._left_ontop_cb.pack(side='left', padx=(4, 0),
                                         after=self._left_popbtn)
            except TclError:
                pass
            self._set_ontop(host, self._left_ontop_var.get())
            self.after(60, lambda: self._apply_titlebar_to(host))
        except Exception as exc:  # noqa: BLE001 - any failure is rolled back and reported by _popout_failed
            self._popout_failed("Samples & Gates panel", exc,
                                '_left_popped', self._redock_left)

    def _redock_left(self):
        """Re-embed the popped-out Samples & Gates panel as the first pane."""
        if not self._left_popped:
            return
        host = self._left_host
        try:
            self._left_ontop_cb.pack_forget()   # hide while docked
        except TclError:
            pass
        try:
            self.tk.call('wm', 'forget', host)
        except TclError:
            pass
        try:
            self._main_paned.insert(0, host, weight=0)
        except Exception:  # noqa: BLE001 - if insert is refused, fall back to appending the pane
            self._main_paned.add(host, weight=0)
        self._left_popped = False
        try:
            self._left_popbtn.configure(text="Pop out")
        except TclError:
            pass

    def _set_ontop(self, host, on):
        """Set/clear always-on-top on a wm-managed panel host. Best-effort."""
        try:
            self.tk.call('wm', 'attributes', host, '-topmost',
                         1 if on else 0)
        except TclError:
            pass

    def _apply_left_ontop(self):
        if getattr(self, '_left_popped', False):
            self._set_ontop(self._left_host, self._left_ontop_var.get())

    def _show_or_raise(self, key, factory):
        """Open a tool window as a singleton: if one is already open, raise it
        to the front (deiconify + lift + focus) instead of spawning a duplicate.
        ``factory()`` builds and returns the Toplevel. A window that's been
        closed (destroyed) fails the winfo_exists check, so a fresh one opens."""
        reg = self.__dict__.setdefault('_tool_windows', {})
        win = reg.get(key)
        if win is not None:
            try:
                if win.winfo_exists():
                    win.deiconify()
                    win.lift()
                    win.focus_force()
                    return win
            except TclError:
                pass
        win = factory()
        reg[key] = win
        # Release the registry slot when the window closes, so a destroyed
        # Toplevel (with its Figure / cached DataFrame) is freed immediately
        # instead of being retained until the tool is reopened. Guard on
        # e.widget is win (the <Destroy> event bubbles from child widgets too)
        # and reg.get(key) is win (don't evict a newer window's slot).
        try:
            win.bind('<Destroy>', lambda e, k=key, w=win: (
                reg.pop(k, None) if (e.widget is w and reg.get(k) is w)
                else None), add='+')
        except TclError:
            pass
        return win

    def _toggle_workspace_popout(self):
        """Pop the WHOLE Pipeline Workspace (its bar + view) out into its own
        window, or re-dock it. Driven by the workspace's Pop out / Dock button,
        which floats with the window so it can re-dock from there."""
        host = getattr(self, '_ws_host', None)
        if host is None:
            return
        if getattr(self, '_ws_popped', False):
            self._redock_workspace()
            return
        if not getattr(self, '_workspace_shown', False):
            self._open_pipeline_workspace()      # must be a pane before popping
        try:
            self.update_idletasks()
            w = max(host.winfo_width(), 380)
            h = max(host.winfo_height(), 600)
            self._editor_paned.forget(host)
            self._workspace_shown = False
            self.tk.call('wm', 'manage', host)
            self.tk.call('wm', 'title', host, 'Pipeline workspace — OpenFlo')
            self.tk.call('wm', 'geometry', host, f'{w}x{h}')
            self.tk.call('wm', 'protocol', host, 'WM_DELETE_WINDOW',
                         self.register(self._redock_workspace))
            self._ws_popped = True
            self._set_ws_popbtn("Dock")
            self._show_ws_ontop_cb(True)
            panel = getattr(self, '_workspace_panel', None)
            if panel is not None and hasattr(panel, '_ontop_var'):
                self._set_ontop(host, panel._ontop_var.get())
            self.after(60, lambda: self._apply_titlebar_to(host))
        except Exception as exc:  # noqa: BLE001 - any failure is rolled back and reported by _popout_failed
            self._popout_failed("Pipeline workspace", exc,
                                '_ws_popped', self._redock_workspace)

    def _popout_failed(self, what, exc, flag, redock):
        """A pop-out stopped part way: the panel may already be out of the
        main window and half turned into a window of its own. Put it back
        with the normal re-dock (which tolerates every step being undone or
        not) and say so in the status bar, so the panel never ends up hidden
        with only a console print."""
        note(f"pop-out: {what}", exc)
        setattr(self, flag, True)           # let the re-dock run its steps
        try:
            redock()
        except Exception as again:  # noqa: BLE001 - reported just below
            note(f"pop-out: re-docking {what} failed", again)
            self.status_var.set(
                f"Couldn't pop out the {what} ({exc}), and putting it back "
                f"failed too. Use View > Dock all panels to recover it.")
            return
        self.status_var.set(
            f"Couldn't pop out the {what} ({exc}). It stays docked in the "
            f"main window.")

    def _redock_workspace(self):
        if not getattr(self, '_ws_popped', False):
            return
        host = self._ws_host
        self._show_ws_ontop_cb(False)
        try:
            self.tk.call('wm', 'forget', host)
        except TclError:
            pass
        try:
            self._editor_paned.add(host, weight=3)
        except TclError:
            pass
        self._ws_popped = False
        self._workspace_shown = True
        self._set_ws_popbtn("Pop out")

    def _apply_ws_ontop(self, on):
        """Called by the workspace panel's On-top toggle while it's floating."""
        if getattr(self, '_ws_popped', False):
            self._set_ontop(self._ws_host, on)

    def _show_ws_ontop_cb(self, show):
        """Show/hide the workspace's On-top toggle (only while popped out)."""
        panel = getattr(self, '_workspace_panel', None)
        cb = getattr(panel, '_ontop_cb', None)
        btn = getattr(panel, '_popbtn', None)
        if cb is None:
            return
        try:
            if show:
                if btn is not None:
                    cb.pack(side='left', padx=(4, 0), after=btn)
                else:
                    cb.pack(side='left', padx=(4, 0))
            else:
                cb.pack_forget()
        except TclError:
            pass

    def _close_workspace(self):
        """Hide the Pipeline Workspace (re-docking it first if it's floated).
        Driven by the workspace's own ✕ Close button as well as the View menu."""
        if getattr(self, '_ws_popped', False):
            self._redock_workspace()
        if getattr(self, '_workspace_shown', False):
            self._open_pipeline_workspace()   # shown → toggles to hidden

    def _dock_all_panels(self):
        """Re-dock any floated panels (Samples & Gates, Pipeline Workspace)
        back into the main window — recovers a pop-out window that got buried
        behind other apps or moved off-screen. Also raises the main window."""
        n = 0
        if getattr(self, '_left_popped', False):
            self._redock_left()
            n += 1
        if getattr(self, '_ws_popped', False):
            self._redock_workspace()
            n += 1
        try:
            self.deiconify()
            self.lift()
            self.focus_force()
        except TclError:
            pass
        self.status_var.set(f"Docked {n} panel(s) back into the main window."
                            if n else "No floated panels to dock.")

    def _set_ws_popbtn(self, text):
        btn = getattr(getattr(self, '_workspace_panel', None), '_popbtn', None)
        if btn is not None:
            try:
                btn.configure(text=text)
            except TclError:
                pass

    def _apply_titlebar_to(self, win, nudge=False, size=None):
        """Match a window's native title bar (the OS caption) to the theme.
        Windows-only via the DWM immersive-dark-mode attribute; best-effort and
        a no-op elsewhere. Used for the editor AND every child dialog.
        ``size``: the window's (width, height) for the repaint nudge, when
        known better than ``winfo_width/height`` (just after a resize)."""
        if sys.platform != 'win32':
            return
        try:
            import ctypes
            is_dark = windows_are_dark(self._theme_var.get())
            dark = ctypes.c_int(1 if is_dark else 0)
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
            dwm = ctypes.windll.dwmapi
            for attr in (20, 19):        # 20 = Win10 1903+, 19 = older builds
                try:
                    dwm.DwmSetWindowAttribute(
                        hwnd, attr, ctypes.byref(dark), ctypes.sizeof(dark))
                except Exception:  # noqa: BLE001 - title-bar dark mode is cosmetic
                    pass
            # Force a NEUTRAL caption colour so the active title bar isn't
            # tinted with the system accent (blue). DWMWA_CAPTION_COLOR (35) is
            # Windows 11 22000+; on Windows 10 this silently no-ops (there the
            # active-caption accent is a global personalisation setting).
            pal = current_palette()
            if is_dark:
                hx = pal['panel'].lstrip('#')
                r, g, b = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
                cap = ctypes.c_int((b << 16) | (g << 8) | r)   # COLORREF 0x00BBGGRR
            else:
                cap = ctypes.c_int(-1)        # DWMWA_COLOR_DEFAULT (system)
            try:
                dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(cap),
                                          ctypes.sizeof(cap))
            except Exception:  # noqa: BLE001 - title-bar colour is cosmetic
                pass
            if nudge:
                # Nudge a 1px resize so the caption repaints immediately.
                w, h = size or (win.winfo_width(), win.winfo_height())
                if w > 1 and h > 1:
                    win.geometry(f'{w + 1}x{h}')
                    win.update_idletasks()
                    win.geometry(f'{w}x{h}')
        except Exception:  # noqa: BLE001 - title-bar repaint nudge is cosmetic
            pass

    def _apply_titlebar_theme(self):
        self._apply_titlebar_to(self, nudge=True)

    def _on_toplevel_mapped(self, event):
        """As any child dialog opens (bound on the Toplevel class): give it the
        common dialog behaviour (``standardise_dialog``), size it to
        show all its controls, centre it on this window and keep it on screen
        (``tool_window.fit_window``), then dark-theme its title bar. The title
        bar is deferred slightly so the OS window frame exists when the DWM
        attribute is set. The editor itself is handled at startup."""
        w = getattr(event, 'widget', None)
        if w is None or w is self:
            return
        try:
            if str(w.winfo_class()) != 'Toplevel':   # ignore child-widget maps
                return
        except TclError:
            return
        try:
            if w.wm_overrideredirect():           # a tooltip, not a window
                return
        except TclError:
            return
        # Once per window: the first map is the open; later maps are a
        # restore from minimised, where the user's size and place stand.
        if not getattr(w, '_openflo_fitted', False):
            try:
                w._openflo_fitted = True
            except Exception:  # noqa: BLE001 - fit marker is best-effort
                pass
            from .tool_window import fit_window, keep_on_screen, standardise_dialog
            # Attached to its opener, Escape closes, Return runs its main
            # action: the same in every window (tool_window).
            standardise_dialog(w)

            def _open(win=w):
                fit = fit_window(win, anchor=self,
                                 center=self._spawn_corner.get() == 'off')
                # The title bar's repaint nudge resizes by a pixel and back.
                # Give it the fitted size: on Windows winfo_width/height
                # still report the size from before the fit for a while,
                # and the nudge would put the window back to that, hiding
                # the controls the fit had made room for.
                size = fit[:2] if fit else None
                self.after(30, lambda: self._apply_titlebar_to(
                    win, nudge=True, size=size))
                # A busy Windows can still apply the place it first chose
                # after the fit; put the window back on the screen.
                self.after(200, lambda: keep_on_screen(win))
            # After the pending geometry work of the map itself, which
            # otherwise put the window back where the system first placed it.
            w.after_idle(_open)
        else:
            self.after(30, lambda win=w: self._apply_titlebar_to(
                win, nudge=True))
        self.after(40, lambda win=w: self._place_child(win))

    def _place_child(self, win):
        """If View → New windows open at is set, move a freshly-opened child
        dialog to the chosen corner of the main window."""
        corner = self._spawn_corner.get()
        if corner == 'off':
            return
        try:
            win.update_idletasks()
            ox, oy = self.winfo_rootx(), self.winfo_rooty()
            ow, oh = self.winfo_width(), self.winfo_height()
            ww = win.winfo_width()
            margin = 24
            y = oy + margin
            if corner == 'top-right':
                x = ox + ow - ww - margin
            else:                                # top-left
                x = ox + margin
            # Kept on screen when on the primary monitor: a wide window at
            # top-right of a main window near the edge would otherwise open
            # partly off it. Do not pull windows on a secondary monitor back
            # onto monitor 1.
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            if ox < sw and ox + max(1, ow) > 0 and oy < sh and oy + max(1, oh) > 0:
                x = min(max(0, x), max(0, sw - ww))
                y = max(0, y)
            win.geometry(f"+{x}+{y}")
        except Exception:  # noqa: BLE001 - placing a new window is cosmetic
            pass
