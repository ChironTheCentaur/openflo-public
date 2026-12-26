"""Window menubar construction + theming — editor mixin.

Self-contained slice of ViewGateEditorWindow (see editor_base.EditorMixin).
"""
from __future__ import annotations

import tkinter as tk

from .editor_base import EditorMixin
from .editor_load import WATCH_FOLDER_LABELS
from .errors import note
from .prefs import write_pref
from .theme import current_palette
from .ui_logic import accel


class MenuMixin(EditorMixin):
    """Builds the File/Edit/View/Analyze/Tools/Help menubar and re-themes it."""

    def _theme_menubar(self, pal=None):
        """Colour the tk.Menubutton menubar and its dropdown tk.Menu widgets
        from the palette (tk widgets don't follow ttk styles)."""
        pal = pal or current_palette()

        def _recolor_menu(menu):
            try:
                menu.configure(bg=pal['panel'], fg=pal['fg'],
                               activebackground=pal['accent'],
                               activeforeground=pal['accfg'],
                               disabledforeground=pal['muted'],
                               bd=0, relief='flat', activeborderwidth=0)
            except tk.TclError:
                return
            for child in menu.winfo_children():
                if child.winfo_class() == 'Menu':
                    _recolor_menu(child)

        for btn in getattr(self, '_menubar_buttons', []):
            try:
                btn.configure(bg=pal['bg'], fg=pal['fg'],
                              activebackground=pal['active'],
                              activeforeground=pal['fg'])
                for child in btn.winfo_children():
                    if child.winfo_class() == 'Menu':
                        _recolor_menu(child)
            except tk.TclError:
                pass

    def _build_menubar(self):
        """Window menubar: File / Edit / View / Analyze / Tools / Help. Every
        item calls an existing handler; built once at the end of __init__ so it
        can bind the Display/log vars. Best-effort — a failure leaves the
        toolbar + side panel fully functional.

        One try around every step: a menu that fails part-way leaves the
        later menus unbuilt, nothing flattened or themed, and one note."""
        try:
            btns = self._build_menubar_buttons()
            filem, recentm, exportm = self._build_file_menu(btns)
            editm, popm, gatesm = self._build_edit_menu(btns)
            (viewm, dispm, cmapm, grpm, cornm, thememenu,
             plotbgm) = self._build_view_menu(btns)
            anam = self._build_analyze_menu(btns)
            toolm, tool_subs, tmplm = self._build_tools_menu(btns)
            helpm = self._build_help_menu(btns)

            # Flatten the dropdown borders directly (belt-and-suspenders over
            # the option DB). Any hairline that survives is the OS popup frame,
            # which Tk can't recolour on Windows.
            for _m in (filem, recentm, exportm, editm, popm, gatesm, viewm,
                       dispm, cmapm, grpm, cornm, thememenu, plotbgm, anam,
                       toolm, *tool_subs, tmplm, helpm):
                try:
                    _m.configure(bd=0, relief='flat', activeborderwidth=0)
                    # Per-entry help in the status bar as you navigate.
                    _m.bind('<<MenuSelect>>', self._on_menu_select, add='+')
                    _m.bind('<Unmap>', self._on_menu_unmap, add='+')
                except tk.TclError:
                    pass

            self._theme_menubar(current_palette())
        except Exception as exc:  # noqa: BLE001 - noted; a menubar build failure must not stop the editor opening
            note("menu bar not fully built", exc)

    def _build_menubar_buttons(self):
        """The six menubar buttons, packed left to right with their hover
        tips and kept in ``self._menubar_buttons``; returns them by label."""
        # tk.Menubutton requires its dropdown menu to be a CHILD of the
        # button (ttk.Menubutton is lenient; tk.Menubutton is not), so the
        # buttons are created first and each menu is parented to its button.
        labels = ("File", "Edit", "View", "Analyze", "Tools", "Help")
        _menu_tips = {
            "File": "Add samples, open and save sessions, and every export: "
                    "FlowJo, Gating-ML, images, FCS and reports.",
            "Edit": "Undo and redo, find, delete or copy gates, populations, "
                    "singlet, FMO and auto-clean gates, preferences.",
            "View": "Display mode, zoom, log and console, hover tips, "
                    "theme and plot background, dock all panels.",
            "Analyze": "Statistics, frequencies, expression, sample QC; "
                       "clustering, cell cycle, trajectory, annotation, "
                       "SOM tree.",
            "Tools": "Compensation, transforms, calibration and batch-norm; "
                     "figures; utilities; templates.",
            "Help": "Documentation, shortcuts, diagnostics, reporting a "
                    "problem and About OpenFlo.",
        }
        self._menubar_buttons = []
        btns = {}
        for _label in labels:
            _btn = tk.Menubutton(self._menubar_frame, text=_label,
                                 relief='flat', bd=0, padx=9, pady=2)
            _btn.pack(side='left')
            self._menubar_buttons.append(_btn)
            btns[_label] = _btn
            self._tip(_btn, _menu_tips.get(_label, ''))
        return btns

    def _build_file_menu(self, btns):
        """File menu on ``btns["File"]``: samples, sessions, the Export
        submenu, Quit or Close. Returns the menu, Open recent and Export."""
        filem = tk.Menu(btns["File"], tearoff=0)
        filem.add_command(label="Add FCS…", command=self._add_samples,
                          accelerator=accel("Ctrl+Shift+A"))
        filem.add_command(label="Load CSV…",
                          command=self._load_processed_data)
        filem.add_command(label="Load example dataset",
                          command=self._load_example_data)
        filem.add_command(label="Generate dataset…",
                          command=self._open_synthetic_dialog)
        filem.add_command(label="Quick preview…",
                          command=self._open_quick_preview)
        filem.add_command(label="Concatenate samples…",
                          command=self._open_concatenate)
        filem.add_separator()
        filem.add_command(label="New window", command=self._open_new_window,
                          accelerator=accel("Ctrl+N"))
        filem.add_command(label="Open session…", command=self._load_session,
                          accelerator=accel("Ctrl+O"))
        recentm = tk.Menu(filem, tearoff=0)
        recentm.configure(postcommand=lambda m=recentm:
                          self._fill_recent_menu(m))
        self._fill_recent_menu(recentm)
        filem.add_cascade(label="Open recent", menu=recentm)
        filem.add_command(label="Save session", command=self._save_session,
                          accelerator=accel("Ctrl+S"))
        filem.add_command(label="Save session as…",
                          command=self._save_session_as)
        filem.add_command(label="Close session",
                          command=self._close_session)
        filem.add_command(label="Export project archive…",
                          command=self._export_project_archive)
        filem.add_command(label="Expand project archive…",
                          command=self._expand_project_archive)
        filem.add_command(label="Nearby send…",
                          command=self._open_nearby_send)
        filem.add_command(label="Upgrade saved session…",
                          command=self._upgrade_session_file)
        filem.add_command(label="Compare with saved session…",
                          command=self._compare_saved_session)
        filem.add_separator()
        # Every export in one submenu; copying the plot stays in sight.
        exportm = tk.Menu(filem, tearoff=0)
        exportm.add_command(label="FlowJo workspace…",
                            command=self._export_flowjo_wsp,
                            accelerator=accel("Ctrl+E"))
        # On by default: the workspace and its FCS files in one folder,
        # which then opens in FlowJo on any computer. Persisted.
        from .editor_export import WSP_COPY_FCS_PREF, wsp_copy_fcs_enabled
        self._wsp_copy_fcs_var = tk.BooleanVar(value=wsp_copy_fcs_enabled())
        exportm.add_checkbutton(
            label="Copy FCS files with FlowJo workspace",
            variable=self._wsp_copy_fcs_var,
            command=lambda: write_pref(
                WSP_COPY_FCS_PREF, bool(self._wsp_copy_fcs_var.get())))
        exportm.add_command(label="Gating-ML 2.0 gates…",
                            command=self._export_gatingml)
        exportm.add_command(label="Gate list (CSV)…",
                            command=self._export_gate_list)
        exportm.add_command(label="Plot image…",
                            command=self._save_plot_image,
                            accelerator=accel("Ctrl+Shift+S"))
        exportm.add_command(label="Populations (FCS)…",
                            command=self._export_populations_fcs)
        exportm.add_command(label="Populations, all samples (FCS)…",
                            command=self._export_populations_fcs_all)
        exportm.add_command(label="Analysis report (HTML)…",
                            command=self._export_report)
        filem.add_cascade(label="Export", menu=exportm)
        filem.add_command(label="Copy plot to clipboard",
                          command=self._copy_plot_image)
        filem.add_separator()
        # The main window's Close ends OpenFlo, so it says so.
        if self._primary:
            filem.add_command(label="Quit OpenFlo", command=self._on_close,
                              accelerator=accel("Ctrl+Q"))
        else:
            filem.add_command(label="Close window", command=self._on_close,
                              accelerator=accel("Ctrl+W"))
        btns["File"]['menu'] = filem
        return filem, recentm, exportm

    def _build_edit_menu(self, btns):
        """Edit menu on ``btns["Edit"]``: undo, find, gate actions, the
        Populations and Gates submenus, Preferences. Returns the menu and
        those two submenus."""
        editm = tk.Menu(btns["Edit"], tearoff=0)
        editm.add_command(label="Undo", command=self._undo,
                          accelerator=accel("Ctrl+Z"))
        editm.add_command(label="Redo", command=self._redo,
                          accelerator=accel("Ctrl+Y"))
        editm.add_separator()
        editm.add_command(label="Find sample or gate",
                          command=self._focus_find,
                          accelerator=accel("Ctrl+F"))
        editm.add_separator()
        editm.add_command(label="Delete gate",
                          command=self._clear_selected_gate,
                          accelerator="Delete")
        editm.add_command(label="Delete all gates", command=self._clear_all)
        editm.add_command(label="Copy gates to…",
                          command=self._open_copy_gates_dialog)
        editm.add_command(label="Group samples…",
                          command=self._open_group_samples)
        popm = tk.Menu(editm, tearoff=0)
        popm.configure(postcommand=lambda m=popm:
                       self._fill_populations_menu(m))
        editm.add_cascade(label="Populations", menu=popm)
        editm.add_separator()
        # Making and adjusting gates, in one submenu.
        gatesm = tk.Menu(editm, tearoff=0)
        for lbl, cmd in (
                ("Add singlet gate", self._add_singlet_gate),
                ("FMO gating…", self._open_fmo_gating),
                ("Auto-clean gate", self._create_autoclean_gate),
                ("Create boolean gate…", self._open_boolean_dialog),
                ("Combination gates…", self._open_combination_dialog),
                ("Edit gate coordinates…", self._edit_gate_coordinates),
                ("Re-place gate on each sample…",
                 self._refit_gate_per_sample)):
            gatesm.add_command(label=lbl, command=cmd)
        editm.add_cascade(label="Gates", menu=gatesm)
        editm.add_separator()
        editm.add_command(label="Preferences…",
                          command=self._open_preferences,
                          accelerator=accel("Ctrl+,"))
        btns["Edit"]['menu'] = editm
        return editm, popm, gatesm

    def _build_view_menu(self, btns):
        """View menu on ``btns["View"]``: display mode, colours, zoom,
        panels, theme. Sets ``self._display_menu``; returns the menu and
        its six submenus in menu order."""
        viewm = tk.Menu(btns["View"], tearoff=0)
        # Highlight / Filter grey out while there is no gate to act on.
        dispm = tk.Menu(viewm, tearoff=0,
                        postcommand=self._sync_display_mode_availability)
        self._display_menu = dispm

        for val, lbl, acc in (('all', 'All events', accel('Ctrl+1')),
                              ('highlight', 'Highlight gated',
                               accel('Ctrl+2')),
                              ('filter', 'Filter to gated',
                               accel('Ctrl+3'))):
            dispm.add_radiobutton(label=lbl, value=val,
                                  variable=self.gate_display_var,
                                  command=self._apply_display_mode,
                                  accelerator=acc)
        viewm.add_cascade(label="Display", menu=dispm)
        from .theme import DENSITY_CMAPS
        cmapm = tk.Menu(viewm, tearoff=0)
        for val, lbl in DENSITY_CMAPS:
            cmapm.add_radiobutton(
                label=lbl, value=val, variable=self._density_cmap_var,
                command=self._set_density_cmap)
        viewm.add_cascade(label="Density colors", menu=cmapm)
        from .theme import GROUP_PALETTES
        grpm = tk.Menu(viewm, tearoff=0)
        for val, lbl in GROUP_PALETTES:
            grpm.add_radiobutton(
                label=lbl, value=val, variable=self._group_palette_var,
                command=self._set_group_palette)
        viewm.add_cascade(label="Group colors", menu=grpm)
        viewm.add_command(label="Reset plot view",
                          command=self._reset_plot_view,
                          accelerator=accel("Ctrl+0"))
        viewm.add_command(label="Zoom in",
                          command=lambda: self._zoom_step(1 / 1.25),
                          accelerator=accel("Ctrl++"))
        viewm.add_command(label="Zoom out",
                          command=lambda: self._zoom_step(1.25),
                          accelerator=accel("Ctrl+-"))
        viewm.add_command(label="Redraw plot",
                          command=lambda: self._schedule_replot(0),
                          accelerator="F5")
        viewm.add_separator()
        viewm.add_command(label="Pipeline workspace",
                          command=self._open_pipeline_workspace,
                          accelerator="F9")
        viewm.add_checkbutton(label="Show log / console",
                              variable=self._show_log_var,
                              command=self._toggle_log,
                              accelerator=accel("Ctrl+`"))
        viewm.add_checkbutton(
            label="Show hover tips", variable=self._tooltips_enabled,
            command=lambda: write_pref('tooltips',
                                       bool(self._tooltips_enabled.get())))
        viewm.add_checkbutton(
            label="Gate labels on plots", variable=self._gate_labels_var,
            command=self._toggle_gate_labels)
        viewm.add_checkbutton(
            label="FMO on histograms", variable=self._fmo_hist_var,
            command=self._toggle_fmo_histograms)
        cornm = tk.Menu(viewm, tearoff=0)
        for val, lbl in (('off', 'OS default'),
                         ('top-left', 'Top-left of main window'),
                         ('top-right', 'Top-right of main window')):
            cornm.add_radiobutton(
                label=lbl, value=val, variable=self._spawn_corner,
                command=lambda: write_pref('spawn_corner',
                                           self._spawn_corner.get()))
        viewm.add_cascade(label="New windows open at", menu=cornm)
        viewm.add_command(label="Dock all panels",
                          command=self._dock_all_panels)
        viewm.add_separator()
        # Window colors and plot background, chosen separately;
        # together they name the theme (theme.theme_key).
        from .theme import CHROME_NAMES, PLOT_BACKGROUND_NAMES
        thememenu = tk.Menu(viewm, tearoff=0)
        for val, lbl in CHROME_NAMES.items():
            thememenu.add_radiobutton(
                label=lbl, value=val, variable=self._chrome_var,
                command=self._set_theme_parts)
        viewm.add_cascade(label="Theme", menu=thememenu)
        plotbgm = tk.Menu(viewm, tearoff=0)
        for val, lbl in PLOT_BACKGROUND_NAMES.items():
            plotbgm.add_radiobutton(
                label=lbl, value=val, variable=self._plot_bg_var,
                command=self._set_theme_parts)
        viewm.add_cascade(label="Plot background", menu=plotbgm)
        btns["View"]['menu'] = viewm
        return viewm, dispm, cmapm, grpm, cornm, thememenu, plotbgm

    def _build_analyze_menu(self, btns):
        """Analyze menu on ``btns["Analyze"]``: statistics windows, the
        analysis record, clustering and the other analyses. Returns it."""
        anam = tk.Menu(btns["Analyze"], tearoff=0)
        for lbl, cmd, acc in (
                ("Statistics…", self._open_stats_window, accel("Ctrl+T")),
                ("Frequencies…", self._open_frequency_window, ""),
                ("Expression…", self._open_expression_window, ""),
                ("Group comparison…", self._open_group_stats, ""),
                ("Sample QC…", self._open_sample_qc_window, ""),
                ("Saturation report…", self._open_saturation_report, ""),
                ("Kinetics…", self._open_kinetics_window, ""),
                ("Plate view…", self._open_plate_view, ""),
                ("Absolute counts…", self._open_abs_counts, "")):
            anam.add_command(label=lbl, command=cmd, accelerator=acc)
        anam.add_separator()
        # The record of the analysis, together.
        anam.add_command(label="Methods & provenance…",
                         command=self._open_methods_report)
        anam.add_command(label="History / audit…",
                         command=self._show_audit_window)
        anam.add_separator()
        for lbl, cmd in (("Cluster…", self._open_cluster_dialog),
                         ("Compare embeddings…", self._open_dr_compare),
                         ("3D plot…", self._open_view3d),
                         ("Cell cycle…", self._open_cell_cycle_dialog),
                         ("Proliferation…", self._open_proliferation),
                         ("Trajectory…", self._open_trajectory_window),
                         ("Annotate…", self._open_annotation_window),
                         ("SOM tree…", self._open_flowsom_tree)):
            anam.add_command(label=lbl, command=cmd)
        btns["Analyze"]['menu'] = anam
        return anam

    def _build_tools_menu(self, btns):
        """Tools menu on ``btns["Tools"]``: grouped submenus, Templates,
        Save template. Sets ``self._watch_menu``; returns the menu, the
        list of group submenus (in creation order) and Templates."""
        # Tools in submenus: compensation and unmixing, channels,
        # normalization and clean-up, figures, panel and instrument QC,
        # files and checks; templates last. Exports are under File and
        # the analysis record under Analyze.
        toolm = tk.Menu(btns["Tools"], tearoff=0)
        tool_subs = []

        def tool_group(label, entries, parent=toolm):
            sub = tk.Menu(parent, tearoff=0)
            for lbl, cmd in entries:
                sub.add_command(label=lbl, command=cmd)
            parent.add_cascade(label=label, menu=sub)
            tool_subs.append(sub)
            return sub

        tool_group("Compensation & spectral", (
            ("Compensation…", self._open_comp_editor),
            ("Compensation QC…", self._open_comp_qc),
            ("Spectral unmix…", self._open_spectral_unmix),
            ("Spectral QC…", self._show_spectral_qc)))
        tool_group("Channels", (
            ("Transforms…", self._open_transform_editor),
            ("Calibration…", self._open_calibration_dialog),
            ("Derived channels…", self._open_derived_channels)))
        normm = tool_group("Normalize & clean", (
            ("Normalize batches (CytoNorm)…",
             self._batch_correct_cytonorm),
            ("Undo batch normalization", self._restore_batch_norm),
            ("Debarcode…", self._open_debarcode_window)))
        # Mass cytometry: bead normalization and Gaussian clean-up.
        tool_group("Mass cytometry", (
            ("Bead normalization…", self._open_bead_normalize),
            ("Undo bead normalization", self._restore_bead_norm),
            ("Gaussian parameter clean-up…",
             self._open_gaussian_cleanup)), parent=normm)
        tool_group("Figures", (
            ("Layout editor (beta)…", self._open_layout_editor),
            ("Quick figure grid…", self._open_figure_layout),
            ("Gating tree diagram…", self._open_gate_tree)))
        tool_group("Panel & instrument QC", (
            ("Panel check…", self._open_panel_check),
            ("Label channels from vial labels…",
             self._open_vial_labels),
            ("Spreading matrix…", self._open_spread_matrix),
            ("Bead tracking…", self._open_bead_tracking),
            ("Voltage optimization…", self._open_voltage_dialog)))
        filesm = tool_group("Files & checks", (
            ("Compare FlowJo workspace…", self._open_compare_wsp),
            ("FCS inspector…", self._open_fcs_inspector),
            (WATCH_FOLDER_LABELS[False], self._toggle_watch_folder),
            ("Review fixes for this session…", self._review_fixes)))
        # The same entry starts and stops the watch: it says which.
        self._watch_menu = filesm
        filesm.configure(postcommand=self._sync_watch_menu)
        toolm.add_separator()
        tmplm = tk.Menu(toolm, tearoff=0)
        tmplm.configure(
            postcommand=lambda m=tmplm: self._fill_template_menu(m))
        toolm.add_cascade(label="Templates", menu=tmplm)
        toolm.add_command(label="Save template…",
                          command=self._save_template)
        btns["Tools"]['menu'] = toolm
        return toolm, tool_subs, tmplm

    def _build_help_menu(self, btns):
        """Help menu on ``btns["Help"]``: updates, diagnostics, reporting a
        problem, the guide and About. Returns it."""
        helpm = tk.Menu(btns["Help"], tearoff=0)
        helpm.add_command(label="Check for updates…",
                          command=self._check_for_updates)
        helpm.add_command(label="What's new",
                          command=self._show_whats_new)
        helpm.add_command(label="Run diagnostics…",
                          command=self._run_diagnostics)
        helpm.add_command(label="Environment…",
                          command=self._show_environment)
        helpm.add_command(label="Report a problem…",
                          command=self._report_a_problem)
        helpm.add_separator()
        helpm.add_command(label="User guide",
                          command=self._open_guide,
                          accelerator="F1")
        helpm.add_command(label="Getting started tour",
                          command=self._start_tour)
        helpm.add_command(label="Open the sample data",
                          command=self._open_sample_data)
        helpm.add_command(label="Online documentation",
                          command=self._open_documentation)
        helpm.add_command(label="Keyboard shortcuts",
                          command=self._show_shortcuts)
        helpm.add_command(label="About OpenFlo", command=self._show_about)
        btns["Help"]['menu'] = helpm
        return helpm
