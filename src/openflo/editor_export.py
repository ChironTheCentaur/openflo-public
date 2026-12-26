"""Exports + gate templates — editor mixin.

FlowJo .wsp export, HTML analysis report, plot-image save, and the gate
template library (bundled + user templates). See editor_base.EditorMixin.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
from tkinter import filedialog, messagebox

from . import ui_errors
from .editor_base import EditorMixin
from .errors import note
from .export_stamp import corrections_for, export_metadata
from .prefs import read_prefs
from .theme import light_for_save, savefig_background
from .ui_errors import show_error
from .wsp_export import (
    copy_fcs_beside,
    match_unknown_scales,
    own_compensation,
    sample_fcs,
    wsp_gate_list,
)

log = logging.getLogger(__name__)

# Package directory (same value as gui.BASE) — for the bundled template library.
BASE = os.path.dirname(os.path.abspath(__file__))

WSP_COPY_FCS_PREF = 'wsp_copy_fcs'


def wsp_copy_fcs_enabled() -> bool:
    """Whether File > Export > FlowJo workspace copies the samples' FCS
    files beside the workspace (``wsp_export.copy_fcs_beside``): on unless
    File > Export > Copy FCS files with FlowJo workspace is unticked."""
    return bool(read_prefs().get(WSP_COPY_FCS_PREF, True))


class ExportMixin(EditorMixin):
    """FlowJo .wsp / HTML report / plot-image export and gate templates."""

    @staticmethod
    def _templates_dir():
        """Where saved templates go: ``~/.openflo/templates``. Not a
        ``templates`` folder inside the package, which a pip install puts in
        site-packages: read-only on a system Python, and wiped by every
        upgrade or reinstall."""
        d = os.path.join(os.path.expanduser('~'), '.openflo', 'templates')
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            pass
        return d

    @staticmethod
    def _legacy_templates_dir():
        """The old in-package folder, still read (never created) so templates
        saved by an older OpenFlo stay in the menu."""
        return os.path.join(BASE, 'templates')

    @staticmethod
    def _library_dir():
        """The shipped, read-only curated template library (package data)."""
        return os.path.join(BASE, 'template_library')

    @classmethod
    def _bundled_templates(cls):
        """``[(name, description, path)]`` for every ``*.json`` in the shipped
        library AND the user's saved-template dir, sorted with the
        panel-agnostic ``cleanup_*`` recipes first. ``name``/``description``
        come from each template's metadata (filename stem as a fallback);
        duplicate basenames in the user dir shadow the shipped copy."""
        import glob
        import json as _json
        seen, out = set(), []
        for d in (cls._templates_dir(), cls._legacy_templates_dir(),
                  cls._library_dir()):
            for p in sorted(glob.glob(os.path.join(d, '*.json'))):
                base = os.path.basename(p)
                if base in seen:
                    continue
                seen.add(base)
                name = os.path.splitext(base)[0]
                desc = ''
                try:
                    with open(p, encoding='utf-8') as f:
                        data = _json.load(f)
                    if isinstance(data, dict):
                        name = str(data.get('name') or name)
                        desc = str(data.get('description') or '')
                except (OSError, ValueError):
                    pass
                out.append((name, desc, p))
        # cleanup recipes first (the everyday, panel-agnostic ones)
        out.sort(key=lambda t: (0 if 'cleanup' in os.path.basename(t[2]).lower()
                                 else 1, t[0].lower()))
        return out

    def _fill_template_menu(self, menu):
        """(Re)build the Templates ▾ menu on open: one entry per bundled
        template (labelled by friendly name), then 'From file…'. Rebuilt each
        time so a newly-saved template shows."""
        menu.delete(0, 'end')
        bundled = self._bundled_templates()
        if bundled:
            # List templates directly (a disabled "Apply a template:" header
            # rendered poorly/dim, especially in dark mode — the submenu name
            # already says it).
            for name, _desc, path in bundled:
                menu.add_command(
                    label=name,
                    command=lambda p=path: self._apply_template_path(p))
            menu.add_separator()
        menu.add_command(label="From file… (.json / FlowJo .wsp / Gating-ML)",
                         command=self._load_template)

    def _load_template(self):
        """Load gates from a .json (native OpenFlo template) or .wsp
        (FlowJo workspace — polygon, rect & threshold gates supported)."""
        path = filedialog.askopenfilename(
            initialdir=self._templates_dir(),
            title="Load gating template",
            filetypes=[('Gating templates', '*.json *.wsp *.xml'),
                       ('JSON template',     '*.json'),
                       ('FlowJo workspace',  '*.wsp'),
                       ('Gating-ML 2.0',     '*.xml'),
                       ('All files',         '*.*')])
        if path:
            self._apply_template_path(path)

    def _save_template(self):
        """Write the current gates + channel labels to a v2 JSON template.

        On write-path failures we use messagebox.showerror — the status
        bar alone is too easy to miss after a Save action and silent
        data loss is worse than the alert pop-up.
        """
        if not self._gates:
            self.status_var.set("No gates to save — set at least one first.")
            return
        init = self._templates_dir()
        path = filedialog.asksaveasfilename(
            initialdir=init,
            title="Save gating template",
            defaultextension='.json',
            initialfile='my_template.json',
            filetypes=[('JSON template', '*.json')])
        if not path:
            return
        try:
            from datetime import datetime
            # Embed each gate's editor id so the load path can rewire
            # parent_id references after fresh gate_ids are assigned.
            gate_list = []
            for gid in self._ordered_gate_ids():
                g = dict(self._gates[gid])
                g['id'] = gid
                # Stamp the antibody label for each channel field so the
                # template can retarget by label when applied to a sample
                # whose marker sits on a different detector (label-first
                # tying). Only added when a label differs from the
                # detector name.
                for chan_field, label_field in (('x_channel', 'x_label'),
                                                 ('y_channel', 'y_label')):
                    det = g.get(chan_field)
                    if det:
                        lbl = self._channel_labels.get(det, det)
                        if lbl and lbl != det:
                            g[label_field] = lbl
                # A 1-D gate's goes in 'channel_label' ('label' is a
                # population's name, a .wsp import's, and overwritten would
                # rename it), on every 1-D gate: None when the channel has
                # no label. Present, the key says this gate's 'label' is
                # never a marker to retarget by (relabel_gate_for_sample),
                # and a stamp an installed template gate still carries
                # gives way to the label the channel has now.
                det = g.get('channel')
                if det:
                    lbl = self._channel_labels.get(det, det)
                    g['channel_label'] = lbl if lbl and lbl != det else None
                gate_list.append(g)
            chans = set()
            for g in gate_list:
                if 'channel' in g:
                    chans.add(g['channel'])
                for k in ('x_channel', 'y_channel'):
                    if k in g:
                        chans.add(g[k])
            template = {
                'name':        os.path.splitext(os.path.basename(path))[0],
                'description': '',
                'version':     2,
                'created':     datetime.now().isoformat(timespec='seconds'),
                'gates':       gate_list,
                'labels':      {ch: self._channel_labels.get(ch, ch)
                                for ch in chans},
            }
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(template, f, indent=2, ensure_ascii=False)
            self.status_var.set(
                f"Saved {len(gate_list)} gate(s) → "
                f"{os.path.basename(path)}")
        except Exception as exc:  # noqa: BLE001 - a failed save is reported in the status line and an error dialog
            self.status_var.set(f"Save failed: {exc}")
            show_error(self, "Save template failed",
                       "The gate template could not be saved.", exc, path)

    def _save_plot_image(self):
        """Save exactly what's on the main plot to PNG / SVG / PDF, on a
        transparent background (a JPEG, which cannot be, on a solid one)."""
        if not self._samples:
            self.status_var.set("Nothing to save — load a sample and plot first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export plot image",
            defaultextension='.png',
            initialfile='openflo_plot.png',
            filetypes=[('PNG image', '*.png'), ('SVG vector', '*.svg'),
                       ('PDF', '*.pdf'), ('All files', '*.*')])
        if not path:
            return
        shown = [n for n in self._sample_order if n in self._samples
                 and self._sample_plot_enabled.get(n, True)]
        try:
            savefig_background(self.fig, path,
                               corrections=corrections_for(self, shown))
        except Exception as exc:  # noqa: BLE001 - a failed save is reported in the status line and an error dialog
            self.status_var.set(f"Save plot failed: {exc}")
            show_error(self, "Save plot failed",
                       "The plot image could not be saved.", exc, path)
            return
        self._audit('plot.export', path=path, samples=shown)
        self.status_var.set(f"Saved plot → {os.path.basename(path)}")

    def _copy_plot_image(self):
        """Copy the main plot to the clipboard as an image, rendered as
        Save plot as image would save it."""
        if not self._samples:
            self.status_var.set("Nothing to copy — load a sample and plot "
                                "first.")
            return
        from .clipboard_export import copy_figure
        ok, msg = copy_figure(self.fig)
        self.status_var.set(msg)
        if not ok:
            ui_errors.showerror("Copy plot failed", msg, parent=self)

    def _export_report(self):
        """Bundle the current analysis into one self-contained HTML report."""
        if not self._samples:
            self.status_var.set("Load samples first to build a report.")
            return
        from datetime import datetime

        import pandas as pd

        from .report import build_html_report, df_to_html_table, figure_html

        path = filedialog.asksaveasfilename(
            parent=self, title="Save analysis report",
            defaultextension='.html', initialfile='openflo_report.html',
            filetypes=[('HTML', '*.html'), ('All files', '*.*')])
        if not path:
            return

        fixes = corrections_for(self)
        stamp = export_metadata(fixes)
        meta = {
            'OpenFlo version': stamp['OpenFlo version'],
            **({'Corrections': stamp['Corrections']}
               if 'Corrections' in stamp else {}),
            'Generated': datetime.now().isoformat(timespec='seconds'),
            'Samples': len(self._samples),
            'Channels': len(self._channels),
            'Active sample': self._active_sample or '—',
        }
        # Snapshot the LIVE plot to HTML on the Tk thread — self.fig is owned by
        # the canvas, so it must not be rendered from the worker thread. Recolor
        # dark previews light for the white report page, then restore the preview.
        try:
            unlight = light_for_save(self.fig)
            try:
                plot_html = figure_html(self.fig, alt='current plot')
            finally:
                unlight()
        except Exception as exc:  # noqa: BLE001 - noted; the report still builds with a placeholder for the plot
            note("report: plot not embedded", exc)
            plot_html = ('<p class="note">(plot could not be embedded)</p>')

        sample_names = [n for n in self._sample_order if n in self._samples]
        srows = [
            {'Sample': n,
             'Trial': self._sample_trial.get(n, ''),
             'Events': len(self._samples[n].data),
             'Gates': len(self._sample_gates.get(n, {})),
             'Plotted': 'yes' if self._sample_plot_enabled.get(n) else ''}
            for n in sample_names]
        stats_want = {'Count', '%Parent', '%Total'}
        try:
            stats_snap = self._stats_snapshot(stats_want, samples=sample_names)
        except Exception as exc:  # noqa: BLE001 - noted; one failing section must not stop the report
            note("report: statistics snapshot failed", exc)
            stats_snap = None
        try:
            heatmap_snap = self._report_heatmap_snapshot()
        except Exception as exc:  # noqa: BLE001 - noted; one failing section must not stop the report
            note("report: heatmap snapshot failed", exc)
            heatmap_snap = None
        try:
            audit_entries = self._audit_log.entries()
        except Exception as exc:  # noqa: BLE001 - noted; one failing section must not stop the report
            note("report: audit snapshot failed", exc)
            audit_entries = []

        def _build():
            sections = []
            sections.append({'heading': 'Samples & gates',
                             'html': df_to_html_table(pd.DataFrame(srows))})
            sections.append({'heading': 'Current plot', 'html': plot_html})
            if stats_snap is not None:
                try:
                    rows, cols = self._stats_rows_from_snapshot(
                        stats_snap, stats_want)
                    if rows:
                        disp = [c for c in cols if not c.startswith('__')]
                        # A population that cannot be computed reads NA.
                        df = pd.DataFrame(
                            [{c: ('NA' if r.get('__unknown__') and c not in
                                  ('Sample', 'Population') else r.get(c))
                              for c in disp} for r in rows])
                        sections.append({
                            'heading': 'Population statistics',
                            'html': df_to_html_table(df, max_rows=500)})
                except Exception as exc:  # noqa: BLE001 - noted; one failing section must not stop the report
                    note("report: statistics section left out", exc)
            if heatmap_snap is not None:
                try:
                    hm = self._report_heatmap_html(snapshot=heatmap_snap)
                    if hm:
                        sections.append({'heading': 'Cluster heatmap',
                                         'html': hm})
                except Exception as exc:  # noqa: BLE001 - noted; one failing section must not stop the report
                    note("report: heatmap section left out", exc)
            if audit_entries:
                try:
                    from .audit import _short
                    arows = [{'#': e['seq'], 'Time': e.get('time') or '',
                              'Action': e['action'],
                              'Details': ', '.join(
                                  f"{k}={_short(v)}"
                                  for k, v in e['details'].items())}
                             for e in audit_entries]
                    sections.append({'heading': 'Provenance (audit trail)',
                                     'html': df_to_html_table(
                                         pd.DataFrame(arows))})
                except Exception as exc:  # noqa: BLE001 - noted; one failing section must not stop the report
                    note("report: audit section left out", exc)
            doc = build_html_report('OpenFlo analysis report', meta=meta,
                                    sections=sections, corrections=fixes)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(doc)
            return len(sections)

        def _done(n_sections):
            self._audit('report.export', path=path, sections=n_sections,
                        samples=list(sample_names))
            self.status_var.set(f"Report → {os.path.basename(path)}")
            try:
                import webbrowser
                webbrowser.open('file://' + os.path.abspath(path))
            except Exception:  # noqa: BLE001 - opening the browser is a nicety
                pass

        def _err(exc):
            show_error(self, "Report", "The report could not be written.", exc)

        self.run_async(_build, on_done=_done, on_error=_err,
                       busy_msg="Building report…")

    def _match_unknown_scales(self, sample, stored, gates, comp_channels,
                              comp_matrix):
        """``wsp_export.match_unknown_scales`` for one of this editor's
        samples."""
        return match_unknown_scales(sample, stored, gates, comp_channels,
                                    comp_matrix)

    def _export_gate_list(self):
        """Every sample's gates as one CSV: population path, kind, channels,
        and coordinates as stored and in linear units (see gate_table)."""
        from .gate_table import gate_rows, write_csv
        names = [n for n in self._sample_order
                 if self._sample_gates.get(n)]
        if not names:
            self.status_var.set(
                "No gates to list — draw gates on a sample first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export gate list", defaultextension='.csv',
            initialfile='gate_list.csv', filetypes=[('CSV', '*.csv')])
        if not path:
            return
        rows = []
        for n in names:
            rows += gate_rows(n, self._sample_gates[n],
                              self._sample_gate_order.get(n),
                              transforms=self._display_transforms(n))
        try:
            write_csv(path, rows)
        except OSError as exc:
            ui_errors.showerror("Export gate list",
                                 f"Could not write the file:\n{exc}",
                                 parent=self)
            return
        self._audit('export.gate_list', path=path, n_samples=len(names),
                    n_gates=len(rows), samples=names)
        self.status_var.set(f"Exported {len(rows)} gate(s) of {len(names)} "
                            f"sample(s) → {os.path.basename(path)}")

    def _export_gatingml(self):
        """Write the active sample's gate tree as a standalone Gating-ML 2.0
        file, the ISAC standard other analysis tools read. Coordinates stay
        on each channel's own scale (see gatingml.write_gatingml), with the
        sample's compensation matrix; a gate Gating-ML cannot hold is left
        out and named."""
        name = self._active_sample
        sample = self._samples.get(name) if name else None
        gates = self._sample_gates.get(name, {}) if name else {}
        if sample is None or not gates:
            self.status_var.set(
                "No gates to export — draw gates on a sample first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export gates as Gating-ML 2.0",
            defaultextension='.xml',
            initialfile=f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)}_gates.xml",
            filetypes=[('Gating-ML 2.0', '*.xml')])
        if not path:
            return
        from .gatingml import write_gatingml
        gate_list = []
        for gid in self._sample_gate_order.get(name, []):
            g = dict(gates[gid])
            g['id'] = gid
            gate_list.append(g)
        own_m = getattr(sample, 'comp_matrix', None)
        own_c = getattr(sample, 'comp_channels', None)
        comp = (own_c, own_m) if own_m is not None and own_c else None
        stored = self._stored_transforms(name, sample)
        try:
            warns = write_gatingml(
                path, gate_list, stored, compensation=comp,
                unknown_fns=self._match_unknown_scales(
                    sample, stored, gate_list, own_c, own_m),
                corrections=corrections_for(self, [name]))
        except Exception as exc:  # noqa: BLE001 - a failed export is reported in the status line and an error dialog
            self.status_var.set(f"Gating-ML export failed: {exc}")
            show_error(self, "Gating-ML export failed",
                       "The Gating-ML file could not be written.", exc, path)
            return
        self._audit('gatingml.export', path=path, n_gates=len(gate_list),
                    samples=[name])
        self.status_var.set(
            f"Exported {len(gate_list)} gate(s) of {name} → "
            f"{os.path.basename(path)}"
            + (f" — {len(warns)} note(s)" if warns else ''))
        if warns:
            shown = warns[:12]
            more = len(warns) - len(shown)
            ui_errors.showwarning(
                "Gating-ML export notes",
                '\n'.join(f"  • {w}" for w in shown)
                + (f"\n  … and {more} more (see log)" if more else ''),
                parent=self)

    def _snapshot_wsp_records(self, names):
        """Tk-thread snapshot of per-sample inputs for ``_export_flowjo_wsp`` so
        the background writer never reads live editor dicts."""
        records = []
        for name in names:
            sample = self._samples[name]
            gates = copy.deepcopy(self._sample_gates.get(name, {}))
            order = list(self._sample_gate_order.get(name, []))
            gate_list = wsp_gate_list(gates, order)
            data = getattr(sample, 'data', None)
            data_snap = data.copy(deep=False) if data is not None else None
            channels = list(data_snap.columns) if data_snap is not None else []
            own = own_compensation(sample)
            comp_set = bool(getattr(sample, 'comp_matrix', None) is not None
                            and getattr(sample, 'comp_channels', None))
            stored = copy.deepcopy(self._stored_transforms(name, sample))
            stats_snap = (
                self._stats_snapshot(
                    {'Count'},
                    gate_targets=[(name, g['id']) for g in gate_list])
                if gate_list and data_snap is not None else [])
            records.append({
                'name': name,
                'sample': sample,
                'fcs_path': sample_fcs(sample),
                'channels': channels,
                'gate_list': gate_list,
                'own': own,
                'comp_set': comp_set,
                'stored': stored,
                'group': self._trial_for(name),
                'events': len(data_snap) if data_snap is not None else None,
                'set_number': getattr(sample, 'set_number', None),
                'stats_snap': stats_snap,
            })
        return records

    def _export_flowjo_wsp(self):
        """Build a FlowJo-compatible .wsp from every loaded sample's gate
        tree. Each FlowSample becomes a SampleNode whose Subpopulations
        carry that sample's gate hierarchy. The shared `WspWriter` is the
        same one the pipeline export uses.

        Before writing, warn about any OpenFlo-only state that the .wsp
        format can't represent (offer to save a full session instead)."""
        if not self._samples:
            self.status_var.set(
                "No samples loaded — load FCS files first, then export.")
            return

        lossy = self._wsp_lossy_summary()
        if lossy:
            bullets = '\n'.join(f"  • {item}" for item in lossy)
            # Yes = export anyway, No = save a .flowsession instead,
            # Cancel = abort.
            choice = messagebox.askyesnocancel(
                "Some state won't fit in a FlowJo .wsp",
                "A FlowJo workspace can't store the following — it will be "
                "lost on export (gates + compensation are preserved):\n\n"
                f"{bullets}\n\n"
                "Export to .wsp anyway?\n\n"
                "Yes = export (lose the above)\n"
                "No = save a full .flowsession instead\n"
                "Cancel = don't export",
                parent=self)
            if choice is None:           # Cancel
                return
            if choice is False:          # No → save session instead
                self._save_session()
                return
            # Yes → fall through to the .wsp export.

        path = filedialog.asksaveasfilename(
            title="Export workspace to FlowJo .wsp",
            defaultextension='.wsp',
            initialfile='openflo_export.wsp',
            filetypes=[('FlowJo workspace', '*.wsp')])
        if not path:
            return

        # On by default (File > Export > "Copy FCS files with workspace"):
        # each sample's FCS file is copied beside the .wsp, which then names
        # it relative to itself, so the folder opens in FlowJo anywhere.
        copy_fcs = wsp_copy_fcs_enabled()
        names = [n for n in self._sample_order if n in self._samples]
        records = self._snapshot_wsp_records(names)
        fixes = corrections_for(self, names)

        def _build():
            from .wsp_writer import WspWriter
            fcs_paths = {r['name']: r['fcs_path'] for r in records}
            missing: list[str] = []
            if copy_fcs:
                fcs_paths, missing = copy_fcs_beside(fcs_paths, path)
            w = WspWriter(cytometer='OpenFlo')
            w.corrections = fixes
            total = 0
            # Compensation: each sample carries the matrix OpenFlo applied to
            # it (FlowJo applies a per-sample matrix as given), and WspWriter
            # lists each distinct one in <Matrices>. Nothing is registered
            # workspace-wide: whether FlowJo would apply such a matrix to a
            # sample that has none of its own is not known.
            comp_set = False
            for rec in records:
                name = rec['name']
                if rec['comp_set']:
                    comp_set = True
                gate_list = rec['gate_list']
                own = rec['own']
                own_c, own_m = own if own else (None, None)
                # Gates are kept in the sample's stored (e.g. logicle)
                # coordinates; FlowJo wants linear scale units.
                unknown_fns = self._match_unknown_scales(
                    rec['sample'], rec['stored'], gate_list, own_c, own_m)
                # Each population's count as Statistics shows it; one that
                # cannot be computed is NaN there and goes out with none.
                if rec['stats_snap']:
                    rows, _ = self._stats_rows_from_snapshot(
                        rec['stats_snap'], {'Count'})
                    counts = {r['__gid__']: r['Count'] for r in rows}
                else:
                    counts = {}
                w.add_sample(
                    name=name,
                    # The raw FCS, also for a sample restored from a
                    # processed CSV (FlowJo cannot open the CSV), or its
                    # copy beside the workspace.
                    fcs_path=fcs_paths[name],
                    channels=rec['channels'],
                    gates=gate_list,
                    compensation=own,
                    transforms=rec['stored'], unknown_fns=unknown_fns,
                    group=rec['group'], counts=counts,
                    events=rec['events'],
                    set_number=rec['set_number'],
                    # A file not copied keeps its absolute path: named
                    # alone, FlowJo would open any file of that name
                    # beside the workspace instead of asking for it.
                    name_only=copy_fcs and name not in missing)
                total += len(gate_list)
            w.write(path)
            n_copied = len({p for n, p in fcs_paths.items()
                            if n not in missing})
            return (total, comp_set, len(w.warnings), list(w.scale_notes),
                    n_copied, missing)

        def _done(res):
            total, comp_set, n_warn, scale_notes, n_copied, missing = res
            self._audit('wsp.export', path=path, n_gates=total,
                        samples=list(names))
            comp_note = ' + spillover' if comp_set else ''
            # Each warning (an ellipse sent as a polygon, a lower edge FlowJo
            # treats as open) is logged by WspWriter; the status bar counts them.
            warn_note = (f" — {n_warn} place(s) FlowJo will count differently "
                         "(see log)" if n_warn else '')
            fcs_note = (f" + {n_copied} FCS file(s) beside it"
                        if copy_fcs else '')
            self.status_var.set(
                f"Exported {len(records)} sample(s) / {total} gate(s)"
                f"{comp_note}{fcs_note} → {os.path.basename(path)}"
                f"{warn_note}")
            if missing:
                shown = missing[:12]
                more = len(missing) - len(shown)
                ui_errors.showwarning(
                    "FCS files not found",
                    f"{len(missing)} sample(s) have no FCS file where "
                    "OpenFlo read them, so they were not copied beside the "
                    "workspace. Their gates are in the workspace; FlowJo "
                    "will ask you to find these files:\n\n"
                    + '\n'.join(f"  • {n}" for n in shown)
                    + (f"\n  … and {more} more" if more else ''),
                    parent=self)
            if scale_notes:
                shown = scale_notes[:12]
                more = len(scale_notes) - len(shown)
                ui_errors.showwarning(
                    "Gates on channels of unknown scale",
                    "These gates are on a channel whose display scale this "
                    "OpenFlo cannot know (an older OpenFlo's CSV). They were "
                    "exported anyway; check them in FlowJo:\n\n"
                    + '\n'.join(f"  • {n}" for n in shown)
                    + (f"\n  … and {more} more (see log)" if more else ''),
                    parent=self)

        def _err(exc):
            self.status_var.set(f"Export failed: {exc}")
            # Status-bar message alone is too easy to miss after a Save
            # dialog — surface the failure visibly.
            show_error(self, "FlowJo workspace export failed",
                       "The FlowJo workspace could not be written.", exc, path)

        self.run_async(_build, on_done=_done, on_error=_err,
                       busy_msg="Exporting FlowJo .wsp…")
