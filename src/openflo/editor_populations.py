"""Cluster / label / cell-cycle import and population FCS export.

Self-contained slice of ViewGateEditorWindow (see editor_base.EditorMixin).
"""
from __future__ import annotations

import os
import re
import tkinter as tk
from tkinter import filedialog

import numpy as np

from . import ui_errors
from .editor_base import EditorMixin
from .editor_channels import sample_channel_labels
from .export_stamp import corrections_for
from .gate_lineage import lineage
from .gate_store import insert_gate
from .ui_errors import show_error


class PopulationsMixin(EditorMixin):
    """Import clusters / label columns / cell-cycle calls as populations, wire the Populations menu, and export populations to FCS."""

    def _sample_cluster_ids(self, name):
        """Sorted unique cluster ids in `name`'s data, or [] when the
        sample isn't clustered."""
        s = self._samples.get(name)
        if s is None or getattr(s, 'data', None) is None:
            return []
        df = s.data
        if 'cluster' not in df.columns:
            return []
        vals = df['cluster'].dropna().unique()
        out = []
        for v in vals:
            try:
                out.append(int(v))
            except (TypeError, ValueError):
                continue
        return sorted(set(out))

    def _cluster_display_name(self, name, cid):
        """Phenotype label for one cluster, falling back to the shared cluster
        name ('Cluster N', or 'Unclustered (noise)' for the -1 sentinel)."""
        from .cluster_labels import cluster_label
        lbls = self._cluster_labels.get(name) or {}
        nm = lbls.get(cid)
        if nm is None:
            nm = lbls.get(str(cid))
        return nm or cluster_label(cid)

    def _label_columns_present(self):
        """Known label columns that at least one loaded sample carries."""
        present = []
        for col in self.LABEL_COLUMNS:
            for s in self._samples.values():
                df = getattr(s, 'data', None)
                if df is not None and col in df.columns:
                    present.append(col)
                    break
        return present

    def _sample_label_values(self, name, col, include_sentinel=False):
        """Sorted distinct values of `col` in `name`'s data. The unassigned/noise
        sentinel is excluded by default, but ``include_sentinel=True`` keeps it
        (sorted last) so the importer can surface it as a labelled population
        instead of silently dropping it. [] when the column is absent."""
        s = self._samples.get(name)
        if s is None or getattr(s, 'data', None) is None:
            return []
        df = s.data
        if col not in df.columns:
            return []
        skip = self.LABEL_COLUMNS.get(col, (None, None))[1]
        # Python scalars, not numpy ones: the importer stores them in gate
        # dicts, and a session could not be saved holding an int64.
        present = [v.item() if isinstance(v, np.generic) else v
                   for v in df[col].dropna().unique()]
        vals = [v for v in present if v != skip]
        try:
            vals = sorted(vals)
        except TypeError:
            vals = sorted(vals, key=str)
        if include_sentinel and skip is not None and skip in present:
            vals.append(skip)                # sentinel last, kept + labelled
        return vals

    def _population_label(self, col, v):
        """Human name for one value of a label column, mirroring the cluster
        path: 'Cluster N' / 'FlowSOM metacluster N' / a bare cell-cycle phase,
        with the column's unassigned/noise sentinel named explicitly so it's
        never a raw id ('-1') or the storage column token ('flowsom_meta 3')."""
        disp, sentinel = self.LABEL_COLUMNS.get(col, (col, None))
        if col == 'cluster':
            from .cluster_labels import cluster_label
            return cluster_label(v)
        if sentinel is not None and v == sentinel:
            return ('Unclassified (NA)' if col == 'cell_cycle'
                    else 'Unassigned (noise)')
        if col == 'cell_cycle':
            return str(v)                    # phase names ('G1', 'S') read clearly
        singular = disp[:-1] if disp.endswith('s') else disp
        return f'{singular} {v}'

    def _fill_populations_menu(self, menu):
        """(Re)build the Edit → Populations cascade on open — one entry per
        label column present (clusters / FlowSOM / cell-cycle)."""
        menu.delete(0, 'end')
        present = self._label_columns_present()
        if not present:
            menu.add_command(label="No cluster / FlowSOM columns loaded",
                             state='disabled')
            return
        for col in present:
            disp = self.LABEL_COLUMNS[col][0]
            menu.add_command(
                label=f"Import {disp} as populations",
                command=lambda c=col: self._import_populations(c))
            menu.add_command(
                label=f"Annotate {disp}…",
                command=lambda c=col: self._annotate_populations(c))
            menu.add_separator()

    def _open_clusters_menu(self):
        """Popup at the pointer (the 'Pops' button): import / annotate any
        label column present as populations."""
        menu = tk.Menu(self, tearoff=0)
        self._fill_populations_menu(menu)
        self._theme_menu(menu)          # match the other context menus in dark themes
        try:
            menu.tk_popup(self.winfo_pointerx(), self.winfo_pointery())
        finally:
            menu.grab_release()

    def _import_populations(self, col):
        """Import one label column as selectable populations. 'cluster' uses
        the legacy cluster-gate path (kept for session back-compat); 'cell_cycle'
        uses the dedicated phase importer (one path, so the menu and the
        run-then-import route produce identical phase populations); every other
        column becomes 'category' gates via the generic importer."""
        if col == 'cluster':
            self._import_clusters()
        elif col == 'cell_cycle':
            for nm in list(self._sample_order):
                self._import_cell_cycle(nm)
            self._refresh_gate_list()
        else:
            self._import_label_populations(col)

    def _import_population_column(self, *, group_for, disp, items_for,
                                  is_member, member_key, make_gate, none_msg,
                                  noun):
        """Shared core for importing per-sample populations from a label column
        (category values, cluster ids, …). For every loaded sample it: collects
        the column's items via ``items_for(name)``; nests new populations under
        ONE collapsed 'group' container (like auto-clean); creates a gate per
        not-yet-present item via ``make_gate(name, item, idx, grp_id)`` (started
        disabled); and keeps the group label showing the count. Idempotent —
        ``is_member``/``member_key`` dedupe against existing gates.

        Shared by the cluster and label importers."""
        self._checkpoint()
        total_new = 0
        n_samples = 0
        for name in self._sample_order:
            items = items_for(name)
            if not items:
                continue
            n_samples += 1
            gates = self._sample_gates.setdefault(name, {})
            order = self._sample_gate_order.setdefault(name, [])
            existing = {member_key(g) for g in gates.values() if is_member(g)}
            grp_id = next((gid for gid, g in gates.items()
                           if g.get('kind') == 'group'
                           and g.get('group_for') == group_for), None)
            if grp_id is None and any(it not in existing for it in items):
                grp_id = self._next_gate_id_for(name)
                insert_gate(gates, order, grp_id, {
                    'kind': 'group', 'group_for': group_for, 'name': disp,
                    'parent_id': None, 'open': False,   # collapsed by default
                    'color': '#808080', 'enabled': True,
                })
            for i, it in enumerate(items):
                if it in existing:
                    continue
                gid = self._next_gate_id_for(name)
                g = make_gate(name, it, i, grp_id)
                g.setdefault('parent_id', grp_id)
                g.setdefault('enabled', False)
                insert_gate(gates, order, gid, g)
                total_new += 1
            if grp_id is not None and grp_id in gates:
                n = sum(1 for g in gates.values() if is_member(g))
                gates[grp_id]['name'] = f'{disp} ({n})'
        if n_samples == 0:
            self.status_var.set(none_msg)
            return
        self._refresh_gate_list()
        self.status_var.set(
            f"Imported {total_new} new {noun} across {n_samples} sample(s). "
            "Toggle them in the tree.")

    def _import_label_populations(self, col):
        """Create a 'category' population per distinct value of ``col`` across
        every loaded sample that carries it. Idempotent; start disabled."""
        from .cluster_labels import GATE_PALETTE, NOISE_CLUSTER_COLOR
        disp = self.LABEL_COLUMNS.get(col, (col, None))[0]
        sentinel = self.LABEL_COLUMNS.get(col, (col, None))[1]

        def make(name, v, i, grp_id):
            # The unassigned/noise sentinel gets a neutral grey and an explicit
            # label so it reads as "not a real population"; real values get a
            # friendly name (not the raw storage column token) + a palette colour.
            is_noise = sentinel is not None and v == sentinel
            return {'kind': 'category', 'channel': col, 'value': v,
                    'name': self._population_label(col, v),
                    'color': (NOISE_CLUSTER_COLOR if is_noise
                              else GATE_PALETTE[i % len(GATE_PALETTE)])}

        self._import_population_column(
            group_for=col, disp=disp,
            items_for=lambda name: self._sample_label_values(
                name, col, include_sentinel=True),
            is_member=lambda g: (g.get('kind') == 'category'
                                 and g.get('channel') == col),
            member_key=lambda g: g.get('value'),
            make_gate=make,
            none_msg=f"No samples carry a '{col}' column.",
            noun=f"{disp} population(s)")

    def _import_clusters(self):
        """Create a cluster-gate per clustering label for every loaded sample
        that carries a 'cluster' column. Idempotent; start disabled."""
        from .cluster_labels import GATE_PALETTE, NOISE_CLUSTER_COLOR, NOISE_CLUSTER_ID
        disp = self.LABEL_COLUMNS.get('cluster', ('clusters', None))[0]

        def make(name, cid, i, grp_id):
            # The -1 noise/unclustered bucket gets a neutral grey (not a palette
            # colour) so it reads as "not a real population" at a glance.
            color = (NOISE_CLUSTER_COLOR if cid == NOISE_CLUSTER_ID
                     else GATE_PALETTE[cid % len(GATE_PALETTE)])
            return {'kind': 'cluster', 'channel': 'cluster', 'cluster_id': cid,
                    'name': self._cluster_display_name(name, cid),
                    'color': color}

        self._import_population_column(
            group_for='cluster', disp=disp,
            items_for=lambda name: self._sample_cluster_ids(name),
            is_member=lambda g: g.get('kind') == 'cluster',
            member_key=lambda g: g.get('cluster_id'),
            make_gate=make,
            none_msg=("No clustered samples loaded. Run the pipeline with "
                      "clustering, or load a session that has a 'cluster' "
                      "column."),
            noun="cluster population(s)")

    def _run_cell_cycle(self, dna_channel, all_samples, k=1.5, singlet_tol=0.25,
                        method='boundaries'):
        """Model each target sample's DNA content off the window thread
        (progress and Cancel in the status bar), then write the phases and
        import them as populations here."""
        targets = [n for n in (list(self._sample_order) if all_samples
                               else [self._active_sample])
                   if n in self._samples]
        frames = {n: self._samples[n].data for n in targets}

        def work(job):
            models, failed = {}, []
            for i, name in enumerate(targets):
                job.progress(i, len(targets), f"Cell cycle: {name}…")
                try:
                    models[name] = self._samples[name].cell_cycle_model(
                        dna_channel=dna_channel, k=k, singlet_tol=singlet_tol,
                        method=method)
                except Exception as exc:                   # noqa: BLE001 - worker: each failed sample is collected with its error and listed in the summary
                    # Collected, not shown now: the summary below would
                    # replace it, and the sample would drop out of the
                    # report unnoticed.
                    failed.append(f"{name} ({exc})")
            return models, failed

        self.run_job(
            work, text="Cell cycle…",
            on_done=lambda res: self._finish_cell_cycle(
                dna_channel, frames, *res),
            on_cancel=lambda: self.status_var.set(
                "Cell cycle canceled; no sample was changed."))

    def _finish_cell_cycle(self, dna_channel, frames, models, failed):
        done, no_peaks = [], []
        for name, data in frames.items():
            s = self._samples.get(name)
            if s is None or s.data is not data:
                if name in models:
                    failed.append(f"{name} (its data changed meanwhile)")
                continue
            if name not in models:
                # Its model failed: nothing was written, so what batch
                # normalization kept for its undo still fits.
                self._data_changed(name, keep_batch_norm=True)
                continue
            found = models[name]
            if found is None:
                s.cell_cycle_result = None
            else:
                s.data['cell_cycle'], s.cell_cycle_result = found
                from .result_stamp import stamp_columns
                method = (s.cell_cycle_result or {}).get('method')
                stamp_columns(s, ['cell_cycle'], 'cell_cycle',
                              [dna_channel] + ([f'method={method}']
                                               if method else []))
            self._data_changed(name)      # wrote its 'cell_cycle' column
            res = getattr(s, 'cell_cycle_result', None)
            if res and res.get('ok'):
                self._import_cell_cycle(name)
                done.append(name)
            elif res:
                no_peaks.append(f"{name} ({res.get('reason') or 'no peak'})")
        self._refresh_gate_list()
        skipped = (f"  [!] Skipped {len(failed)}: {'; '.join(failed)}"
                   if failed else '')
        if not done:
            self.status_var.set(
                "Cell cycle: no usable G1/G2 DNA peaks found "
                f"on '{dna_channel}'"
                + (f": {'; '.join(no_peaks)}" if no_peaks else '') + "."
                + skipped)
            return
        if no_peaks:
            skipped += (f"  [!] No usable G1/G2 DNA peaks in {len(no_peaks)}: "
                        f"{'; '.join(no_peaks)}")
        self.status_var.set(
            f"Cell cycle done for {len(done)} sample(s) on '{dna_channel}'. "
            "Phases added as populations; toggle them in the tree." + skipped)
        active = self._active_sample
        if active in done:
            try:
                from .ui_cell_cycle import CellCycleWindow
                CellCycleWindow(self, active)
            except Exception as exc:  # noqa: BLE001 - reported in the status line; the cell-cycle results are already kept
                self.status_var.set(f"Cell-cycle plot failed: {exc}")

    def _import_cell_cycle(self, name):
        """Create a category population per cell-cycle phase present in
        `name`'s data. Idempotent (re-running only adds new phases).
        Populations start disabled, like imported clusters."""
        from .cell_cycle import CELL_CYCLE_PHASES
        from .cluster_labels import GATE_PALETTE, NOISE_CLUSTER_COLOR
        s = self._samples.get(name)
        if s is None or 'cell_cycle' not in s.data.columns:
            return
        self._checkpoint()
        present = set(s.data['cell_cycle'].unique())
        phases = [p for p in CELL_CYCLE_PHASES if p in present]
        if 'NA' in present:
            phases.append('NA')          # surface the unclassified bucket, labelled
        gates = self._sample_gates.setdefault(name, {})
        order = self._sample_gate_order.setdefault(name, [])
        existing = {g.get('value') for g in gates.values()
                    if g.get('kind') == 'category'
                    and g.get('channel') == 'cell_cycle'}
        # Nest the phase populations under ONE collapsed 'group' container
        # (like clusters / auto-clean), created on first import.
        disp = self.LABEL_COLUMNS.get('cell_cycle', ('cell-cycle phases', None))[0]
        grp_id = next((gid for gid, g in gates.items()
                       if g.get('kind') == 'group'
                       and g.get('group_for') == 'cell_cycle'), None)
        if grp_id is None and any(ph not in existing for ph in phases):
            grp_id = self._next_gate_id_for(name)
            insert_gate(gates, order, grp_id, {
                'kind': 'group', 'group_for': 'cell_cycle', 'name': disp,
                'parent_id': None, 'open': False,
                'color': '#808080', 'enabled': True,
            })
        for i, ph in enumerate(phases):
            if ph in existing:
                continue
            gid = self._next_gate_id_for(name)
            insert_gate(gates, order, gid, {
                'kind': 'category',
                'channel': 'cell_cycle',
                'value': ph,
                'name': self._population_label('cell_cycle', ph),
                'parent_id': grp_id,
                'color': (NOISE_CLUSTER_COLOR if ph == 'NA'
                          else self.PHASE_COLORS.get(
                              ph, GATE_PALETTE[i % len(GATE_PALETTE)])),
                'enabled': False,
            })
        if grp_id is not None and grp_id in gates:
            n_ph = sum(1 for g in gates.values()
                       if g.get('kind') == 'category'
                       and g.get('channel') == 'cell_cycle')
            gates[grp_id]['name'] = f'{disp} ({n_ph})'

    def _export_populations_fcs(self, all_samples=False):
        """Write each gated population of the active sample (or, with
        ``all_samples``, of every loaded sample with gates, each in a folder
        named after it) to its own FCS. The masks and the files are made off
        the window thread, with progress and Cancel in the status bar."""
        import copy
        if all_samples:
            names = [n for n in self._sample_order if n in self._samples
                     and any(g.get('kind') != 'autoclean' for g in
                             self._sample_gates.get(n, {}).values())]
            if not names:
                self.status_var.set("No sample has gates to export.")
                return
        else:
            name = self._active_sample
            if name is None or name not in self._samples:
                self.status_var.set("Select a sample first.")
                return
            if not self._gates:
                ui_errors.showinfo("Export populations",
                                    "This sample has no gates to export.",
                                    parent=self)
                return
            names = [name]
        out = filedialog.askdirectory(
            title=("Export every sample's gated populations (FCS) to…"
                   if all_samples else
                   "Export gated populations (FCS) to…"))
        if not out:
            return
        from .autoclean import autoclean_keep_mask
        from .gate_eval import gate_to_mask
        # Each job carries the auto-clean masks already cached for its sample:
        # the export reuses them instead of re-running the cleaning, and
        # caches the ones it had to compute (see done).
        jobs = [(n, self._samples[n], self._samples[n].data,
                 copy.deepcopy(self._gates if n == self._active_sample
                               and not all_samples
                               else self._sample_gates.get(n, {})),
                 self._autoclean_cached_masks(n))
                for n in names]
        # Each file's $PnS, chosen here on the window thread (Preferences >
        # Export, "FCS export channel names"; _export_channel_labels).
        export_labels = {n: self._export_channel_labels(
            self._samples[n], getattr(self._samples[n], 'channel_labels', None))
            for n in names}
        ac_labels = {
            n: sample_channel_labels(self._channel_labels, self._samples[n])
            for n in names}
        skipped = []

        def _cumulative_mask(gid, gates, df, ac_masks, ch_labels=None):
            """AND of the gate chain from ``gid`` to the root, or None when a
            gate in it fails. An auto-clean gate's mask comes from (and, when
            first computed, goes into) ``ac_masks``."""
            mask = np.ones(len(df), dtype=bool)
            for cur in lineage(gates, gid):
                g = gates[cur]
                try:
                    if cur in ac_masks:
                        m = ac_masks[cur]
                    elif g.get('kind') == 'autoclean':
                        m = ac_masks[cur] = np.asarray(
                            autoclean_keep_mask(
                                g, df, channel_labels=ch_labels), dtype=bool)
                    else:
                        # Pass the gate dict: a boolean gate resolves its
                        # operands by id, and without it returns no events
                        # at all — which would export an EMPTY population
                        # where the user asked for a "NOT X" one.
                        m = np.asarray(
                            gate_to_mask(g, df, gates,
                                         channel_labels=ch_labels),
                            dtype=bool)
                    mask &= m
                except Exception as exc:  # noqa: BLE001 - the gate is recorded as skipped and the population is not exported
                    # A gate that can't be evaluated must NOT be silently dropped:
                    # exporting the un-restricted SUPERSET would corrupt the .fcs.
                    # Signal failure so the caller SKIPS this population entirely.
                    skipped.append((g.get('name') or cur,
                                    f'{type(exc).__name__}: {exc}'))
                    return None
            return mask

        # The masks are evaluated on the display data (where the gates
        # live); the FILES get compensated linear values with each
        # parameter's $PnR (population_export_frame) -- display values
        # would be transformed again by any re-import.
        from .fcs_export import (
            export_populations,
            population_export_frame,
            source_keywords,
        )
        # Each sample's files say the fixes applied to that sample's results.
        fixes = {n: corrections_for(self, [n]) for n in names}

        def work(job):
            # Ranges are kept PER population: one taken from the data (a
            # column with no source $PnR) fits only that population's values.
            paths, dropped, written, fresh = [], [], [], []
            todo = [(n, s, gates, gid, g) for n, s, _df, gates, _ac in jobs
                    for gid, g in gates.items()
                    if g.get('kind') != 'autoclean']
            step = 0
            for n, s, df, gates, cached in jobs:
                # df is the data the cached masks were checked against.
                pops, pop_ranges = {}, {}
                ac_masks = dict(cached)
                ch_labels = ac_labels[n]
                for gid, g in gates.items():
                    if g.get('kind') == 'autoclean':
                        continue
                    label = g.get('name') or f"{g.get('kind', 'gate')}_{gid}"
                    job.progress(step, len(todo) + 1,
                                 f"Export populations: {n}, {label}…")
                    step += 1
                    m = _cumulative_mask(gid, gates, df, ac_masks, ch_labels)
                    if m is None:
                        continue             # a gate in the chain failed → skip
                    if m.any():
                        pops[label], pop_ranges[label], lost = (
                            population_export_frame(s, m))
                        dropped += [c for c in lost if c not in dropped]
                fresh.append((n, df, gates,
                              {gid: m for gid, m in ac_masks.items()
                               if gid not in cached}))
                if not pops:
                    continue
                dest = (os.path.join(out, re.sub(r'[^A-Za-z0-9._-]+', '_',
                                                 n).strip('_') or 'sample')
                        if all_samples else out)
                os.makedirs(dest, exist_ok=True)
                labels = export_labels[n]
                keywords, voltages = source_keywords(s)   # $TIMESTEP, $DATE, $PnV…
                paths += export_populations(pops, dest, channel_labels=labels,
                                            population_ranges=pop_ranges,
                                            keywords=keywords,
                                            voltages=voltages,
                                            corrections=fixes[n])
                written.append(n)
            return (paths or None), dropped, written, fresh

        def done(res):
            paths, dropped, written, fresh = res
            for n, df, gates, masks in fresh:
                self._autoclean_store_masks(n, df, gates, masks)
            if paths is None:
                extra = (f" ({len(skipped)} skipped — gate evaluation failed)"
                         if skipped else "")
                self.status_var.set("No non-empty populations to export."
                                    + extra)
                return
            self._audit('population.export_fcs', path=out,
                        files=list(paths), samples=written)
            where = (f"{len(jobs)} sample folders in {out}" if all_samples
                     else out)
            msg = (f"Exported {len(paths)} population FCS file(s) to {where} "
                   "(compensated linear values)")
            if dropped:
                msg += f"  Not exported (no FCS values): {', '.join(dropped)}."
            if skipped:
                # Never let a skipped (superset-risk) population pass unnoticed.
                msg += (f"  ⚠ {len(skipped)} skipped — gate evaluation failed")
            self.status_var.set(msg)

        def failed(exc):
            show_error(self, "Export failed",
                       "The populations could not be exported.", exc)

        self.run_job(work, on_done=done, on_error=failed,
                     text="Exporting populations…",
                     on_cancel=lambda: self.status_var.set(
                         "Population export canceled; the samples already "
                         "written keep their files." if all_samples else
                         "Population export canceled before any file was "
                         "written."))

    def _export_populations_fcs_all(self):
        """File, Export, Populations, all samples (FCS)."""
        self._export_populations_fcs(all_samples=True)

    def _export_population_fcs(self, name, gid):
        """Write the events inside a population (the gate's cumulative mask) to
        a standalone .fcs, re-importable in FlowJo / FCS Express: the
        compensated LINEAR values, with each parameter's $PnR. (Not the raw
        detectors -- UNcompensated, and with no $SPILL to compensate them --
        nor the display coordinates, which a re-import would transform
        again.) The mask and the file are made off the window thread."""
        import copy

        from .autoclean import autoclean_keep_mask
        from .fcs_export import (
            population_export_frame,
            source_keywords,
            write_fcs,
        )
        from .gate_eval import cumulative_gate_mask
        s = self._samples.get(name)
        gates = self._sample_gates.get(name, {})
        if s is None or gid not in gates:
            self.status_var.set("Select a gated population to export.")
            return
        own = dict(self._channel_labels)
        own.update(getattr(s, 'channel_labels', {}) or {})
        labels = self._export_channel_labels(s, own)
        ch_labels = sample_channel_labels(self._channel_labels, s)
        pop = self._population_path(
            gates, gid, transforms=self._display_transforms(name))
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', f"{name}_{pop}").strip('_')
        path = filedialog.asksaveasfilename(
            parent=self, title="Export population as FCS",
            defaultextension='.fcs', initialfile=f"{safe}.fcs",
            filetypes=[('FCS', '*.fcs'), ('All files', '*.*')])
        if not path:
            return
        gates = copy.deepcopy(gates)
        fixes = corrections_for(self, [name])
        cached = self._autoclean_cached_masks(name)
        data = s.data

        def work(job):
            # Reuse the cached auto-clean masks on the chain; compute (and
            # hand back for the cache) only the ones that aren't cached.
            ac_masks, fresh = dict(cached), {}
            for cur in lineage(gates, gid):
                g = gates[cur]
                if g.get('kind') == 'autoclean' and cur not in ac_masks:
                    ac_masks[cur] = fresh[cur] = np.asarray(
                        autoclean_keep_mask(g, data, channel_labels=ch_labels),
                        dtype=bool)
            mask = np.asarray(cumulative_gate_mask(gates, gid, data,
                                                   overrides=ac_masks,
                                                   channel_labels=ch_labels),
                              dtype=bool)
            if not mask.any():
                return None, fresh
            job.check()
            export_df, ranges, dropped = population_export_frame(s, mask)
            job.check()
            keywords, voltages = source_keywords(s)    # $TIMESTEP, $PnV…
            written = write_fcs(export_df, path, channel_labels=labels,
                                ranges=ranges, keywords=keywords,
                                voltages=voltages, corrections=fixes)
            return (written, dropped), fresh

        def done(res):
            res, fresh = res
            self._autoclean_store_masks(name, data, gates, fresh)
            if res is None:
                self.status_var.set(
                    "That population is empty — nothing to export.")
                return
            written, dropped = res
            self._audit('population.export_fcs', sample=name, population=pop,
                        n_events=written, path=path)
            self.status_var.set(
                f"Exported {written:,} events of '{pop}' → "
                f"{os.path.basename(path)} (compensated linear values)"
                + (f"  Not exported (no FCS values): {', '.join(dropped)}."
                   if dropped else ''))

        def failed(exc):
            show_error(self, "Export FCS",
                       "The FCS files could not be written.", exc)

        self.run_job(work, on_done=done, on_error=failed,
                     text=f"Exporting {pop}…")
