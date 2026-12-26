"""Background clustering / embedding orchestration and busy indicator.

Self-contained slice of ViewGateEditorWindow (see editor_base.EditorMixin).
"""
from __future__ import annotations

import tkinter as tk

import numpy as np

from .editor_base import EditorMixin


def _log_note(head, counts, tail):
    """Status text naming how many events per channel have no value."""
    if not counts:
        return ''
    return head + ', '.join(f"{ch} {n:,} events"
                            for ch, n in counts.items()) + tail


def label_run_outcome(before, df, col):
    """How one clustering call left label column ``col`` of ``df``.

    ``before`` is ``df[col].to_numpy()`` taken just before the call, or None
    when the column did not exist. Returns 'skipped' when the call wrote
    nothing, 'new' for a first labelling, 'same' when it rewrote identical
    labels (a seeded re-run), else 'changed'.

    run_flowsom and run_leiden return without writing when there are too few
    finite events or no usable channels; FlowSOM needs grid x grid events, so
    a 60-event sample on the default 10x10 grid writes nothing and must not be
    reported as done. A skip also leaves an older column in place, so presence alone
    cannot tell a skip from a run. The methods assign a fresh array to the
    column; a skipped call leaves the array we read before untouched, so
    memory shared with ``before`` means nothing was written."""
    if col not in df.columns:
        return 'skipped'
    after = df[col].to_numpy()
    if before is None:
        return 'new'
    if np.may_share_memory(before, after):
        return 'skipped'
    return 'same' if np.array_equal(before, after) else 'changed'


class ComputeMixin(EditorMixin):
    """Launch and finalise clustering / embedding jobs off the UI thread, with a modal busy indicator and channel-transform application."""

    # Label column each clustering method writes.
    _CLUSTER_LABEL_COLUMN = {'phenograph': 'cluster', 'leiden': 'leiden',
                             'flowsom': 'flowsom_meta'}

    def _cluster_label_column(self, method):
        return self._CLUSTER_LABEL_COLUMN.get(method, 'flowsom_meta')

    def _reset_population_names(self, col, samples):
        """Reset the populations of label column ``col`` on ``samples`` to
        their default names, and drop the stored phenotype names for 'cluster'.
        Returns the samples where a name was actually reset.

        Cluster ids are size ranks of one run, not identities: after a re-run
        on other markers, PhenoGraph's 'Cluster 0' goes from all 120 cells of
        one planted group to 41 + 28 cells of the two others, yet would keep
        the user's name for the old cells. Names given to the previous partition
        therefore cannot carry over to a different one.

        The same reset goes into every saved undo and redo state. Undo
        restores gates, not the label column, so a state saved before the run
        put the old names back on the new partition: two naming steps, a
        re-run, and the second Ctrl+Z restored the first name."""
        reset = [name for name in samples
                 if self._reset_names_in(self._sample_gates,
                                         self._cluster_labels, col, name)]
        for snap in [*self._undo_stack, *self._redo_stack]:
            if 'barrier' in snap:
                continue
            for name in samples:
                self._reset_names_in(snap['gates'], snap['cluster_labels'],
                                     col, name)
        return reset

    def _reset_names_in(self, sample_gates, cluster_labels, col, name):
        """Reset sample ``name``'s populations of ``col`` to their default
        names in one gate state: the live one or a saved undo / redo state.
        True when a name changed."""
        from .cluster_labels import cluster_label
        hit = False
        if col == 'cluster':
            stored = cluster_labels.pop(name, None) or {}
            hit = any(str(v) != cluster_label(k) for k, v in stored.items())
        for g in sample_gates.get(name, {}).values():
            if col == 'cluster' and g.get('kind') == 'cluster':
                default = cluster_label(g.get('cluster_id'))
            elif g.get('kind') == 'category' and g.get('channel') == col:
                default = self._population_label(col, g.get('value'))
            else:
                continue
            if g.get('name') != default:
                g['name'] = default
                hit = True
        return hit

    def _prune_stale_populations(self, col, samples):
        """Remove the populations of label column ``col`` on ``samples`` whose
        id no longer occurs in that column. Returns (removed, kept): the count
        removed, and for each stale population left in place because other
        gates refer to it, ``(sample, population name, users)`` where users
        says which gates ('parent of …', 'used by boolean …').

        Without this, a re-run with fewer clusters (12, then 8) leaves
        'Cluster 8' to 'Cluster 11' in the tree, selecting nothing. Only the
        importer's own gates are candidates: 'cluster' gates for 'cluster',
        else 'category' gates on ``col``. One that another gate refers to
        stays: as the parent of a child gate (removing it would orphan the
        child) or as a boolean gate's operand (a missing operand silently
        changes the boolean: skipped, 'Cluster 11 AND CD1+' becomes all of
        CD1+, 12 events to 200; failed closed, AND, OR and NOT all become
        empty)."""
        def ours(g):
            if col == 'cluster':
                return g.get('kind') == 'cluster'
            return g.get('kind') == 'category' and g.get('channel') == col

        key = 'cluster_id' if col == 'cluster' else 'value'
        removed, kept = 0, []
        for name in samples:
            live = set(self._sample_cluster_ids(name) if col == 'cluster'
                       else self._sample_label_values(name, col,
                                                      include_sentinel=True))
            gates = self._sample_gates.get(name, {})
            stale = [gid for gid, g in gates.items()
                     if ours(g) and g.get(key) not in live]
            for gid in stale:
                users = (
                    [f"parent of '{g.get('name', o)}'"
                     for o, g in gates.items() if g.get('parent_id') == gid]
                    + [f"used by {g.get('kind', 'gate')} '{g.get('name', o)}'"
                       for o, g in gates.items()
                       if gid in (g.get('operands') or [])])
                if users:
                    kept.append((name, gates[gid].get('name', gid),
                                 ', '.join(users)))
                else:
                    removed += self._purge_gate_subtree(name, gid)
        return removed, kept

    @staticmethod
    def _recorded_method(rec, ch):
        """The transform method a sample's ``data_transforms`` records for
        `ch` ('linear' when it records none; 'unknown' for a column whose
        transform cannot be known, see pipeline.UNKNOWN_SPEC)."""
        return (rec.get(ch) or {}).get('method', 'linear')

    @staticmethod
    def _default_method(sample, ch):
        """The loader's convention for `ch`: logicle on fluor channels,
        linear elsewhere -- what the editor shows for a column whose own
        transform is unknown (as 2.6.1 showed it)."""
        fluor = getattr(sample, 'fluor_channels', []) or []
        return 'logicle' if ch in fluor else 'linear'

    def _seed_method(self, sample, rec, ch):
        """What a column of `sample` seeds the editor with: its recorded
        method, or the default when that is unknown -- an unknown column must
        never put the editor (and every other sample) on 'unknown'."""
        m = self._recorded_method(rec, ch)
        return self._default_method(sample, ch) if m == 'unknown' else m

    def _adopt_sample_transforms(self, sample, first):
        """Make a newly loaded sample and ``_channel_transform`` agree.

        ``_channel_transform`` is what the axes invert and what the Transform
        editor shows; the sample's ``data_transforms`` is what its values
        actually carry. The FIRST sample seeds the editor from its record. A
        LATER one is put on the transforms currently in effect — the loader
        always applies logicle, so without this a sample loaded after a
        Transform-editor change would stay logicle while the editor displayed
        (and later inverted) it as the new method. Columns the editor has not seen yet
        take the sample's own transform. A sample without a record (not a
        FlowSample) keeps the loader's convention: logicle on fluor channels.
        A column whose transform is unknown seeds the default and is never
        re-transformed (see _conform_sample_transforms)."""
        rec = getattr(sample, 'data_transforms', None)
        cols = list(sample.data.columns)
        if rec is None:
            if first:
                self._channel_transform = {
                    c: self._default_method(sample, c) for c in cols}
            return
        if first:
            self._channel_transform = {
                c: self._seed_method(sample, rec, c) for c in cols}
        else:
            for c in cols:
                self._channel_transform.setdefault(
                    c, self._seed_method(sample, rec, c))
        # The first sample too: the editor names a method and inverts its
        # axes with that method's DEFAULT parameters, so a record with other
        # ones (a library export on asinh cofactor 5) must be put on them.
        self._conform_sample_transforms(sample)

    def _conform_sample_transforms(self, s):
        """Put every channel of sample `s` on the transform
        ``_channel_transform`` names -- that method with its default
        parameters, which is what the axes invert -- undoing the transform its
        data carries first (so its record and the editor agree). Comparing
        the method alone kept a cofactor-5 asinh sample beside cofactor-150
        ones: the same events displayed at median 4.452 against 1.155, and
        the Expression window pooled both into one violin. No-op for a
        sample without a ``data_transforms`` record, and for a column whose
        transform is unknown: it cannot be undone, so it stays as stored.
        Returns the channels it changed."""
        from .channel_transforms import transform_params, transform_spec

        def _params(spec):
            p = transform_params(spec)
            return {} if p.get('method', 'linear') == 'linear' else p
        rec = getattr(s, 'data_transforms', None)
        if rec is None:
            return []
        by_method = {}
        for ch in s.data.columns:
            have = self._recorded_method(rec, ch)
            want = self._channel_transform.get(ch)
            if want is None or have == 'unknown':
                continue
            if _params(rec.get(ch)) != _params(transform_spec(want)):
                by_method.setdefault(want, []).append(ch)
        for method, chans in by_method.items():
            s.retransform(chans, method=method)
        live = [n for n, smp in self._samples.items() if smp is s]
        if by_method and live:
            self._data_changed(live)
        return [c for chans in by_method.values() for c in chans]

    @staticmethod
    def _restore_sample_transforms(s, saved):
        """Put sample `s` back on the transforms a session saved for it
        (`saved`, a ``data_transforms`` dict: no entry = linear), undoing what
        its data carries first. A sidecar sample already matches; a sample
        reloaded from its raw FCS arrives on the loader's logicle. No-op for a
        sample without a record, and for a column whose transform is unknown
        on either side (nothing can be converted to or from it). Returns the
        channels it changed."""
        from .sample_prep import restore_sample_transforms
        return restore_sample_transforms(s, saved)

    def _log_would_drop(self, new_methods):
        """``{channel: (n_events, n_total)}`` for each channel `new_methods`
        moves onto 'log' whose loaded samples hold events at or below zero
        (compensated linear value). 'log' gives those events no value (NaN),
        and nothing brings them back: switching the channel away again
        inverts NaN to NaN, and the session sidecar saves it. Measured on a
        compensated channel with half its events negative: logicle -> log ->
        logicle left 7,525 of 30,000 events as NaN, out of every gate."""
        from .channel_transforms import UnknownScaleError, inverse_transform_values, linear_values
        out = {}
        for ch, m in new_methods.items():
            if m != 'log' or self._channel_transform.get(ch) == 'log':
                continue
            bad = total = 0
            for s in self._samples.values():
                if ch not in s.data.columns:
                    continue
                if getattr(s, 'data_transforms', None) is None:
                    # No record: the editor's map says what it carries, as
                    # in _apply_channel_transforms.
                    lin = inverse_transform_values(
                        np.asarray(s.data[ch].values, dtype=float),
                        method=self._channel_transform.get(ch, 'linear'))
                else:
                    try:
                        lin = linear_values(s, ch)
                    except UnknownScaleError:
                        continue          # left as stored, never re-transformed
                bad += int((lin <= 0).sum())
                total += int(lin.size)
            if bad:
                out[ch] = (bad, total)
        return out

    def _apply_channel_transforms(self, new_methods):
        """Re-transform channels across ALL loaded samples by inverting each
        channel's current transform and applying the new one (so no
        re-compensation is needed). The (pure) transforms run off the Tk thread
        and only the resulting column arrays are written to ``s.data`` on the Tk
        thread in on_done — no freeze, no cross-thread write race. Sets its own
        status."""
        from .channel_transforms import (
            guessed_spec,
            inverse_transform_values,
            is_guessed_spec,
            is_unknown_spec,
            to_linear,
            transform_spec,
            transform_values,
        )
        changed = {c: m for c, m in new_methods.items()
                   if m != self._channel_transform.get(c, 'linear')}
        if not changed:
            self.status_var.set("No transform changes.")
            return
        samples = list(self._samples.items())     # (name, sample) refs
        old_transforms = dict(self._channel_transform)
        # A column whose transform is unknown cannot be undone: it stays as
        # stored, and the status says which.
        as_stored = sorted({f"{name}: {ch}" for name, s in samples
                            for ch in changed
                            if is_unknown_spec((getattr(
                                s, 'data_transforms', None) or {}).get(ch))})

        def _work():
            out = {}
            for name, s in samples:
                cols = set(s.data.columns)
                rec = getattr(s, 'data_transforms', None)
                for ch, new_m in changed.items():
                    if ch not in cols or is_unknown_spec((rec or {}).get(ch)):
                        continue
                    # The sample's own record says what its values carry,
                    # parameters included (an asinh cofactor-5 channel undone
                    # with the default 150 is wrong); the editor's map stands
                    # in for a sample without one.
                    vals = np.asarray(s.data[ch].values, dtype=float)
                    if rec is not None:
                        lin = to_linear(vals, rec.get(ch))
                    else:
                        lin = inverse_transform_values(
                            vals,
                            method=old_transforms.get(ch, 'linear'))
                    out[(name, ch)] = transform_values(lin, method=new_m)
            return out

        def _done(out):
            # Events 'log' leaves without a value (NaN, from a value <= 0),
            # counted going onto log and coming off it: inverting NaN gives
            # NaN, so the new method cannot bring them back either.
            to_log, from_log = {}, {}
            for (name, ch), arr in out.items():
                s = self._samples.get(name)
                if s is not None and ch in s.data.columns:
                    n_nan = int(np.isnan(arr).sum())
                    tally = (to_log if changed[ch] == 'log' else from_log
                             if self._channel_transform.get(ch) == 'log'
                             else None)
                    if n_nan and tally is not None:
                        tally[ch] = tally.get(ch, 0) + n_nan
                    s.data[ch] = arr
                    rec = getattr(s, 'data_transforms', None)
                    if rec is not None:
                        new_m = changed[ch]
                        was_guess = is_guessed_spec(rec.get(ch))
                        rec = {k: v for k, v in rec.items() if k != ch}
                        if was_guess:          # from guessed linear values
                            rec[ch] = guessed_spec(transform_spec(new_m))
                        elif new_m != 'linear':
                            rec[ch] = transform_spec(new_m)
                        s.data_transforms = rec
            self._channel_transform.update(changed)
            # A sample that finished loading while this ran was not in the
            # snapshot; bring it onto the new transforms too.
            snap = {name for name, _s in samples}
            for name, s in list(self._samples.items()):
                if name not in snap:
                    self._conform_sample_transforms(s)
            # Columns were rewritten in place: nothing cached may survive.
            self._data_changed({name for name, _ch in out} | (
                set(self._samples) - snap))
            self._audit('transform', n_channels=len(changed),
                        changes=dict(changed.items()))
            self._undo_barrier("the transform change of "
                               + ', '.join(sorted(changed)))
            self.status_var.set(
                f"Re-transformed {len(changed)} channel(s). Gates on those "
                "channels may need re-checking."
                + (f"  Left as stored (scale unknown): {', '.join(as_stored)}."
                   if as_stored else '')
                + _log_note("  No log value (≤ 0, out of every gate): ",
                            to_log, '.')
                + _log_note("  Still without a value since log: ", from_log,
                            " (reload those samples to recover them)."))
            self._schedule_replot(0)

        self.run_async(_work, on_done=_done,
                       busy_msg=f"Re-transforming {len(changed)} channel(s)…")

    def _refresh_channel_choices(self):
        """Rebuild the axis/colour combo value lists from the union of
        columns across all loaded samples (so freshly-added cluster / UMAP /
        flowsom columns become selectable), preserving current selections."""
        cols = list(self._channels)
        seen = set(cols)
        for s in self._samples.values():
            df = getattr(s, 'data', None)
            if df is None:
                continue
            for c in df.columns:
                if c not in seen:
                    seen.add(c)
                    cols.append(c)
        # A corrected column's kept original (fixes) is the record of what
        # it was, not a channel to plot.
        from .result_stamp import is_original_column
        cols = [c for c in cols if not is_original_column(c)]
        self._channels = cols
        disp = [self._fmt_channel(c) for c in cols]
        self._xy_choices = disp
        self._color_choices = ['By sample', 'By density'] + disp
        self.x_combo['values'] = disp
        self.y_combo['values'] = disp
        self.color_combo['values'] = self._color_choices

    def _begin_busy(self, msg=None):
        """Show the animated 'working' bar in the status bar (+ optional
        message). Call from the Tk thread when a long job starts."""
        if msg:
            self.status_var.set(msg)
        try:
            self._busy_bar.grid()
            self._busy_bar.start(12)
        except tk.TclError:
            pass

    def _busy(self, msg):
        """Thread-safe phase update: marshal a status message onto the Tk
        thread (the animated bar keeps moving meanwhile)."""
        try:
            self.after(0, lambda m=msg: self.status_var.set(m))
        except Exception:  # noqa: BLE001 - window may already be closed
            pass

    def _end_busy(self):
        """Stop + hide the working bar (call from the Tk thread)."""
        try:
            self._busy_bar.stop()
            self._busy_bar.grid_remove()
        except tk.TclError:
            pass

    def run_async(self, work, on_done=None, on_error=None, busy_msg=None):
        """Run ``work()`` off the Tk thread with the busy bar showing, then
        deliver its result to ``on_done`` (or the exception to ``on_error``) on
        the Tk thread and hide the bar. The one editor-wide way to keep a heavy
        op from freezing the UI — see :mod:`openflo.async_task`. Without
        ``on_error`` the exception goes to the editor's error window and the
        problem report (``openflo.errors.report``).

        Each job is counted in ``_session_jobs`` until its result has been
        delivered: its ``on_done`` may look samples up by name and write into
        them, so Close and Open session wait for it
        (SessionMixin._session_busy_reason)."""
        from .async_task import run_async as _run_async
        if busy_msg is not None:
            self._begin_busy(busy_msg)
        jobs = self.__dict__.setdefault('_session_jobs', {})
        token = object()
        jobs[token] = busy_msg

        def _finally():
            jobs.pop(token, None)
            if busy_msg is not None:
                self._end_busy()

        def _err(exc):
            if on_error is not None:
                on_error(exc)
            else:
                from .errors import report
                report(self, exc)

        return _run_async(self, work, on_done=on_done, on_error=_err,
                          on_finally=_finally)

    def run_job(self, work, on_done=None, text="Working…", on_error=None,
                on_cancel=None):
        """Run ``work(job)`` off the Tk thread with its progress and a Cancel
        button in the status bar (see :class:`openflo.async_task.BusyStrip`);
        ``on_done(result)`` runs on the Tk thread. One job at a time: while
        one runs, another is refused with a status message (None returned).
        ``on_error`` and ``on_cancel`` default to a status-bar message."""
        strip = self._job_strip
        if strip.running:
            self.status_var.set(f"Still working ({strip.text.rstrip('…')}): "
                                "wait for it to finish, or press Cancel.")
            return None

        def _err(exc):
            if on_error is not None:
                on_error(exc)
            else:
                self.status_var.set(f"Error: {type(exc).__name__}: {exc}")

        def _cancelled():
            if on_cancel is not None:
                on_cancel()
            else:
                self.status_var.set("Canceled.")

        return strip.run(work, on_done=on_done, on_error=_err,
                         on_cancel=_cancelled, text=text)

    def _finish_clustering(self, method, emb_prefix, targets, outcome=None,
                           embedded=None, channels=None, settings=None):
        """Import, audit and report a finished run. ``outcome`` maps each
        sample to its :func:`label_run_outcome`; without it a sample counts as
        clustered when it carries the label column. ``embedded`` lists the
        samples whose embedding this run wrote; without it a clustered sample
        counts as embedded when it carries the embedding column. ``channels``
        are the ones clustered on (None: the sample's fluorescence channels);
        each column the run wrote is stamped with them (result_stamp).
        ``settings`` (k, resolution, ...) go into the audit entry, which the
        session keeps and the Methods paragraph reads."""
        self._end_clustering_busy()
        self._clustering_invalidate(targets, outcome, embedded)
        col = self._cluster_label_column(method)
        outcome = outcome or {}
        done, skipped, why = self._clustering_split(method, col, targets,
                                                    outcome)
        if not done:
            # Nothing was clustered: no import, no audit (so nothing reaches
            # the Methods paragraph), and no claim that the run is done.
            self._schedule_replot(0)
            self.status_var.set(
                f"{method} produced no labels on {', '.join(skipped)}: "
                f"{why}. Nothing was imported.")
            return
        changed = [n for n in done if outcome.get(n) == 'changed']
        reset = self._reset_population_names(col, changed)
        # One undo step for the prune and the import (with only the import's
        # own checkpoint, taken after the prune, Ctrl+Z would never bring
        # pruned populations back). It is taken AFTER the name reset: undo restores
        # gates, not the label column, so restoring the names would put the
        # old partition's names on the new partition's cells.
        self._checkpoint()
        pruned, kept = self._prune_stale_populations(col, changed)
        self._import_populations(col)
        # Switch to the embedding axes, and audit the embedding, only where
        # this run wrote it (an uninstalled optional backend silently writes
        # nothing, and an earlier run's columns may still be there).
        if embedded is None:
            embedded = [n for n in done if emb_prefix and
                        f'{emb_prefix}1' in self._samples[n].data.columns]
        embedded = [n for n in done if n in embedded]
        self._stamp_clustering(method, emb_prefix, done, embedded, channels)
        if emb_prefix and embedded:
            self._show_embedding_axes(emb_prefix, col, embedded)
        self._schedule_replot(0)
        self._audit('cluster', method=method, column=col,
                    n_samples=len(done), samples=list(done),
                    embedding=(emb_prefix if emb_prefix and embedded
                               else 'none'),
                    **dict(settings or {}))
        self.status_var.set(self._clustering_message(
            method, col, done, skipped, why, reset, pruned, kept))

    def _clustering_invalidate(self, targets, outcome, embedded):
        """Drop the stale display work of the samples a finished run wrote
        into, and refresh the channel choices for its new columns."""
        # The run wrote label/embedding columns into these samples off the Tk
        # thread: their cached display work is stale. Only the samples it
        # wrote a column into lose what batch normalization kept for its
        # undo; a skipped one (no labels, no embedding) holds what it had.
        live = [n for n in targets if n in self._samples]
        self._data_changed(live, keep_batch_norm=True)
        self._batch_norm_invalidate(
            live if outcome is None else
            [n for n in live if outcome.get(n) != 'skipped'
             or n in (embedded or ())])
        self._refresh_channel_choices()

    def _clustering_split(self, method, col, targets, outcome):
        """``(done, skipped, why)``: the loaded targets the run labelled in
        ``col`` (not skipped by ``outcome``), the other loaded ones, and the
        reason given for those."""
        done = [n for n in targets
                if n in self._samples and col in self._samples[n].data.columns
                and outcome.get(n) != 'skipped']
        skipped = [n for n in targets if n in self._samples and n not in done]
        why = ("too few finite events or no usable channels"
               + (" (FlowSOM needs at least grid × grid events)"
                  if method == 'flowsom' else ''))
        return done, skipped, why

    def _show_embedding_axes(self, emb_prefix, col, embedded=()):
        """Show the run's embedding: a dot plot of its first two axes on a
        linear scale, colored by the label column. A 3-component one also
        opens Analyze > 3D plot on the active (else first embedded) sample,
        colored by the same labels."""
        self.mode_var.set('dot')
        # Embedding coordinates are abstract → force a LINEAR axis scale
        # (the global default is log, tuned for fluorescence intensity).
        third = [n for n in embedded if n in self._samples
                 and f'{emb_prefix}3' in self._samples[n].data.columns]
        for i in ((1, 2, 3) if third else (1, 2)):
            self._channel_scale[f'{emb_prefix}{i}'] = 'linear'
        self.x_combo.set(self._fmt_channel(f'{emb_prefix}1'))
        self.y_combo.set(self._fmt_channel(f'{emb_prefix}2'))
        self.color_combo.set(self._fmt_channel(col))
        if third:
            name = self._active_sample if self._active_sample in third else third[0]
            self._open_view3d_on(name, [f'{emb_prefix}{i}' for i in (1, 2, 3)],
                                 color_column=col)
        else:
            # A 2-component run removes an earlier UMAP3: an open 3D plot
            # showing it picks its axes again.
            win = (self.__dict__.get('_tool_windows') or {}).get('view3d')
            if win is not None and win.winfo_exists():
                win.columns_changed()

    @staticmethod
    def _clustering_message(method, col, done, skipped, why, reset, pruned,
                            kept):
        """The status line after a run that labelled ``done``: what was
        imported, then any skipped samples, reset names, removed and kept
        populations."""
        msg = (f"{method} done on {len(done)} sample(s) — "
               f"populations imported from '{col}'. Toggle them in the tree.")
        if skipped:
            msg += f" No labels on {', '.join(skipped)}: {why}."
        if reset:
            msg += (f" The {col} ids changed on {', '.join(reset)}, so the "
                    "previous run's population names were reset.")
        if pruned:
            msg += (f" Removed {pruned} {col} population(s) whose id no "
                    "longer occurs.")
        if kept:
            msg += (f" Kept {len(kept)} empty {col} population(s) that other "
                    "gates use: "
                    + '; '.join(f"'{gname}' in {n}, {users}"
                                for n, gname, users in kept) + ".")
        return msg

    def _stamp_clustering(self, method, emb_prefix, done, embedded,
                          channels=None):
        """Stamp the label columns of ``done`` and the embedding columns of
        ``embedded`` as made now. The whole sample is clustered (no gate), and
        embedded, on ``channels`` or, for None, FlowSample's default (one
        channel per marker, default_cluster_channels)."""
        from .channel_roles import default_cluster_channels
        from .result_stamp import stamp_columns
        cols = (['flowsom', 'flowsom_meta'] if method == 'flowsom'
                else [self._cluster_label_column(method)])
        for n in done:
            s = self._samples[n]
            used = list(channels or default_cluster_channels(
                getattr(s, 'fluor_channels', None)))
            stamp_columns(s, [c for c in cols if c in s.data.columns],
                          f'cluster.{method}', used)
            if emb_prefix and n in embedded:
                stamp_columns(s, [f'{emb_prefix}{i}' for i in (1, 2, 3)
                                  if f'{emb_prefix}{i}' in s.data.columns],
                              f'embed.{emb_prefix.lower()}', used)

    def _end_clustering_busy(self):
        """A clustering run is over: clear its busy state, stop the busy
        bar and hide its Cancel button."""
        self._clustering_busy = False
        self._end_busy()
        btn = self.__dict__.get('_cluster_cancel_btn')
        if btn is not None:
            try:
                btn.grid_remove()
            except tk.TclError:
                pass

    def _clustering_error(self, exc, started=None):
        """A clustering run failed. ``started`` are the samples it reached
        (None: unknown, every sample)."""
        self._end_clustering_busy()
        # A failed run may have written some columns before it stopped, but
        # only into the samples it reached: the others keep what batch
        # normalization kept for its undo.
        self._data_changed(keep_batch_norm=True)
        self._batch_norm_invalidate(
            list(self._samples) if started is None else
            [n for n in started if n in self._samples])
        self.status_var.set(f"Clustering failed: {exc}")

    def _start_embedding(self, name, df, chans, methods, cap):
        """Background-run the chosen embeddings and show the result grid. The
        array extraction happens in the worker, not on dialog open."""
        if getattr(self, '_dr_running', False):
            return
        self._dr_running = True

        def _work():
            from .dr_compare import run_embeddings
            X = df[chans].to_numpy(dtype=float)
            color = (df['cluster'].to_numpy()
                     if 'cluster' in df.columns else None)
            res = run_embeddings(X, methods=tuple(methods), seed=42,
                                 max_points=cap)
            res['_color'] = color
            return res

        def _done(out):
            self._dr_running = False
            coords = out.get('coords', {})
            idx = out.get('index')
            color = out.get('_color')
            if not coords:
                self.status_var.set("Embedding comparison produced no result.")
                return
            col = color[idx] if (color is not None and idx is not None) else None
            from matplotlib.figure import Figure
            ncol = len(coords)
            fig = Figure(figsize=(5 * ncol, 5), dpi=100)
            for i, (m, xy) in enumerate(coords.items(), 1):
                ax = fig.add_subplot(1, ncol, i)
                ax.scatter(xy[:, 0], xy[:, 1], s=3, c=col,
                           cmap='tab10' if col is not None else None,
                           alpha=0.6, linewidths=0)
                ax.set_title(m)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(f"Embedding comparison — {name}")
            fig.tight_layout()
            from .ui_figure_window import FigureWindow
            FigureWindow(self, fig, f"Embedding comparison — {name}")
            skipped = ', '.join(m for m, _ in out.get('skipped', []))
            self.status_var.set(
                f"Embedding comparison: {', '.join(coords)}"
                + (f"  (skipped: {skipped})" if skipped else "") + ".")

        def _err(exc):
            self._dr_running = False
            self.status_var.set(
                f"Embedding comparison failed: {type(exc).__name__}: {exc}")

        self.run_async(
            _work, on_done=_done, on_error=_err,
            busy_msg=f"Embedding {name} — {', '.join(methods)}… (background)")
