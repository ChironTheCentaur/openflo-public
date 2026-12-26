"""Audit-trail / provenance viewer.

Self-contained Tk window extracted from gui.py (see ui_*.py convention).
"""
from __future__ import annotations

import json
import os
import tkinter as tk
from tkinter import filedialog, ttk

from . import ui_errors
from .errors import note
from .ui_errors import show_error
from .ui_notice import report_saved
from .ui_tips import auto_tip


class AuditWindow(tk.Toplevel):
    """Read-only viewer for the analysis audit trail, with Markdown / CSV /
    JSON export. Non-modal and live: ``refresh()`` is called by the editor's
    ``_audit`` whenever a new operation is recorded while this is open."""

    def __init__(self, parent, audit_log):
        super().__init__(parent)
        self.editor = parent
        self.title("Analysis history (audit trail)")
        self.geometry("820x520")
        self._log = audit_log

        bar = ttk.Frame(self)
        bar.pack(fill='x', side='top')
        ttk.Label(bar, text="Provenance — operations in order:",
                  font='OpenFloHeading').pack(
            side='left', padx=6, pady=4)
        _am = ttk.Button(bar, text="Export Markdown…",
                         command=lambda: self._export('md'))
        _am.pack(side='right', padx=(0, 6), pady=4)
        auto_tip(_am,
                 "The audit trail as readable Markdown -- every action taken "
                 "in this session, in order. Suitable for a lab notebook or "
                 "a supplementary file.")
        _ac = ttk.Button(bar, text="Export CSV…",
                         command=lambda: self._export('csv'))
        _ac.pack(side='right', padx=(0, 4), pady=4)
        auto_tip(_ac, "The same trail as CSV, one row per action.")
        _aj = ttk.Button(bar, text="Export JSON…",
                         command=lambda: self._export('json'))
        _aj.pack(side='right', padx=(0, 4), pady=4)
        auto_tip(_aj,
                 "The trail as JSON, with full parameters -- the machine "
                 "-readable form for reproducing the analysis.")

        bar2 = ttk.Frame(self)
        bar2.pack(fill='x', side='top')
        ttk.Label(bar2, text="Compliance:", style='Muted.TLabel').pack(
            side='left', padx=6)
        _sg = ttk.Button(bar2, text="Sign & export record…",
                         command=self._sign_record)
        _sg.pack(side='left', padx=(0, 4), pady=2)
        auto_tip(_sg,
                 "Write a tamper-evident sign-off record hashing the loaded "
                 "data files and audit trail (SHA-256) so later edits can be "
                 "detected. Does not authenticate signer identity.")
        _vf = ttk.Button(bar2, text="Verify record…",
                         command=self._verify_record)
        _vf.pack(side='left', pady=2)
        auto_tip(_vf,
                 "Check a signed record against its checksum and report "
                 "whether it still matches what was signed.")

        cols = ('seq', 'time', 'action', 'details')
        widths = (40, 150, 130, 460)
        tv = ttk.Treeview(self, columns=cols, show='headings',
                          selectmode='browse')
        for c, w in zip(cols, widths, strict=True):
            tv.heading(c, text=c.capitalize())
            tv.column(c, width=w, anchor='w',
                      stretch=(c == 'details'))
        sb = ttk.Scrollbar(self, orient='vertical', command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        tv.pack(side='left', fill='both', expand=True)
        self._tv = tv
        self.refresh()

    def refresh(self, audit_log=None):
        """Reload the table from the audit log and scroll to the newest
        entry. `audit_log`, when given, replaces the log shown (the editor
        starts a new one when a session opens)."""
        if audit_log is not None:
            self._log = audit_log
        from .audit import _short
        tv = self._tv
        tv.delete(*tv.get_children())
        entries = self._log.entries()
        for e in entries:
            det = ", ".join(f"{k}={_short(v)}"
                            for k, v in e['details'].items())
            tv.insert('', 'end',
                      values=(e['seq'], e.get('time') or '',
                              e['action'], det))
        if entries:
            tv.see(tv.get_children()[-1])

    def _meta(self):
        from datetime import datetime

        from .result_stamp import app_version
        return {'openflo_version': app_version(),
                'exported': datetime.now().isoformat(timespec='seconds'),
                'operations': len(self._log)}

    def _export(self, fmt):
        if not len(self._log):
            ui_errors.showinfo("History", "Nothing to export yet.",
                                parent=self)
            return
        ext = {'md': '.md', 'csv': '.csv', 'json': '.json'}[fmt]
        ftypes = {'md': [('Markdown', '*.md')],
                  'csv': [('CSV', '*.csv')],
                  'json': [('JSON', '*.json')]}[fmt]
        path = filedialog.asksaveasfilename(
            parent=self, title="Export audit trail", defaultextension=ext,
            initialfile='audit_trail' + ext,
            filetypes=ftypes + [('All files', '*.*')])
        if not path:
            return
        encoding = 'utf-8'
        try:
            if fmt == 'md':
                text = self._log.to_markdown(meta=self._meta())
            elif fmt == 'csv':
                from .table_export import csv_encoding, csv_style, restyle_csv_text
                style = csv_style()
                text = restyle_csv_text(self._log.to_csv(), style)
                encoding = csv_encoding(style)
            else:
                text = json.dumps(
                    {'format': 'openflo-audit', 'version': 1,
                     'meta': self._meta(), 'entries': self._log.to_list()},
                    indent=2, ensure_ascii=False)
            # The CSV text already ends its lines with \r\n (csv.writer's);
            # newline='' stops Windows text mode doubling the \r.
            with open(path, 'w', encoding=encoding,
                      newline='' if fmt == 'csv' else None) as f:
                f.write(text)
        except Exception as exc:  # noqa: BLE001 - a failed export is shown in an error dialog
            show_error(self, "History", "The history could not be exported.",
                       exc, path)
            return
        report_saved(self, path, "Exported")

    # ── Compliance / sign-off ────────────────────────────────────────────
    def _sign_record(self):
        """Build an integrity manifest (data-file hashes + audit-trail hash +
        version), attach an electronic signature, and write a signed JSON
        record + a Markdown copy."""
        from datetime import datetime
        from tkinter import simpledialog

        from .compliance import (
            build_manifest,
            record_to_markdown,
            sign_manifest,
        )
        from .result_stamp import app_version
        ed = self.editor
        files = {n: getattr(ed._samples[n], 'path', '') or ''
                 for n in getattr(ed, '_sample_order', [])
                 if n in ed._samples}
        signer = simpledialog.askstring(
            "Electronic signature", "Signer (name / ID):", parent=self)
        if not signer:
            return
        meaning = simpledialog.askstring(
            "Electronic signature", "Meaning of signature:",
            initialvalue="Reviewed and approved", parent=self) or "Signed"
        now = datetime.now().isoformat(timespec='seconds')
        manifest = build_manifest(files, self._log.to_list(), app_version(),
                                  created=now)
        record = sign_manifest(manifest, signer, meaning, now)
        path = filedialog.asksaveasfilename(
            parent=self, title="Save signed compliance record",
            defaultextension='.json', initialfile='compliance_record.json',
            filetypes=[('Signed record (JSON)', '*.json')])
        if not path:
            return
        # Both texts are built before either file is opened, so the handler
        # below only sees what writing can raise.
        text = json.dumps(record, indent=2, ensure_ascii=False)
        md_text = record_to_markdown(record)
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
            md = os.path.splitext(path)[0] + '.md'
            with open(md, 'w', encoding='utf-8') as f:
                f.write(md_text)
        except (OSError, UnicodeEncodeError) as exc:  # a failed write (or text the encoder refuses) is shown in an error dialog
            show_error(self, "Compliance",
                       "The compliance record could not be written.", exc)
            return
        try:
            ed._audit('compliance.sign', signer=signer, meaning=meaning,
                      path=path)
        except Exception as exc:  # noqa: BLE001 - noted; the record is already written, only its audit-trail entry is missed
            note("recording the signature in the audit trail", exc)
        hashed = sum(1 for info in (record.get('files') or {}).values()
                     if info.get('sha256'))
        unhashed = len(files) - hashed
        count_note = (f"{hashed}/{len(files)} files hashed ({unhashed} unhashed)"
                      if unhashed else f"{hashed} files hashed")
        report_saved(self, path, f"Signed by {signer}, {count_note}:")

    def _verify_record(self):
        """Load a signed record and re-check the manifest + file hashes,
        reporting whether the signatures are still valid (tamper check)."""
        from .compliance import verify_record
        path = filedialog.askopenfilename(
            parent=self, title="Verify signed compliance record",
            filetypes=[('Signed record (JSON)', '*.json'),
                       ('All files', '*.*')])
        if not path:
            return
        try:
            with open(path, encoding='utf-8') as f:
                record = json.load(f)
            v = verify_record(record)
        except (OSError, ValueError, TypeError) as exc:  # an unreadable or malformed record is shown in an error dialog
            show_error(self, "Compliance",
                       "The compliance record could not be read.", exc, path)
            return
        lines = [f"Overall: {'VALID' if v['all_valid'] else 'INVALID / TAMPERED'}",
                 ""]
        for s in v['signatures']:
            lines.append(f"  {'✓' if s['valid'] else '✗'} {s['signer']} — "
                         f"{s['meaning']} ({s['time']})")
        bad = [n for n, ok in v['files_ok'].items() if not ok]
        if bad:
            lines.append("")
            lines.append("Changed/missing data files: " + ", ".join(bad))
        if v.get('unhashed'):
            lines.append("")
            lines.append("Unhashed data files: " + ", ".join(v['unhashed']))
        (ui_errors.showinfo if v['all_valid'] else ui_errors.showwarning)(
            "Verify compliance record", "\n".join(lines), parent=self)
