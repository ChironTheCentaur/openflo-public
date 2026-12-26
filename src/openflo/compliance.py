"""Tamper-evident sign-off records on top of the audit trail.

A lightweight integrity + electronic-signature layer in the spirit of 21 CFR
Part 11: hash the input data files and the audit trail into a **manifest**, then
attach one or more **electronic signatures** (signer, meaning, time) each bound
to the hash of that manifest. ``verify_record`` recomputes the hashes, so any
change to the data or the recorded analysis after signing is detectable.

Scope, stated honestly: this provides **tamper-evidence and attributable
sign-off**, not access control — it cannot by itself authenticate the signer's
identity (a desktop app has no trusted login), so it complements, but does not
replace, an organization's controlled-access environment. Pure stdlib.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any


def sha256_file(path, chunk=1 << 20):
    """Streaming SHA-256 hex digest of a file (or None if unreadable)."""
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(chunk), b''):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def sha256_obj(obj):
    """SHA-256 hex digest of a JSON-able object, canonicalized (sorted keys)
    so the hash is stable regardless of dict ordering."""
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      default=str).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def build_manifest(files: Mapping[str, str | None] | None,
                   audit_entries: Sequence[Any] | None, software_version: object,
                   created: str | None = None) -> dict[str, Any]:
    """Build the integrity manifest.

    ``files`` : ``{name: path}`` of the input data files (each hashed).
    ``audit_entries`` : the audit-trail list (hashed as a whole).
    Returns a dict with per-file SHA-256s, the audit hash, the software version
    and a creation timestamp — everything a signature will be bound to."""
    file_hashes = {}
    for name, path in (files or {}).items():
        if path and os.path.isfile(path):
            file_hashes[name] = {'path': path, 'sha256': sha256_file(path),
                                 'bytes': os.path.getsize(path)}
        else:
            file_hashes[name] = {'path': path or '', 'sha256': None}
    return {
        'format': 'openflo-compliance', 'version': 1,
        'created': created, 'software_version': str(software_version),
        'files': file_hashes,
        'audit_sha256': sha256_obj(audit_entries or []),
        'n_audit_entries': len(audit_entries or []),
    }


def _manifest_only(record):
    """The manifest content of a (possibly signed) record — i.e. everything a
    signature is computed over, which is the record WITHOUT its signatures."""
    return {k: v for k, v in record.items() if k != 'signatures'}


def sign_manifest(record: Mapping[str, Any], signer: object, meaning: object,
                  time: str) -> dict[str, Any]:
    """Append an electronic signature to a manifest/record. The signature
    stores the SHA-256 of the manifest content (excluding signatures) plus a
    ``signature_sha256`` binding ``signer``, ``meaning``, ``time`` and
    ``manifest_sha256`` together, so a later edit to the data/audit/version
    or to the signature fields that leaves the hashes alone is detected.
    The hashes are unkeyed: someone who edits a record and recomputes them
    is not detected (that needs a keyed or public-key signature). Returns a
    new record dict (the input is not mutated).

    SCOPE — what a signature does and does not cover. Excluding ``signatures``
    from the hash is what makes CO-SIGNING work: Bob signing must not
    invalidate Alice's signature. The cost is that the signature LIST itself is
    not integrity-protected, so **removing** a signature is not detectable —
    ``verify_record`` will report the remaining ones as valid. Altering the
    manifest, the audit trail, the version, any signed file, or a signature's
    own metadata IS detected, unless the hashes were recomputed to match.

    Closing that gap means chaining (each signature covering the manifest plus
    all prior signatures), which would invalidate every record signed to date —
    a deliberate migration, not a silent change. Documented here so the
    guarantee is not assumed to be wider than it is.
    """
    if not isinstance(record, Mapping):
        raise ValueError("Compliance record must be a mapping.")
    manifest = _manifest_only(record)
    sig_core = {'signer': str(signer), 'meaning': str(meaning), 'time': time,
                'manifest_sha256': sha256_obj(manifest)}
    sig = {**sig_core, 'signature_sha256': sha256_obj(sig_core)}
    return {**manifest, 'signatures': [*record.get('signatures', []), sig]}


def verify_record(record: Mapping[str, Any],
                  audit_entries: Sequence[Any] | None = None) -> dict[str, Any]:
    """Recompute the manifest hash and re-hash any signed files, and check
    every signature (and optional ``audit_entries``) against it. Returns::

        {manifest_sha256, signatures:[{signer, meaning, time, valid}],
         files_ok:{name: bool}, unhashed:[name, ...], audit_ok: bool|None,
         all_valid: bool}

    ``valid`` is False for a signature whose manifest hash or signature
    metadata hash no longer matches — i.e. the signed record was altered after
    signing (tamper detected). Raises ``ValueError`` for malformed records."""
    if not isinstance(record, Mapping):
        raise ValueError("Compliance record must be a JSON object.")
    raw_sigs = record.get('signatures', [])
    if not isinstance(raw_sigs, list):
        raise ValueError("Compliance record 'signatures' must be a list.")
    files_val = record.get('files')
    raw_files = {} if files_val is None else files_val
    if not isinstance(raw_files, Mapping):
        raise ValueError("Compliance record 'files' must be an object.")
    current = sha256_obj(_manifest_only(record))
    sigs = []
    for s in raw_sigs:
        if not isinstance(s, Mapping):
            raise ValueError("Each signature entry must be an object.")
        manifest_ok = s.get('manifest_sha256') == current
        sig_ok = True
        if 'signature_sha256' in s:
            sig_core = {
                'signer': s.get('signer'),
                'meaning': s.get('meaning'),
                'time': s.get('time'),
                'manifest_sha256': s.get('manifest_sha256'),
            }
            sig_ok = s.get('signature_sha256') == sha256_obj(sig_core)
        sigs.append({'signer': s.get('signer'), 'meaning': s.get('meaning'),
                     'time': s.get('time'),
                     'valid': bool(manifest_ok and sig_ok)})
    files_ok = {}
    unhashed: list[str] = []
    for name, info in raw_files.items():
        if not isinstance(info, Mapping):
            raise ValueError(f"File entry {name!r} must be an object.")
        path, want = info.get('path'), info.get('sha256')
        if path is not None and not isinstance(path, str):
            raise ValueError(f"File entry {name!r} path must be a string.")
        if not want:
            unhashed.append(str(name))
            continue
        # A file that was signed but is now missing/moved is a change the record
        # must surface — treat absence as a FAILED check (fail-closed), not a
        # silent skip. Otherwise deleting every signed file leaves files_ok empty
        # and all([]) == True would wrongly report the record as valid.
        files_ok[name] = bool(path) and os.path.isfile(path) and \
            sha256_file(path) == want
    audit_ok: bool | None = None
    if audit_entries is not None:
        audit_ok = (record.get('audit_sha256') == sha256_obj(list(audit_entries)))
    all_valid = (bool(sigs) and all(s['valid'] for s in sigs)
                 and all(files_ok.values()) and not unhashed
                 and (audit_ok is not False))
    return {'manifest_sha256': current, 'signatures': sigs,
            'files_ok': files_ok, 'unhashed': unhashed,
            'audit_ok': audit_ok, 'all_valid': all_valid}


def record_to_markdown(record: Mapping[str, Any]) -> str:
    """Human-readable compliance record (header, file hashes, signatures)."""
    out = ['# OpenFlo compliance / sign-off record', '',
           f"- **software_version**: {record.get('software_version')}",
           f"- **created**: {record.get('created')}",
           f"- **audit_sha256**: `{record.get('audit_sha256')}`",
           f"- **audit_entries**: {record.get('n_audit_entries')}", '',
           '## Data files', '',
           '| File | SHA-256 | Bytes |', '|---|---|---|']
    for name, info in (record.get('files') or {}).items():
        out.append(f"| {name} | `{info.get('sha256') or '(missing)'}` | "
                   f"{info.get('bytes', '')} |")
    out += ['', '## Electronic signatures', '']
    sigs = record.get('signatures', [])
    if sigs:
        out += ['| Signer | Meaning | Time | Manifest SHA-256 |',
                '|---|---|---|---|']
        for s in sigs:
            out.append(f"| {s.get('signer')} | {s.get('meaning')} | "
                       f"{s.get('time')} | `{s.get('manifest_sha256')}` |")
    else:
        out.append('_(unsigned)_')
    out.append('')
    return '\n'.join(out)
