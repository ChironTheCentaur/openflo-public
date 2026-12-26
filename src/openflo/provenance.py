"""Provenance & reproducibility helpers (headless, stdlib-only).

Two complementary outputs are produced from a finished analysis session:

* :func:`methods_paragraph` — a paper-ready *Methods* paragraph in prose,
  generated from an :class:`~openflo.audit.AuditLog` (or a plain list of its
  entry dicts). It names only the analytical methods that actually appear in
  the audit trail and attaches the matching literature citation for each.
* :func:`run_manifest` — a JSON-able dict capturing the runtime environment
  (OpenFlo / Python / platform versions, key scientific-stack package
  versions), the parameters of the run, and the samples it operated on. It is
  deterministic: it does **not** read the wall clock, so the caller is
  responsible for stamping the time (see ``generated_hint``).

This module is intentionally free of Tk / matplotlib / numpy imports so it can
be exercised in CI and unit tests without a display or the heavy optional
dependencies. Package version lookups go through :mod:`importlib.metadata` and
degrade to ``'unknown'`` when a package is not installed; OpenFlo's own version
is :func:`openflo.result_stamp.app_version`, the one every export reports.

Audit ``action`` strings are the ones emitted by the application, e.g.
``'sample.load'``, ``'transform'``, ``'compensate'`` / ``'cytonorm'`` /
``'unmix'``, ``'cluster'`` (with ``details['method']`` in
{phenograph, leiden, flowsom} and ``details['embedding']`` in
{UMAP, TSNE, TRIMAP, PACMAP, PHATE, none}), ``'trajectory'``, ``'calibration'``,
``'session.load'``, ``'autogate.*'``, etc.
"""
from __future__ import annotations

import importlib.metadata
import os
import platform

# OPENFLO_VERSION is importable too, through __getattr__ below.
__all__ = ["methods_paragraph", "run_manifest"]


def _version(dist):
    """``importlib.metadata.version`` that never raises; -> 'unknown'."""
    try:
        return importlib.metadata.version(dist)
    except Exception:  # noqa: BLE001 - version metadata is informational
        return "unknown"


def __getattr__(name):
    # OPENFLO_VERSION is looked up on first use, not at import: the running
    # version can ask git (a source checkout), and this module stays cheap.
    if name == "OPENFLO_VERSION":
        from .result_stamp import app_version
        return app_version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _openflo_version():
    from .result_stamp import app_version
    return app_version()


# ── citations ─────────────────────────────────────────────────────────────
# Short inline-citation strings keyed by a stable method id. These mirror the
# `references` block in CITATION.cff at the repo root.
CITATIONS = {
    "phenograph": "Levine et al., 2015",
    "umap": "McInnes et al., 2018",
    "tsne": "van der Maaten & Hinton, 2008",
    "leiden": "Traag et al., 2019",
    "flowsom": "Van Gassen et al., 2015",
    "phate": "Moon et al., 2019",
    "trimap": "Amid & Warmuth, 2019",
    "pacmap": "Wang et al., 2021",
    "logicle": "Parks et al., 2006",
    "cytonorm": "Van Gassen et al., 2020",
    "debarcode": "Zunder et al., 2015",
    "bead_normalize": "Finck et al., 2013",
    "gaussian_cleanup": "Bagwell et al., 2020",
}

# Human-readable display names for the embeddings, keyed by the lowercased
# `details['embedding']` prefix the app records.
_EMBED_NAMES = {
    "umap": "UMAP",
    "tsne": "t-SNE",
    "trimap": "TriMap",
    "pacmap": "PaCMAP",
    "phate": "PHATE",
}

# Display names for the clustering algorithms (lowercased `details['method']`).
_CLUSTER_NAMES = {
    "phenograph": "PhenoGraph",
    "leiden": "Leiden community detection",
    "flowsom": "FlowSOM",
}


def _cite(method_id):
    cit = CITATIONS.get(method_id)
    return f" ({cit})" if cit else ""


def _iter_entries(audit_entries, skipped=None):
    """Yield ``(action, details)`` tuples from an AuditLog or list of dicts.

    ``skipped`` (optional list) collects a short reason for every entry that
    could not be read. The caller is the Methods-paragraph builder, whose
    output goes into a paper: an unreadable entry means a step the user
    performed is absent from their published description of what they did, so
    it must be reportable rather than dropped in silence.
    """
    if audit_entries is None:
        return
    # AuditLog exposes .entries(); a plain list is iterated directly.
    entries = audit_entries.entries() if hasattr(audit_entries, "entries") else audit_entries
    try:
        entries = list(entries)
    except TypeError:
        if skipped is not None:
            skipped.append("audit trail is not iterable")
        return
    for e in entries:
        if not isinstance(e, dict):
            if skipped is not None:
                skipped.append(f"entry is {type(e).__name__}, not a record")
            continue
        action = str(e.get("action", "")).lower()
        details = e.get("details") or {}
        if not isinstance(details, dict):
            if skipped is not None:
                skipped.append(
                    f"{action or 'entry'}: details is "
                    f"{type(details).__name__}, not a record")
            details = {}
        yield action, details


def methods_paragraph(audit_entries, samples=None):
    """Build a paper-ready Methods paragraph from an audit trail.

    Parameters
    ----------
    audit_entries : AuditLog | list[dict] | None
        The session's audit log, or its ``.entries()`` list of
        ``{'action', 'details', ...}`` dicts.
    samples : sequence | None
        Optional sample objects/dicts (with ``name`` / ``n_events``) used only
        to phrase the opening sentence (sample & event counts). Each may be a
        mapping or an object with ``.name`` / ``.n_events`` attributes.

    Returns
    -------
    str
        A single paragraph naming only the methods that appear in the trail,
        each with its literature citation, ending with an OpenFlo + version
        attribution. Returns a minimal attribution sentence if nothing maps.
    """
    trail = _Trail()
    for action, details in _iter_entries(audit_entries,
                                         skipped=trail.unreadable):
        trail.record(action, details)

    sentences = [_opening_sentence(list(samples) if samples else [],
                                   trail.loads)]
    pre = _preprocessing_clauses(trail.flags)
    if pre:
        clause = _join_clauses(pre)
        sentences.append(clause[:1].upper() + clause[1:] + ".")
    sentences.extend(_debarcode_sentences(trail.debarcodes))
    sentences.extend(_cluster_and_embed_sentences(trail))
    if "trajectory" in trail.flags:
        sentences.append(
            "Developmental trajectories were inferred from the single-cell data."
        )
    return " ".join(sentences) + _unreadable_note(trail.unreadable)


# Audit actions that only switch a step on, each mapped to the flag it sets
# and the method id (if any) that step adds to the ordered method list.
_FLAG_ACTIONS = {
    "compensate": ("compensate", None),
    "compensation": ("compensate", None),
    "cytonorm": ("cytonorm", "cytonorm"),
    "unmix": ("unmix", None),
    "bead_normalize": ("bead_normalize", "bead_normalize"),
    "gaussian_cleanup": ("gaussian_cleanup", "gaussian_cleanup"),
    "trajectory": ("trajectory", None),
    "calibration": ("calibration", None),
}


class _Trail:
    """What the Methods paragraph needs from one walk of the audit trail."""

    def __init__(self):
        self.actions = []     # ordered, de-duplicated method ids that have prose
        self._seen = set()
        self.flags = set()    # steps that appeared at least once
        self.debarcodes = []  # details of each debarcoding run
        # Per clustering method, the distinct k and resolution values its audit
        # entries carry (entries written before these were recorded carry none).
        self.cluster_settings: dict = {}
        # Each sample's events at its last load, by name. Every load of a
        # sample is audited, and a reopened session loads each sample again
        # into the same trail: summed, the paragraph doubled its event count at
        # every reopen. An entry with no sample name counts on its own.
        self.loads: dict = {}
        self.unreadable: list[str] = []

    def add(self, mid):
        if mid and mid not in self._seen:
            self._seen.add(mid)
            self.actions.append(mid)

    def record(self, action, details):
        if action in _FLAG_ACTIONS:
            flag, mid = _FLAG_ACTIONS[action]
            self.flags.add(flag)
            self.add(mid)
        elif action == "comp.set":
            if details.get("on", True):
                self.flags.add("compensate")
        elif action == "sample.load":
            ne = details.get("n_events")
            self.loads[details.get("sample") or len(self.loads)] = (
                int(ne) if isinstance(ne, (int, float)) else 0)
            comp = details.get("compensation")
            if comp and str(comp).strip().lower() not in ("none", "false", "off"):
                self.flags.add("compensate")
        elif action == "transform":
            self._record_transform(details)
        elif action == "cluster":
            self._record_cluster(details)
        elif action == "debarcode":
            self.debarcodes.append(details)

    def _record_transform(self, details):
        # transform details carry a `changes` map {channel: method}.
        changes = details.get("changes") or {}
        methods = {str(m).lower() for m in changes.values()} if isinstance(changes, dict) else set()
        if "logicle" in methods:
            self.flags.add("logicle")
            self.add("logicle")
        for m in ("asinh", "hyperlog", "log"):
            if m in methods:
                self.flags.add(m)

    def _record_cluster(self, details):
        method = str(details.get("method", "")).lower()
        if method in _CLUSTER_NAMES:
            self.add(method)
            got = self.cluster_settings.setdefault(
                method, {"k": [], "resolution": []})
            for key in ("k", "resolution"):
                v = details.get(key)
                if (isinstance(v, (int, float)) and not isinstance(v, bool)
                        and v not in got[key]):
                    got[key].append(v)
        emb = str(details.get("embedding", "")).lower()
        if emb in _EMBED_NAMES:
            self.add(emb)


def _opening_sentence(samples, loads):
    """The sample/event accounting sentence that opens the paragraph."""
    n = len(samples) or len(loads)
    if not n:
        return f"Data were analyzed in OpenFlo (v{_openflo_version()})."
    evt = _total_events(samples) or sum(loads.values())
    if evt:
        return (f"Flow-cytometry data from {n} sample(s) "
                f"({evt:,} total events) were analyzed in OpenFlo "
                f"(v{_openflo_version()}).")
    return (f"Flow-cytometry data from {n} sample(s) were analyzed in "
            f"OpenFlo (v{_openflo_version()}).")


# The preprocessing clauses, in the order the paragraph names them: the flag
# that turns each on, its text, and the method id whose citation follows it.
_PREPROCESSING = (
    ("compensate", "spectral spillover was compensated", None),
    ("unmix", "spectral data were unmixed", None),
    ("logicle", "fluorescence channels were transformed with the logicle "
                "method", "logicle"),
    ("asinh", "channels were transformed with the inverse hyperbolic sine "
              "(arcsinh) function", None),
    ("hyperlog", "fluorescence channels were transformed with the hyperlog "
                 "method", None),
    ("log", "channels were transformed on a logarithmic scale", None),
    ("cytonorm", "batch effects were normalized with CytoNorm", "cytonorm"),
    ("bead_normalize", "mass cytometry signal drift was normalized to bead "
                       "standards over each run", "bead_normalize"),
    ("gaussian_cleanup", "events outside robust bounds on the Gaussian "
                         "discrimination parameters were excluded",
     "gaussian_cleanup"),
    ("calibration", "fluorescence intensities were converted to MESF units "
                    "by bead calibration", None),
)


def _preprocessing_clauses(flags):
    return [text + (_cite(mid) if mid else "")
            for flag, text, mid in _PREPROCESSING if flag in flags]


def _debarcode_sentences(debarcodes):
    """One sentence per distinct debarcoding setting, in first-seen order."""
    said, sentences = set(), []
    for d in debarcodes:
        sentence = _debarcode_sentence(d)
        if sentence not in said:
            said.add(sentence)
            sentences.append(sentence)
    return sentences


def _cluster_and_embed_sentences(trail):
    sentences = []
    cluster_ids = [m for m in trail.actions if m in _CLUSTER_NAMES]
    if cluster_ids:
        parts = [f"{_CLUSTER_NAMES[m]}"
                 f"{_cluster_cite(m, trail.cluster_settings.get(m))}"
                 for m in cluster_ids]
        sentences.append(f"Cells were clustered with {_join_clauses(parts)}.")
    embed_ids = [m for m in trail.actions if m in _EMBED_NAMES]
    if embed_ids:
        parts = [f"{_EMBED_NAMES[m]}{_cite(m)}" for m in embed_ids]
        sentences.append(f"Single-cell data were embedded with {_join_clauses(parts)}.")
    return sentences


def _unreadable_note(unreadable):
    """The warning appended when audit entries could not be read, else ''.

    Deliberately intrusive. This paragraph is meant to be pasted into a
    manuscript, so an unreadable audit entry - a step the user performed
    that is now missing from the description - must be impossible to
    publish without noticing. It appears only when something IS
    malformed, never in normal use.
    """
    if not unreadable:
        return ""
    one = len(unreadable) == 1
    more = f"; +{len(unreadable) - 1} more" if not one else ""
    return (f" [!] {len(unreadable)} audit entr"
            f"{'y was' if one else 'ies were'} "
            f"unreadable and {'is' if one else 'are'} "
            f"NOT described above; this Methods text may be incomplete "
            f"({unreadable[0]}{more}).")


def _debarcode_sentence(d):
    """The Methods sentence for one debarcoding run's audit details."""
    n = d.get("n_samples")
    chans = d.get("channels")
    cutoff = d.get("cutoff")
    parts = []
    if isinstance(n, int):
        parts.append(f" into {n} samples")
    if isinstance(chans, list) and chans:
        parts.append(f" on {len(chans)} barcode channels")
    tail = ""
    if isinstance(cutoff, (int, float)):
        tail = f", with a separation cutoff of {cutoff:g}"
        if d.get("second_pass"):
            tail += " after per-sample rescaling"
    return ("Pooled barcoded samples were deconvoluted by single-cell "
            f"debarcoding{_cite('debarcode')}{''.join(parts)}{tail}.")


def _cluster_cite(method, got):
    """A clustering method's citation with the settings its audit entries
    recorded: ' (Levine et al., 2015; k = 30, resolution 0.5)'. Without
    recorded settings it is the plain citation."""
    bits = [CITATIONS[method]] if method in CITATIONS else []
    got = got or {}
    if got.get("k"):
        bits.append("k = " + " or ".join(f"{int(v)}" for v in got["k"]))
    if got.get("resolution"):
        bits.append("resolution "
                    + " or ".join(f"{v:g}" for v in got["resolution"]))
    if not bits:
        return ""
    return f" ({bits[0]}" + "".join(
        ("; " if i == 1 else ", ") + b for i, b in enumerate(bits[1:], 1)) + ")"


def _sample_events(s):
    """Event count of sample `s`: explicit ``n_events`` if present, else
    ``len(s.data)`` when ``s.data`` is available, else None."""
    n = _attr(s, "n_events")
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return int(n)
    data = _attr(s, "data")
    if data is not None:
        try:
            return int(len(data))
        except TypeError:
            return None
    return None


def _total_events(samples):
    total = 0
    for s in samples:
        n = _sample_events(s)
        if n is not None:
            total += n
    return total


def _join_clauses(parts):
    """Oxford-style 'a, b and c' joining."""
    parts = [p for p in parts if p]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def _attr(obj, name, default=None):
    """Read ``name`` from a mapping or an object, tolerantly."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def run_manifest(params=None, samples=None):
    """Capture a deterministic, JSON-able reproducibility manifest.

    Records the OpenFlo / Python / platform versions, the versions of the key
    scientific-stack packages, the run ``params``, and the ``samples`` (name,
    file basename, and event count). It deliberately does **not** stamp the
    time — see ``generated_hint`` — so callers get reproducible output and own
    the timestamp.

    Parameters
    ----------
    params : dict | None
        Arbitrary run parameters to embed verbatim. Defaults to ``{}``.
    samples : sequence | None
        Sample objects/dicts. Each contributes ``{'name', 'file', 'n_events'}``
        where ``file`` is reduced to a basename to avoid leaking paths.

    Returns
    -------
    dict
        ``{'openflo_version', 'python', 'platform', 'packages', 'params',
        'samples', 'generated_hint'}``.
    """
    pkgs = {
        "numpy": _version("numpy"),
        "pandas": _version("pandas"),
        "scipy": _version("scipy"),
        "scikit-learn": _version("scikit-learn"),
        "umap-learn": _version("umap-learn"),
        "flowio": _version("flowio"),
        "flowutils": _version("flowutils"),
        "phenograph": _version("phenograph"),
        "leidenalg": _version("leidenalg"),
        "igraph": _version("igraph"),
        "FlowSOM": _version("FlowSOM"),
    }

    sample_rows = []
    for s in (samples or []):
        f = _attr(s, "file") or _attr(s, "path") or _attr(s, "filename")
        sample_rows.append(
            {
                "name": _attr(s, "name"),
                "file": os.path.basename(f) if f else None,
                "n_events": _sample_events(s),
            }
        )

    return {
        "openflo_version": _openflo_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
        "params": dict(params) if params else {},
        "samples": sample_rows,
        "generated_hint": "stamp at call site",
    }
