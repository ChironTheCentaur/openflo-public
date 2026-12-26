"""Saving tables so Excel opens them correctly in any locale.

Two things go wrong when a flow user opens OpenFlo's tables in Excel:

* In most of continental Europe, Latin America and elsewhere, the system's
  list separator is ``;`` and the decimal mark is ``,``. Excel reads a CSV
  with those, so a comma-separated file with decimal points opens as one
  column of text. ``csv_format('system')`` asks the operating system for
  its separator and decimal mark and writes the CSV that way.
* A table with several statistics is easier to use as a workbook, one sheet
  per statistic, than as one wide CSV. ``write_workbook`` writes an .xlsx
  through openpyxl (already a dependency, for panel sheets).

The default stays the plain comma-and-point CSV every analysis tool reads;
the system style is a preference (``csv_style``).
"""
from __future__ import annotations

import csv
import math
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .prefs import read_prefs

# Preference values for CSV output, with the label the Preferences dialog
# shows for each.
CSV_STYLES = (
    ('standard', 'Comma and decimal point (any analysis tool)'),
    ('system', "This computer's separator and decimal mark (Excel)"),
)
DEFAULT_CSV_STYLE = 'standard'
# Semicolons and decimal commas, as Excel reads a CSV where the decimal mark
# is a comma (much of Europe and Latin America), whatever this computer
# says. Not a Preferences choice on the desktop (the 'system' style covers
# it there); the phone, which cannot ask, offers it in its Settings.
SEMICOLON_STYLE = 'semicolon'

# Missing values read NA, as everywhere else in OpenFlo: a population that
# cannot be computed is not a blank that reads as forgotten.
NA = 'NA'


def _windows_number_format() -> tuple[str, str] | None:
    """(list separator, decimal mark) from the Windows regional settings,
    which is what Excel uses; None if they cannot be read."""
    if sys.platform != 'win32':
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r'Control Panel\International') as key:
            sep = str(winreg.QueryValueEx(key, 'sList')[0])
            dec = str(winreg.QueryValueEx(key, 'sDecimal')[0])
    except (ImportError, OSError):
        return None
    if len(sep) != 1 or len(dec) != 1 or sep == dec:
        return None
    return sep, dec


# Locale prefixes (language or language_territory) whose decimal mark is ','
# rather than '.'. Checked thread-safely from LC_ALL / LC_NUMERIC / LANG
# without mutating the process-wide C locale via locale.setlocale.
_DOT_DECIMAL_TERRITORIES = frozenset({
    'US', 'GB', 'AU', 'NZ', 'MX', 'JP', 'CN', 'TW', 'KR', 'HK', 'SG',
    'IN', 'IL', 'PH', 'MY', 'TH', 'CH', 'IE', 'NG', 'KE', 'PK', 'EG',
})
_COMMA_DECIMAL_LANGS = frozenset({
    'de', 'fr', 'es', 'it', 'pt', 'nl', 'pl', 'ru', 'sv', 'da', 'fi',
    'nb', 'nn', 'no', 'cs', 'sk', 'hu', 'ro', 'bg', 'hr', 'sr', 'sl',
    'et', 'lv', 'lt', 'el', 'tr', 'uk', 'vi', 'id', 'ca', 'eu', 'gl',
    'is', 'sq', 'bs', 'mk', 'be', 'kk', 'az', 'ka', 'hy', 'af',
})
_FORMULA_TRIGGERS = ('=', '+', '-', '@', '\t', '\r')


def _is_numeric_text(text: str) -> bool:
    """True when ``text`` parses as a plain finite number (with '.' or ','
    decimal mark), such as ``'-12.5'`` or ``'-1e-05'``."""
    s = text.strip()
    if not s or '_' in s:
        return False
    try:
        v = float(s.replace(',', '.'))
    except ValueError:
        return False
    return math.isfinite(v)


def neutralize_formula(text: str) -> str:
    """Prefix text cells that spreadsheets interpret as formulas (leading
    ``=``, ``+``, ``-``, ``@``, tab or CR) with a single quote so untrusted
    FCS metadata / gate names cannot execute formulas in Excel or Calc.
    Plain negative/positive numeric strings like ``'-1e-05'`` pass unchanged."""
    if not text:
        return text
    stripped = text.lstrip(' \t\r\n\v\f')
    if text[0] in _FORMULA_TRIGGERS or (
            stripped and stripped[0] in _FORMULA_TRIGGERS):
        if _is_numeric_text(text):
            return text
        return "'" + text
    return text


def _locale_decimal_mark() -> str:
    """The decimal mark of the user's locale (macOS and Linux), determined
    thread-safely from locale environment variables without mutating the
    process-wide C locale."""
    raw = (os.environ.get('LC_ALL') or os.environ.get('LC_NUMERIC')
           or os.environ.get('LANG') or '').strip()
    if not raw:
        return '.'
    tag = raw.split('.', 1)[0].split('@', 1)[0].replace('-', '_')
    if not tag or tag.upper() in ('C', 'POSIX'):
        return '.'
    parts = tag.split('_')
    lang = parts[0].lower()
    terr = parts[1].upper() if len(parts) > 1 else ''
    if lang == 'en':
        return '.'
    if terr in _DOT_DECIMAL_TERRITORIES:
        return '.'
    if lang in _COMMA_DECIMAL_LANGS:
        return ','
    return '.'


def system_csv_format() -> tuple[str, str]:
    """(separator, decimal mark) Excel expects on this computer.

    Windows reports both. Elsewhere only the decimal mark is known, and
    Excel's rule is used: where the decimal mark is a comma, the list
    separator is a semicolon."""
    win = _windows_number_format()
    if win is not None:
        return win
    dec = _locale_decimal_mark()
    return (';', ',') if dec == ',' else (',', '.')


def csv_style() -> str:
    """The CSV style preference ('standard' or 'system')."""
    style = str(read_prefs().get('csv_style', DEFAULT_CSV_STYLE))
    return style if style in dict(CSV_STYLES) else DEFAULT_CSV_STYLE


def csv_format(style: str | None = None) -> tuple[str, str]:
    """(separator, decimal mark) for a CSV style; the preference if None."""
    style = csv_style() if style is None else style
    if style == 'system':
        return system_csv_format()
    if style == SEMICOLON_STYLE:
        return ';', ','
    return ',', '.'


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return isinstance(value, float) and math.isnan(value)
    except TypeError:
        return False


def format_cell(value: Any, decimal: str = '.', na_rep: str = NA) -> str:
    """One cell as text, with the given decimal mark on real numbers.

    Numbers keep full precision (``repr``), so nothing is rounded away on
    the way to Excel; integers are written unchanged and formula-like text
    cells are neutralized for spreadsheet safety."""
    try:
        import numpy as np
        if isinstance(value, np.generic):
            value = value.item()
    except ImportError:                                  # pragma: no cover
        pass
    if _is_missing(value):
        return na_rep
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, NumberText):
        return value.replace('.', decimal) if decimal != '.' else str(value)
    if isinstance(value, float):
        text = repr(value)
        return text.replace('.', decimal) if decimal != '.' else text
    if isinstance(value, int):
        return str(value)
    return neutralize_formula(str(value))


def write_rows_csv(path: str, header: Sequence[Any],
                   rows: Iterable[Sequence[Any]], *,
                   style: str | None = None, na_rep: str = NA) -> None:
    """Write a header and rows as CSV in the given style.

    The system style is written with a UTF-8 byte-order mark: without it
    Excel reads the file in the legacy code page and mangles any character
    outside ASCII (a µ in a channel label, an accented sample name)."""
    sep, dec = csv_format(style)
    with open(path, 'w', newline='', encoding=csv_encoding(style)) as f:
        w = csv.writer(f, delimiter=sep)
        w.writerow([format_cell(h, dec, na_rep) for h in header])
        for r in rows:
            w.writerow([format_cell(v, dec, na_rep) for v in r])


def pandas_csv_format(style: str | None = None) -> tuple[str, str, str]:
    """(sep, decimal, encoding) for ``DataFrame.to_csv`` in a CSV style, for
    frames whose layout pandas writes best itself (a two-level heading)."""
    sep, dec = csv_format(style)
    return sep, dec, csv_encoding(style)


def write_frame_csv(path: str, df, *, style: str | None = None,
                    na_rep: str = NA, index: bool = False) -> None:
    """Write a pandas DataFrame as CSV in the given style."""
    if index:
        # As pandas writes it: the index name heads its column, or nothing.
        header = [df.index.name or ''] + list(df.columns)
        rows: Iterable[Sequence[Any]] = df.itertuples(index=True, name=None)
    else:
        header = list(df.columns)
        rows = df.itertuples(index=False, name=None)
    write_rows_csv(path, header, rows, style=style, na_rep=na_rep)


# ── Styling a window's own CSV layout ───────────────────────────────────────
# Most windows write their table with csv.writer or DataFrame.to_csv in a
# layout of their own (cells already formatted, NA or a blank for missing).
# The helpers below apply the CSV style without changing that layout: in the
# standard style the file is byte for byte what the plain writer gives, and in
# the system style only the separator, the decimal mark of numbers and the
# encoding (a BOM, for Excel) change.

class NumberText(str):
    """A number already formatted as text (``f"{v:.6g}"``). A styled writer
    gives it the style's decimal mark; anywhere else it is a plain str."""


def csv_encoding(style: str | None = None) -> str:
    """The encoding a CSV style is written in: UTF-8, with a byte-order mark
    in the system and semicolon styles (both made for Excel) so Excel does
    not read it in the legacy code page."""
    style = csv_style() if style is None else style
    return 'utf-8-sig' if style in ('system', SEMICOLON_STYLE) else 'utf-8'


def open_styled_csv(path: str, style: str | None = None):
    """``path`` opened for writing a CSV in a style (encoding included)."""
    return open(path, 'w', newline='', encoding=csv_encoding(style))


class StyledCsvWriter:
    """``csv.writer`` (or ``csv.DictWriter`` with ``fieldnames``) in a CSV
    style. The system style writes its separator, and its decimal mark in
    real numbers (floats, numpy floats, NumberText); everything else, NaN
    included, is written as the plain writer writes it."""

    def __init__(self, fh, style: str | None = None,
                 fieldnames: Sequence[str] | None = None, **csv_kwargs: Any):
        style = csv_style() if style is None else style
        self.delimiter, self.decimal = csv_format(style)
        csv_kwargs.setdefault('delimiter', self.delimiter)
        self._dict = fieldnames is not None
        self._w: Any = (csv.DictWriter(fh, fieldnames=fieldnames, **csv_kwargs)
                        if fieldnames is not None
                        else csv.writer(fh, **csv_kwargs))

    def _cell(self, value: Any) -> Any:
        if isinstance(value, NumberText):
            return (value.replace('.', self.decimal)
                    if self.decimal != '.' else value)
        if isinstance(value, str):
            return neutralize_formula(value)
        if self.decimal == '.':
            return value
        try:
            import numpy as np
            real = isinstance(value, (float, np.floating))
        except ImportError:                              # pragma: no cover
            real = isinstance(value, float)
        # str() is what csv.writer writes; 'nan' and 'inf' have no point.
        return str(value).replace('.', self.decimal) if real else value

    def writerow(self, row: Any) -> Any:
        """Write one row (a sequence, or a dict in DictWriter mode), with real
        numbers in the style's decimal mark and formula-like text cells
        neutralized; returns the underlying writer's result."""
        if self._dict:
            return self._w.writerow({k: self._cell(v) for k, v in row.items()})
        return self._w.writerow([self._cell(v) for v in row])

    def writerows(self, rows: Iterable[Any]) -> None:
        """Write each row of ``rows`` with ``writerow``."""
        for r in rows:
            self.writerow(r)

    def writeheader(self) -> Any:
        """Write the field-name header row (DictWriter mode only), with
        formula-like column names neutralized."""
        fields = getattr(self._w, 'fieldnames', None)
        if fields is None:
            return self._w.writeheader()
        return self._w.writerow({k: self._cell(k) for k in fields})


def write_styled_rows(path: str, rows: Iterable[Sequence[Any]], *,
                      style: str | None = None) -> None:
    """``csv.writer(f).writerows(rows)`` to ``path``, in a CSV style."""
    style = csv_style() if style is None else style
    with open_styled_csv(path, style) as f:
        StyledCsvWriter(f, style).writerows(rows)


def _sanitize_frame_strings(df, dec: str = '.'):
    """Return a copy of ``df`` with formula-like string cells, headers,
    categorical values and index labels neutralized (and floats in object
    columns formatted with ``dec`` when ``dec != '.'``)."""
    import numpy as np
    import pandas as pd

    def _clean(values):
        out = []
        for v in values:
            if isinstance(v, NumberText):
                out.append(v.replace('.', dec) if dec != '.' else str(v))
            elif isinstance(v, str):
                out.append(neutralize_formula(v))
            elif (dec != '.' and isinstance(v, (float, np.floating))
                  and not _is_missing(v)):
                out.append(str(v).replace('.', dec))
            else:
                out.append(v)
        return out

    def _sanitize_index(idx):
        names = [neutralize_formula(nm) if isinstance(nm, str) else nm
                 for nm in idx.names]
        if isinstance(idx, pd.MultiIndex):
            arrays = []
            for i in range(idx.nlevels):
                lv = idx.get_level_values(i)
                dt = lv.dtype
                if (pd.api.types.is_object_dtype(dt)
                        or pd.api.types.is_string_dtype(dt)
                        or isinstance(dt, pd.CategoricalDtype)):
                    arrays.append(_clean(lv))
                else:
                    arrays.append(lv)
            return pd.MultiIndex.from_arrays(arrays, names=names)
        dt = idx.dtype
        name = names[0] if names else None
        if (pd.api.types.is_object_dtype(dt)
                or pd.api.types.is_string_dtype(dt)
                or isinstance(dt, pd.CategoricalDtype)):
            return pd.Index(_clean(idx), name=name)
        if name != idx.name:
            return idx.rename(name)
        return idx

    cols = []
    for i in range(df.shape[1]):
        ser = df.iloc[:, i]
        dt = ser.dtype
        if (pd.api.types.is_object_dtype(dt)
                or pd.api.types.is_string_dtype(dt)
                or isinstance(dt, pd.CategoricalDtype)):
            cols.append(pd.Series(_clean(ser), index=df.index, name=ser.name))
        else:
            cols.append(ser.copy())
    out = (pd.concat(cols, axis=1) if cols else df.copy())
    out.columns = _sanitize_index(df.columns)
    out.index = _sanitize_index(out.index)
    return out


def frame_to_csv(df, path: Any, *, style: str | None = None,
                 sanitize: bool = True, **to_csv_kwargs: Any) -> None:
    """``df.to_csv(path, **to_csv_kwargs)`` in a CSV style. pandas gives float
    columns the decimal mark itself; a float in a mixed (object) column is
    given it here, and formula-like text cells are neutralized unless
    ``sanitize=False`` (used only for internal raw data sidecars)."""
    style = csv_style() if style is None else style
    sep, dec, enc = pandas_csv_format(style)
    if sanitize:
        df = _sanitize_frame_strings(df, dec=dec)
    df.to_csv(path, sep=sep, decimal=dec, encoding=enc, **to_csv_kwargs)


def restyle_csv_text(text: str, style: str | None = None) -> str:
    """CSV text a library wrote (comma-separated, ``csv.writer`` defaults)
    in a CSV style; the standard style returns it unchanged."""
    style = csv_style() if style is None else style
    if csv_format(style) == (',', '.'):
        return text
    import io
    buf = io.StringIO()
    StyledCsvWriter(buf, style).writerows(csv.reader(io.StringIO(text)))
    return buf.getvalue()


_BAD_SHEET_CHARS = re.compile(r'[\[\]:*?/\\]')


def sheet_name(name: str, taken: Iterable[str] = ()) -> str:
    """A valid, unique Excel sheet name: at most 31 characters, none of
    ``[]:*?/\\``, not blank, and not already used (case-insensitively)."""
    base = _BAD_SHEET_CHARS.sub('_', str(name)).strip().strip("'") or 'Sheet'
    base = base[:31]
    used = {t.lower() for t in taken}
    out, n = base, 2
    while out.lower() in used:
        tail = f" ({n})"
        out = base[:31 - len(tail)] + tail
        n += 1
    return out


def write_workbook(path: str, sheets: Mapping[str, Any], *,
                   na_rep: str = NA,
                   about: Mapping[str, Any] | None = None,
                   corrections: Sequence[str] | None = None) -> list[str]:
    """Write DataFrames to one .xlsx, a sheet each, in the order given.

    Numbers are stored as numbers (Excel shows them in the reader's own
    locale, so a workbook needs no separator choice). Missing values read
    NA. ``about`` adds a last sheet of key / value rows (OpenFlo version,
    when it was saved), so a workbook can be traced back to what made it;
    its document properties say so too (export_stamp), with ``corrections``.
    Returns the sheet names used."""
    import pandas as pd

    from .export_stamp import set_workbook_properties
    names: list[str] = []
    with pd.ExcelWriter(path, engine='openpyxl') as xw:
        for title, df in sheets.items():
            nm = sheet_name(title, names)
            names.append(nm)
            safe_df = _sanitize_frame_strings(df)
            safe_df.to_excel(xw, sheet_name=nm, index=False, na_rep=na_rep)
            ws = xw.sheets[nm]
            ws.freeze_panes = 'A2'
            for i, col in enumerate(safe_df.columns, start=1):
                width = max([len(str(col))]
                            + [len(format_cell(v))
                               for v in safe_df[col].head(200)])
                ws.column_dimensions[_col_letter(i)].width = min(
                    60, max(8, width + 2))
        if about:
            nm = sheet_name('About', names)
            names.append(nm)
            pd.DataFrame({
                'Item': [neutralize_formula(str(k)) for k in about],
                'Value': [neutralize_formula(str(v)) for v in about.values()],
            }).to_excel(xw, sheet_name=nm, index=False)
        set_workbook_properties(xw.book, corrections)
    return names


def _col_letter(i: int) -> str:
    out = ''
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def statistics_sheets(header: Sequence[str], rows: Sequence[Sequence[Any]],
                      id_columns: int = 2) -> dict[str, Any]:
    """Sheets for a statistics table: everything on one sheet, then one
    sheet per statistic with the populations down the side and the samples
    across, the shape most people paste into a figure or a stats package.

    ``header`` and ``rows`` are the table as exported; the first
    ``id_columns`` columns identify a row (sample, then population, then
    anything else that is not a statistic). A blank cell stays empty."""
    import pandas as pd
    clean = [[None if v == '' else v for v in r] for r in rows]
    df = pd.DataFrame(clean, columns=list(header))
    sheets: dict[str, Any] = {'All statistics': df}
    if id_columns < 2 or len(header) <= id_columns or df.empty:
        return sheets
    sample_col, pop_col = header[0], header[1]
    # Populations and samples in table order, not alphabetical.
    pops = list(dict.fromkeys(df[pop_col].tolist()))
    samples = list(dict.fromkeys(df[sample_col].tolist()))
    for stat in header[id_columns:]:
        wide = pd.DataFrame(
            df.groupby([pop_col, sample_col], sort=False, dropna=False)
            [stat].first().unstack(sample_col))
        wide = wide.reindex(index=pops, columns=samples)
        wide.columns.name = None
        sheets[str(stat)] = wide.reset_index()
    return sheets


def about_rows(corrections: Sequence[str] | None = None) -> dict[str, str]:
    """Provenance rows for a workbook's About sheet."""
    from datetime import datetime

    from .export_stamp import export_metadata
    meta = export_metadata(corrections)
    rows = {'Saved by': meta['Software'],
            'Saved at': datetime.now().isoformat(timespec='seconds')}
    if 'Corrections' in meta:
        rows['Corrections'] = meta['Corrections']
    return rows


def is_excel_path(path: str) -> bool:
    """True when ``path`` has an Excel workbook extension (.xlsx or .xlsm)."""
    return os.path.splitext(path)[1].lower() in ('.xlsx', '.xlsm')


# Excel's hard limit; a longer table cannot go in a sheet.
EXCEL_MAX_ROWS = 1_048_576


def _read_csv_for_workbook(path: str):
    """Read a CSV written in either standard (``,`` / ``.``) or semicolon
    (``;`` / ``,``, UTF-8 BOM) style."""
    import pandas as pd
    with open(path, 'rb') as fh:
        head = fh.read(4096)
    first_line = head.decode('utf-8-sig', errors='replace').splitlines()[:1]
    header = re.sub(r'"(?:""|[^"])*"', '', first_line[0]) if first_line else ''
    if ';' in header and ',' not in header:
        return pd.read_csv(path, sep=';', decimal=',', encoding='utf-8-sig')
    return pd.read_csv(path, encoding='utf-8-sig')


def csvs_to_workbook(out_dir: str, path: str, *,
                     since: float | None = None,
                     max_bytes: int = 50 * 1024 * 1024
                     ) -> tuple[list[str], list[str]]:
    """Collect the CSV tables under ``out_dir`` into one workbook, a sheet
    each, named after the file (with its folder when two share a name).

    ``since`` (a ``time.time()`` value) keeps only files written since then,
    so a re-run does not sweep in old tables. Per-event exports are too big
    for a sheet and are left out by size (``max_bytes``) or by Excel's row
    limit. Returns (files included, files left out with the reason)."""
    found: list[str] = []
    for root, _dirs, files in os.walk(out_dir):
        for fn in sorted(files):
            if fn.lower().endswith('.csv'):
                full = os.path.join(root, fn)
                if since is None or os.path.getmtime(full) >= since:
                    found.append(full)
    found.sort()
    stems: dict[str, int] = {}
    for f in found:
        stem = os.path.splitext(os.path.basename(f))[0]
        stems[stem] = stems.get(stem, 0) + 1
    sheets: dict[str, Any] = {}
    included: list[str] = []
    skipped: list[str] = []
    for f in found:
        rel = os.path.relpath(f, out_dir)
        if os.path.getsize(f) > max_bytes:
            skipped.append(f"{rel}: too large for a sheet")
            continue
        try:
            df = _read_csv_for_workbook(f)
        except Exception as exc:                         # noqa: BLE001 - a CSV that will not parse is listed as skipped with its error; the other sheets are still written
            skipped.append(f"{rel}: could not be read ({exc})")
            continue
        if len(df) + 1 > EXCEL_MAX_ROWS:
            skipped.append(f"{rel}: more rows than Excel allows")
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        title = stem
        if stems[stem] > 1:
            parent = os.path.basename(os.path.dirname(f))
            title = f"{parent} {stem}" if parent else stem
        sheets[title] = df
        included.append(rel)
    if sheets:
        write_workbook(path, sheets, about=about_rows())
    return included, skipped
