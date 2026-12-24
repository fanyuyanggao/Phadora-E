"""Reading alloy tables (CSV, XLSX or JSON) for training, evaluation and prediction."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .chemistry import make_record
from .descriptors import element_table

ALIASES = {
    "record_id": ("record_id", "id", "name"),
    "phase": ("phase", "structure"),
    "composition": ("composition", "formula", "alloy"),
    "C11": ("c11", "c11_gpa"), "C12": ("c12", "c12_gpa"), "C44": ("c44", "c44_gpa"),
    "method": ("method_group", "method"),
    "source": ("source", "source_family", "doi"),
    "magnetism": ("magnetism",),
    "temperature_K": ("temperature_k", "t_k", "t_reported_k"),
    "pressure_GPa": ("pressure_gpa", "p_gpa", "p_reported_gpa"),
}
TRAINING_COLUMNS = ("record_id", "phase", "composition", "C11_GPa", "C12_GPa", "C44_GPa", "method_group", "source",
                    "magnetism", "temperature_K", "pressure_GPa")


class DataError(ValueError):
    """The table cannot be used; the message lists the affected rows."""


def read_table(path) -> list:
    """Rows of a CSV, XLSX or JSON file as dictionaries."""
    path = Path(path)
    if not path.is_file():
        raise DataError(f"File not found: {path}")
    kind = path.suffix.lower()
    if kind == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(rows, dict):
            rows = rows.get("records", [rows])
        return rows
    if kind in (".xlsx", ".xlsm"):
        try:
            from openpyxl import load_workbook
        except ImportError as error:
            raise DataError("Reading .xlsx files needs the package openpyxl") from error
        book = load_workbook(path, read_only=True, data_only=True)
        values = [r for r in book.worksheets[0].iter_rows(values_only=True) if any(v is not None for v in r)]
        book.close()
        if not values:
            return []
        header = [str(v or "").strip() for v in values[0]]
        return [dict(zip(header, r)) for r in values[1:]]
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("gb18030")
    first = text.split("\n", 1)[0]
    return list(csv.DictReader(io.StringIO(text), delimiter="\t" if "\t" in first else ";" if ";" in first and "," not in first else ","))


def _pick(row, field):
    lower = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    for name in ALIASES[field]:
        if name in lower and lower[name] is not None and str(lower[name]).strip() != "":
            return lower[name]
    return None


def load_records(path, labels=False, default_phase=None, default_method="CPA") -> list:
    """Records of a table.  With labels=True every row needs C11, C12 and C44."""
    records, problems, known = [], [], element_table()
    for number, row in enumerate(read_table(path), start=2):
        try:
            composition = _pick(row, "composition")
            if composition is None:
                raise ValueError("the composition is missing")
            y = row.get("y") or [_pick(row, c) for c in ("C11", "C12", "C44")]
            if labels and any(v is None for v in y):
                raise ValueError("C11, C12 and C44 are required")
            y = tuple(float(v) for v in y) if all(v is not None for v in y) else None
            record = make_record(_pick(row, "phase") or default_phase, composition, _pick(row, "method") or default_method,
                                 _pick(row, "temperature_K"), _pick(row, "pressure_GPa"), y=y,
                                 record_id=str(_pick(row, "record_id") or f"row{number}"),
                                 source=str(_pick(row, "source") or ""), magnetism=str(_pick(row, "magnetism") or ""))
            unknown = [e for e in record.composition if e not in known]
            if unknown:
                raise ValueError("unsupported element " + ", ".join(unknown))
            records.append(record)
        except (ValueError, TypeError) as error:
            problems.append(f"row {number}: {error}")
    if problems:
        shown = "\n".join(problems[:15])
        raise DataError(f"{len(problems)} row(s) cannot be used:\n{shown}" + ("\n..." if len(problems) > 15 else ""))
    if not records:
        raise DataError("The table has no rows")
    return records


def training_set(path, max_order=4):
    """Training records with at most `max_order` elements, and a short summary."""
    records = load_records(path, labels=True)
    used = [r for r in records if r.order <= max_order]
    ids = [r.record_id for r in used]
    if len(set(ids)) != len(ids):
        raise DataError("record_id values must be unique")
    counts = {}
    for r in used:
        counts.setdefault(r.phase, {}).setdefault(r.order, 0)
        counts[r.phase][r.order] += 1
    summary = dict(records=len(used), ignored_higher_order=len(records) - len(used),
                   counts={p: dict(sorted(c.items())) for p, c in sorted(counts.items())})
    return used, summary


def write_csv(path, rows, columns=None):
    rows = list(rows)
    columns = list(columns or dict.fromkeys(k for r in rows for k in r))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_table(path, rows, columns=None):
    """Write .xlsx or .csv depending on the file name."""
    if Path(path).suffix.lower() != ".xlsx":
        return write_csv(path, rows, columns)
    from openpyxl import Workbook
    rows = list(rows)
    columns = list(columns or dict.fromkeys(k for r in rows for k in r))
    book = Workbook()
    sheet = book.active
    sheet.title = "Phadora-E"
    sheet.append(columns)
    for r in rows:
        sheet.append([r.get(c) for c in columns])
    sheet.freeze_panes = "A2"
    for i, name in enumerate(columns):
        sheet.column_dimensions[sheet.cell(1, i + 1).column_letter].width = max(11, min(40, len(str(name)) + 3))
    book.save(path)


def summary_text(summary) -> str:
    lines = [f"{summary['records']} records"]
    for phase, counts in summary["counts"].items():
        lines.append(f"{phase}: " + ", ".join(f"{n} element{'s' if n > 1 else ''}: {c}" for n, c in counts.items()))
    if summary["ignored_higher_order"]:
        lines.append(f"{summary['ignored_higher_order']} rows above the element limit are not used for training")
    return "\n".join(lines)
