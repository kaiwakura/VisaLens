"""Write a compact copy of each DOL disclosure file with only the columns VisaLens reads.

Usage: python scripts/compact_dol_files.py [file.xlsx ...]   (default: every file in
data/raw/lca and data/raw/perm)

The DOL workbooks are large (a single quarter can expand to 1.5 GB of XML) and most of
their ~100 columns are unused. Each workbook is streamed in blocks and parsed with
regular expressions, and the columns the ingest step can use are written to
`<name>.csv.gz` next to it.
The ingest step reads a compact copy when one exists. Values are written exactly as
stored in the workbook, except Excel date serials, which become ISO dates.

Needs only the Python standard library and lxml (for the shared-strings table), so it
can run on the machine that holds the downloads before the files are moved anywhere.
"""

from __future__ import annotations

import ast
import csv
import datetime as dt
import gzip
import html
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
EXCEL_EPOCH = dt.datetime(1899, 12, 30)


def alias_columns(module: Path) -> set[str]:
    """Every source column named in a module's ALIASES dict, read without importing it."""
    tree = ast.parse(module.read_text())
    for node in ast.walk(tree):
        target = getattr(node, "target", None) or (getattr(node, "targets", [None]) or [None])[0]
        if isinstance(target, ast.Name) and target.id == "ALIASES":
            aliases = ast.literal_eval(node.value)
            return {c for cands in aliases.values() for c in cands}
    raise ValueError(f"No ALIASES in {module}")


KEEP = alias_columns(ROOT / "src/visalens/data/ingest_lca.py") | alias_columns(
    ROOT / "src/visalens/data/ingest_perm.py"
)


# Besides the alias columns, keep anything that looks relevant so a layout change can be
# handled by editing the alias table rather than re-reading the original workbooks.
RELEVANT = re.compile(
    r"CASE|STATUS|DATE|VISA|EMPLOYER|^EMP_|FEIN|NAICS|SOC|TITLE|WAGE|^PW|WORKER|EMPLOY"
    r"|AMENDED|DEPENDENT|SECONDARY|WORKSITE|WORKLOC1|WORK_STATE|WORK_CITY|FULL_TIME"
    r"|CLASS_OF|EDUCATION|MAJOR|PAYROLL|SUBMIT"
)
IRRELEVANT = re.compile(
    r"ADDRESS|ADDR|PHONE|EMAIL|CONTACT|AGENT|ATTORNEY|LAWFIRM|LAW_FIRM|PREPARER|POC|_EXT$"
    r"|WORKLOC[2-9]|_(?:[2-9]|10)$|FAX|EMPLOYMENT_START|EMPLOYMENT_END|BEGIN_DATE|END_DATE"
    r"|SOURCE"
)


def keep_column(name: str) -> bool:
    return name in KEEP or (bool(RELEVANT.search(name)) and not IRRELEVANT.search(name))


def is_date_column(name: str) -> bool:
    return "DATE" in name or name in {"CASE_SUBMITTED", "LCA_CASE_SUBMIT"}


def column_index(letters: bytes) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ch - 64
    return n - 1


def shared_strings(z: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    out = []
    with z.open("xl/sharedStrings.xml") as f:
        for _, si in etree.iterparse(f, tag=f"{NS}si"):
            out.append("".join(si.itertext()))
            si.clear()
    return out


def first_sheet(z: zipfile.ZipFile) -> str:
    sheets = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
    return sheets[0]


# A regular expression over the raw sheet XML is several times faster than building
# element trees, which matters for 1.5 GB sheets. Cells look like
# <c r="B7" s="3" t="s"><v>12</v></c>, <c r="B7" t="inlineStr"><is><t>x</t></is></c> or <c r="B7"/>.
CELL = re.compile(rb'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', re.S)
VALUE = re.compile(rb"<v>(.*?)</v>", re.S)
INLINE = re.compile(rb"<t[^>]*>(.*?)</t>", re.S)


def cell_value(attrs: bytes, inner: bytes | None, strings: list[str]) -> str:
    if not inner:
        return ""
    if b't="inlineStr"' in attrs:
        return html.unescape(b"".join(INLINE.findall(inner)).decode())
    match = VALUE.search(inner)
    if match is None:
        return ""
    if b't="s"' in attrs:
        return strings[int(match.group(1))]
    return html.unescape(match.group(1).decode())


def iter_rows(stream, strings: list[str], wanted: set[int], block_size: int = 32 << 20):
    """Yield {column index: value} per row, reading the sheet in blocks.

    `wanted` may be filled in by the caller after the header row; until then (empty set)
    every cell is decoded.
    """
    buffer = b""
    while True:
        block = stream.read(block_size)
        buffer += block
        cut = buffer.rfind(b"</row>") + len(b"</row>") if block else len(buffer)
        if cut < len(b"</row>") and block:
            continue
        chunk, buffer = buffer[:cut], buffer[cut:]
        row_number, row = None, {}
        for m in CELL.finditer(chunk):
            if m.group(2) != row_number:
                if row_number is not None:
                    yield row
                row_number, row = m.group(2), {}
            col = column_index(m.group(1))
            if not wanted or col in wanted:
                row[col] = cell_value(m.group(3), m.group(4), strings)
        if row_number is not None:
            yield row
        if not block:
            return


def to_iso_date(value: str) -> str:
    try:
        serial = float(value)
    except ValueError:
        return value
    return (EXCEL_EPOCH + dt.timedelta(days=serial)).date().isoformat()


def compact(path: Path) -> Path:
    out_path = path.with_name(path.stem + ".csv.gz")
    tmp = out_path.with_suffix(".gz.part")
    with zipfile.ZipFile(path) as z:
        strings = shared_strings(z)
        with z.open(first_sheet(z)) as f, gzip.open(tmp, "wt", newline="", compresslevel=6) as out:
            writer = csv.writer(out)
            wanted: set[int] = set()
            rows = iter_rows(f, strings, wanted)
            header = {i: v.strip().upper() for i, v in next(rows).items()}
            keep_idx = sorted(i for i, name in header.items() if keep_column(name))
            dates = {i for i in keep_idx if is_date_column(header[i])}
            wanted.update(keep_idx)
            # Record the full header so layouts can be reviewed without the workbook.
            path.with_name(path.stem + ".header.txt").write_text(
                "\n".join(header[i] for i in sorted(header)) + "\n"
            )
            writer.writerow([header[i] for i in keep_idx])
            n = 0
            for values in rows:
                writer.writerow(
                    [
                        to_iso_date(values.get(i, "")) if i in dates else values.get(i, "")
                        for i in keep_idx
                    ]
                )
                n += 1
    tmp.rename(out_path)
    print(f"{path.name}: {n:,} rows, {len(keep_idx)} columns -> {out_path.stat().st_size:,} bytes")
    return out_path


def main(paths: list[Path]) -> None:
    if not paths:
        paths = sorted((ROOT / "data/raw/lca").glob("*.xlsx")) + sorted(
            (ROOT / "data/raw/perm").glob("*.xlsx")
        )
    for path in paths:
        target = path.with_name(path.stem + ".csv.gz")
        if target.exists() and target.stat().st_mtime >= path.stat().st_mtime:
            print(f"{path.name}: compact copy is up to date")
            continue
        compact(path)


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
