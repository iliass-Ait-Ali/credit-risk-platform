"""Convert the Freddie Mac CRT loan-level text files to Parquet, with reconciliation.

    python scripts/freddie_crt_ingest.py --source "C:/path/to/extracted" \\
        [--zip fre-crt-2025-06-2026-01.zip] [--limit 12]

What it proves, not just does:

- every file name is recognised (an unexpected file stops the run);
- every file is read once; its newline count is an *independent* row count, and when the
  original ZIP is given its CRC-32 and size are compared with the archive's own record, so
  a truncated or corrupted extraction is caught;
- the three layouts in the release are told apart (see ``credit_risk.freddie.crt``): main
  files must have exactly 89 pipes on every row; the SC fixed-width records and the 118-column
  SPI files are counted but not parsed; a file that fits none of the three stops the run;
- the Parquet row count for each reporting month must equal the sum of those line counts;
- a row with the wrong number of columns raises (nothing is padded or skipped).

All columns are stored as VARCHAR on purpose: typing is a separate, reviewable step, and
nothing here interprets a value. Output stays under ``data/freddie/interim`` (git-ignored);
only an aggregate summary is written to ``reports/freddie``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb
from credit_risk.config.paths import PATHS
from credit_risk.freddie.crt import LEGACY_RECORD_BYTES, N_COLUMNS, CrtFile, parse_filename
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

CHUNK = 8 * 1024 * 1024
SPI_PIPES = 117  # the SPI deals: 118 delimited columns


def scan_file(path: Path) -> dict[str, Any]:
    """One read: size, row count (counting a final unterminated line), pipes, CRC-32."""
    crc, newlines, pipes, size, last, head = 0, 0, 0, 0, b"", b""
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            if not head:
                head = chunk[:3]
            crc = zlib.crc32(chunk, crc)
            newlines += chunk.count(b"\n")
            pipes += chunk.count(b"|")
            size += len(chunk)
            last = chunk[-1:]
    rows = newlines + (1 if size and last != b"\n" else 0)
    return {
        "bytes": size,
        "rows": rows,
        "pipes": pipes,
        "crc32": crc,
        "head": head.decode("latin-1"),
    }


def legacy_summary(path: Path) -> dict[str, Any]:
    """Record-type census of an 800-byte legacy file (these are small)."""
    lines = path.read_bytes().split(b"\r\n")
    if lines and lines[-1] == b"":
        lines.pop()
    tags = Counter(line[:3].decode("latin-1") for line in lines)
    return {
        "records": len(lines),
        "record_tags": dict(tags),
        "loans": tags.get("20|", 0),
        "all_lines_800_bytes": all(len(line) == LEGACY_RECORD_BYTES for line in lines),
    }


def layout_of(scan: dict[str, Any]) -> str:
    """main_90 | legacy_800 | spi_118 | unknown, from the bytes alone."""
    if scan["head"] == "10|":
        return "legacy_800"
    if scan["pipes"] == (N_COLUMNS - 1) * scan["rows"]:
        return "main_90"
    if scan["pipes"] == SPI_PIPES * scan["rows"]:
        return "spi_118"
    return "unknown"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(source: Path) -> list[CrtFile]:
    files = [parse_filename(p.name) for p in sorted(source.iterdir()) if p.is_file()]
    if not files:
        raise SystemExit(f"no files in {source}")
    return files


def convert_month(con: duckdb.DuckDBPyConnection, names: list[str], source: Path, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = ", ".join(f"'c{i:02d}': 'VARCHAR'" for i in range(1, N_COLUMNS + 1))
    paths = ", ".join(
        "'" + str(source / name).replace("\\", "/").replace("'", "''") + "'" for name in names
    )
    target = str(out).replace("\\", "/").replace("'", "''")
    con.execute(
        f"COPY (SELECT * , regexp_extract(filename, '[^/\\\\]+$') AS source_file "
        f"FROM read_csv([{paths}], delim='|', header=false, quote='', escape='', "
        f"columns={{{columns}}}, auto_detect=false, filename=true)) "
        f"TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)"
    )
    return int(con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source", required=True, type=Path, help="folder with the extracted .txt files"
    )
    parser.add_argument(
        "--zip", type=Path, default=None, help="the original archive, to verify CRC and size"
    )
    parser.add_argument("--out", type=Path, default=PATHS.data / "freddie" / "interim" / "crt")
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N main-layout files (smoke run)"
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    started = time.time()
    files = inventory(args.source)
    kinds = Counter(f.kind for f in files)
    logger.info("inventory: %d files %s", len(files), dict(kinds))

    zip_index: dict[str, zipfile.ZipInfo] = {}
    zip_sha = None
    if args.zip:
        with zipfile.ZipFile(args.zip) as archive:
            zip_index = {info.filename: info for info in archive.infolist()}
        zip_sha = sha256(args.zip)
        logger.info("zip: %d members, sha256 %s", len(zip_index), zip_sha[:16])

    # -- pass 1: one read per file, every file ------------------------------------------
    to_scan = files
    if args.limit:  # a smoke run only reads what it will convert
        main_first = [
            f
            for f in files
            if f.kind == "lld" and not f.name.startswith(("15SC", "16SC", "17S", "18S"))
        ]
        to_scan = main_first[: args.limit]
    scans: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = {f.name: pool.submit(scan_file, args.source / f.name) for f in to_scan}
        for done, (name, future) in enumerate(futures.items(), 1):
            scans[name] = future.result()
            if done % 100 == 0:
                logger.info(
                    "scanned %d/%d files (%.0fs)", done, len(futures), time.time() - started
                )

    problems: list[str] = []
    for name, scan in scans.items():
        info = zip_index.get(name)
        if args.zip and info is None:
            problems.append(f"{name}: not in the archive")
        elif info is not None:
            if info.file_size != scan["bytes"]:
                problems.append(
                    f"{name}: {scan['bytes']} bytes on disk, {info.file_size} in the archive"
                )
            if scan["crc32"] != info.CRC:
                problems.append(f"{name}: CRC-32 differs from the archive's record")
    if problems:
        raise SystemExit("extraction does not match the archive:\n  " + "\n  ".join(problems[:20]))
    if args.zip:
        logger.info(
            "extraction verified against the archive: size and CRC-32 of %d files", len(scans)
        )

    # -- classify layouts ----------------------------------------------------------------
    by_name = {f.name: f for f in to_scan}
    layout = {f.name: layout_of(scans[f.name]) for f in to_scan if f.kind == "lld"}
    unknown = [n for n, kind in layout.items() if kind == "unknown"]
    if unknown:
        raise SystemExit(f"{len(unknown)} loan files fit none of the known layouts: {unknown[:5]}")
    main_files = [f for f in to_scan if layout.get(f.name) == "main_90"]
    legacy_files = [f for f in to_scan if layout.get(f.name) == "legacy_800"]
    spi_files = [f for f in to_scan if layout.get(f.name) == "spi_118"]
    logger.info(
        "layouts: %d main (exactly 89 pipes on every row), %d legacy 800-byte, %d SPI 118-column",
        len(main_files),
        len(legacy_files),
        len(spi_files),
    )

    legacy = {f.name: legacy_summary(args.source / f.name) for f in legacy_files}
    if any(not v["all_lines_800_bytes"] for v in legacy.values()):
        raise SystemExit("a legacy file has a record that is not 800 bytes")
    spi_rows = {f.name: scans[f.name]["rows"] for f in spi_files}
    others = {
        f.name: {"kind": f.kind, "rows": scans[f.name]["rows"], "bytes": scans[f.name]["bytes"]}
        for f in to_scan
        if f.kind != "lld"
    }

    # -- pass 2: convert one reporting month at a time (main layout only) -------------------
    if args.limit:
        main_files = main_files[: args.limit]
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute(f"SET threads={min(args.threads, 6)}")
    tmp = args.out / "_duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{str(tmp).replace(chr(92), '/')}'")

    by_month: dict[str, list[CrtFile]] = defaultdict(list)
    for f in main_files:
        by_month[f.release.strftime("%Y%m")].append(f)
    months: dict[str, dict[str, Any]] = {}
    for month in sorted(by_month):
        group = by_month[month]
        expected = sum(scans[f.name]["rows"] for f in group)
        target = args.out / f"period={month}" / "lld.parquet"
        t0 = time.time()
        rows = convert_month(con, [f.name for f in group], args.source, target)
        if rows != expected:
            raise SystemExit(f"{month}: Parquet has {rows} rows but the files have {expected} rows")
        months[month] = {
            "files": len(group),
            "deals": len({f.deal for f in group}),
            "rows": rows,
            "text_bytes": sum(scans[f.name]["bytes"] for f in group),
            "parquet_bytes": target.stat().st_size,
        }
        logger.info(
            "%s: %d files -> %d rows reconciled, %.1f MB text -> %.1f MB parquet (%.0fs)",
            month,
            len(group),
            rows,
            months[month]["text_bytes"] / 1e6,
            months[month]["parquet_bytes"] / 1e6,
            time.time() - t0,
        )

    legacy_loans = {n: v["loans"] for n, v in legacy.items()}
    summary = {
        "source": "Freddie Mac Credit Risk Transfer loan-level release",
        "archive_name": args.zip.name if args.zip else None,
        "archive_sha256": zip_sha,
        "archive_members": len(zip_index) or None,
        "files_by_kind": dict(kinds),
        "files_scanned": len(scans),
        "extraction_verified_against_archive": bool(args.zip),
        "columns": N_COLUMNS,
        "main_layout": {
            "files": len(main_files),
            "deals": len({f.deal for f in main_files}),
            "rows": sum(m["rows"] for m in months.values()),
            "pipes_per_row": N_COLUMNS - 1,
            "malformed_rows": 0,
        },
        "legacy_layout": {
            "files": len(legacy_files),
            "deals": sorted({by_name[n].deal for n in legacy}),
            "record_bytes": LEGACY_RECORD_BYTES,
            "loan_records": sum(legacy_loans.values()),
            "parsed": False,
            "why_not_parsed": "record-typed 800-byte layout (header / loan / performance / trailer)",
        },
        "spi_layout": {
            "files": len(spi_files),
            "deals": sorted({by_name[n].deal for n in spi_rows}),
            "columns": SPI_PIPES + 1,
            "loan_rows": sum(spi_rows.values()),
            "parsed": False,
            "why_not_parsed": "118 columns in a different order from the 90-column layout",
        },
        "other_files": {"count": len(others), "files": others},
        "total_text_bytes_converted": sum(m["text_bytes"] for m in months.values()),
        "total_parquet_bytes": sum(m["parquet_bytes"] for m in months.values()),
        "months": months,
        "seconds": round(time.time() - started, 1),
        "note": "Aggregate summary only. Loan-level Parquet stays in data/freddie/interim (git-ignored).",
    }
    out_json = PATHS.reports / "freddie" / "crt_ingest.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "manifest.json").write_text(
        json.dumps({**summary, "files": scans, "legacy_detail": legacy}, indent=2), encoding="utf-8"
    )
    logger.info(
        "done: %d main-layout rows in %.0fs", summary["main_layout"]["rows"], summary["seconds"]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
