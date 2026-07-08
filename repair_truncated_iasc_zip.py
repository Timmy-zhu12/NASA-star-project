#!/usr/bin/env python3
"""
Best-effort repair tool for truncated IASC zip downloads.

Some browser/OneDrive downloads can leave a file that starts like a ZIP archive
but is missing the central directory and the final deflate block. This script
cannot recreate missing bytes, but it can salvage complete files that appear
before the truncation point.

It is intentionally conservative:
- It only extracts entries whose deflate stream reaches EOF.
- It skips the final incomplete file.
- It reports complete image-set folders with at least four FITS files.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


LOCAL_HEADER = b"PK\x03\x04"


@dataclass
class LocalEntry:
    offset: int
    data_start: int
    flag: int
    method: int
    compressed_size: int
    uncompressed_size: int
    name: str
    next_offset: Optional[int]


def read_local_entries(data: bytes) -> List[LocalEntry]:
    entries: List[LocalEntry] = []
    pos = 0
    while pos < len(data):
        offset = data.find(LOCAL_HEADER, pos)
        if offset < 0 or offset + 30 > len(data):
            break
        (
            _sig,
            _version,
            flag,
            method,
            _mtime,
            _mdate,
            _crc,
            compressed_size,
            uncompressed_size,
            name_len,
            extra_len,
        ) = struct.unpack_from("<IHHHHHIIIHH", data, offset)
        name_start = offset + 30
        data_start = name_start + name_len + extra_len
        if data_start > len(data):
            break
        name = data[name_start : name_start + name_len].decode("utf-8", "replace")
        next_offset = data.find(LOCAL_HEADER, data_start)
        if next_offset < 0:
            next_offset = None
        entries.append(
            LocalEntry(
                offset=offset,
                data_start=data_start,
                flag=flag,
                method=method,
                compressed_size=compressed_size,
                uncompressed_size=uncompressed_size,
                name=name,
                next_offset=next_offset,
            )
        )
        if compressed_size:
            pos = data_start + compressed_size
        elif next_offset is not None:
            pos = next_offset
        else:
            break
        if pos <= offset:
            pos = offset + 4
    return entries


def safe_dest(root: Path, name: str) -> Path:
    dest = (root / Path(*Path(name).parts)).resolve()
    if not str(dest).startswith(str(root.resolve())):
        raise RuntimeError(f"Unsafe archive path: {name}")
    return dest


def inflate_raw_deflate(payload: bytes) -> Tuple[bytes, bool]:
    dec = zlib.decompressobj(-15)
    out = dec.decompress(payload) + dec.flush()
    return out, bool(dec.eof)


def recover_first_deflated_file(outer_zip: Path, temp_file: Path) -> Tuple[Path, List[LocalEntry]]:
    data = outer_zip.read_bytes()
    entries = read_local_entries(data)
    file_entries = [entry for entry in entries if not entry.name.endswith("/") and entry.method == 8]
    if not file_entries:
        raise RuntimeError("No deflated file entry found inside the outer archive.")
    entry = file_entries[0]
    payload = data[entry.data_start :]
    recovered, complete = inflate_raw_deflate(payload)
    temp_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file.write_bytes(recovered)
    if not complete:
        print("Warning: outer deflate stream is incomplete; continuing with partial inner ZIP data.")
    print(f"Recovered inner stream from {entry.name}: {len(recovered)} bytes -> {temp_file}")
    return temp_file, entries


def recover_entries_from_local_zip(local_zip: Path, out_root: Path) -> Tuple[int, List[Tuple[str, str]]]:
    data = local_zip.read_bytes()
    entries = read_local_entries(data)
    extracted = 0
    skipped: List[Tuple[str, str]] = []

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        dest = safe_dest(out_root, entry.name)
        if entry.name.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
            continue
        end = entry.next_offset if entry.next_offset is not None else len(data)
        payload = data[entry.data_start : end]
        try:
            if entry.method == 0:
                recovered = payload[: entry.compressed_size] if entry.compressed_size else payload
                complete = True
            elif entry.method == 8:
                recovered, complete = inflate_raw_deflate(payload)
            else:
                skipped.append((entry.name, f"unsupported compression method {entry.method}"))
                continue
            if not complete:
                skipped.append((entry.name, f"incomplete compressed stream; recovered {len(recovered)} bytes"))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(recovered)
            extracted += 1
        except Exception as exc:
            skipped.append((entry.name, repr(exc)))
    return extracted, skipped


def count_complete_image_sets(out_root: Path) -> List[Tuple[str, int]]:
    results: List[Tuple[str, int]] = []
    for path in sorted(out_root.rglob("*")):
        if not path.is_dir():
            continue
        fits_count = sum(1 for child in path.iterdir() if child.is_file() and child.suffix.lower() in {".fit", ".fits", ".fts"})
        if fits_count:
            results.append((str(path), fits_count))
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Best-effort salvage for truncated IASC ZIP archives")
    parser.add_argument("--archive", required=True, help="Truncated outer ZIP archive")
    parser.add_argument("--output", default="training_data/recovered_partial", help="Folder for recovered files")
    parser.add_argument("--temp-inner", default="training_data/raw/recovered_inner_formal_partial.zip")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    archive = Path(args.archive).resolve()
    output = Path(args.output).resolve()
    temp_inner = Path(args.temp_inner).resolve()
    if not archive.exists():
        raise FileNotFoundError(archive)

    print(f"Reading outer archive: {archive}")
    inner, _outer_entries = recover_first_deflated_file(archive, temp_inner)
    extracted, skipped = recover_entries_from_local_zip(inner, output)
    print(f"Extracted complete files: {extracted}")
    print(f"Skipped/incomplete files: {len(skipped)}")
    for name, reason in skipped[:20]:
        print(f"  skipped: {name} ({reason})")

    image_sets = count_complete_image_sets(output)
    complete_sets = [(path, count) for path, count in image_sets if count >= 4]
    print(f"Image-set folders with FITS files: {len(image_sets)}")
    print(f"Complete image sets (>=4 FITS): {len(complete_sets)}")
    for path, count in complete_sets:
        print(f"  {count} FITS: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
