#!/usr/bin/env python3
"""Decompress the zstandard JSONL data files to plain .jsonl next to them.

Usage:
    pip install zstandard
    python decompress.py

Released into the public domain (CC0).
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import zstandard
except ImportError:
    sys.exit("This helper needs the 'zstandard' package:  pip install zstandard\n"
             "(or use the CLI:  zstd -d data/annotations.jsonl.zst -o annotations.jsonl)")

DATA = Path(__file__).resolve().parent / "data"


def main() -> int:
    files = sorted(DATA.glob("*.jsonl.zst"))
    if not files:
        sys.exit(f"no .jsonl.zst files found in {DATA}")
    dctx = zstandard.ZstdDecompressor()
    for src in files:
        dst = src.with_suffix("")  # strip .zst -> *.jsonl
        lines = 0
        with src.open("rb") as fin, dst.open("wb") as fout:
            with dctx.stream_reader(fin) as reader:
                for chunk in iter(lambda: reader.read(1 << 22), b""):
                    lines += chunk.count(b"\n")
                    fout.write(chunk)
        print(f"{src.name} -> {dst.name}  ({lines:,} records, {dst.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
