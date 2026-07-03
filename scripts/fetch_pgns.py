"""Fetch extra PGNs into data/raw/ (gitignored) for users who want more data.

The bundled experiments only use the six public-domain games embedded in
data/games.py; this script is optional. It downloads a month of games from the
Lichess elite database mirror or a user-supplied URL.

Usage:
    python scripts/fetch_pgns.py --url <pgn-or-pgn.zst url> [--out data/raw]
"""

from __future__ import annotations

import argparse
import pathlib
import urllib.request


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--url",
        default="https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst",
        help="URL of a PGN (optionally .zst-compressed) file to download",
    )
    ap.add_argument("--out", default="data/raw", help="output directory (gitignored)")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / args.url.rsplit("/", 1)[-1]
    print(f"downloading {args.url} -> {dest}")
    urllib.request.urlretrieve(args.url, dest)
    print(f"done: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    if dest.suffix == ".zst":
        print("note: decompress with `zstd -d` before use")


if __name__ == "__main__":
    main()
