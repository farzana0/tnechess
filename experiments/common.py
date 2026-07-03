"""Shared plumbing for the experiment scripts."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

RESULTS = REPO / "results"
FIGURES = REPO / "figures"


def make_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    return ap


def save_json(name: str, payload: dict, seed: int) -> pathlib.Path:
    RESULTS.mkdir(exist_ok=True)
    payload = {"seed": seed, "generated_by": name, **payload}
    path = RESULTS / f"{name}.json"

    def _np(o):
        import numpy as np

        if isinstance(o, (np.integer, np.floating, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not JSON serializable: {type(o)}")

    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False, default=_np)
    print(f"wrote {path}")
    return path


def save_csv(name: str, rows: list[dict]) -> pathlib.Path:
    import csv

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")
    return path


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.t0
