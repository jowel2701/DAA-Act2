#!/usr/bin/env python3
"""Mide memoria pico de las estructuras Python con tracemalloc."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.model import load_instance
from exact_bb.solver import solve as solve_exact
from geo_heuristic.solver import solve as solve_geo
from metaheuristic.solver import solve as solve_meta

ALGOS = {
    "exact_bb": (solve_exact, 4.0),
    "geo_heuristic": (solve_geo, 1.0),
    "metaheuristic": (solve_meta, 2.0),
}


def main() -> None:
    rows = []
    for instance_path in sorted((ROOT / "instances").glob("urban_n*.json")):
        inst = load_instance(instance_path)
        for algo, (solver, limit) in ALGOS.items():
            solver(inst, time_limit=limit, seed=999)  # calienta JIT/cachés
            tracemalloc.start()
            result = solver(inst, time_limit=limit, seed=1000)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append(
                {
                    "instance": inst.name,
                    "n": inst.n,
                    "algo": algo,
                    "peak_py_mb": peak / (1024 * 1024),
                    "elapsed": result["elapsed"],
                }
            )
            print(f"{inst.name:10s} {algo:14s} {peak / (1024 * 1024):8.3f} MB")
    (ROOT / "results" / "memory.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
