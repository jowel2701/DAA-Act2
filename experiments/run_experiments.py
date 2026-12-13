#!/usr/bin/env python3
"""Ejecuta los experimentos con cinco réplicas por algoritmo e instancia."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import psutil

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
REPLICAS = 5


def main() -> None:
    results = []
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for instance_path in sorted((ROOT / "instances").glob("urban_n*.json")):
        inst = load_instance(instance_path)
        for algo, (solver, limit) in ALGOS.items():
            if algo == "exact_bb":
                # Compilación JIT de Numba fuera de las réplicas medidas.
                solver(inst, time_limit=limit, seed=999)
            for rep in range(REPLICAS):
                seed = 1000 + 37 * rep
                process = psutil.Process()
                start_rss = process.memory_info().rss
                peak_rss = [start_rss]
                stop = [False]

                def sampler():
                    while not stop[0]:
                        try:
                            peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
                        except Exception:
                            pass
                        time.sleep(0.002)

                thread = threading.Thread(target=sampler, daemon=True)
                thread.start()
                t0 = time.perf_counter()
                result = solver(inst, time_limit=limit, seed=seed)
                elapsed = time.perf_counter() - t0
                stop[0] = True
                thread.join(timeout=0.1)
                result["elapsed"] = float(elapsed)
                result["peak_mb"] = max(0.0, (peak_rss[0] - start_rss) / (1024 * 1024))
                result["rep"] = rep
                results.append(result)
                print(
                    f"{inst.name:10s} {algo:14s} rep={rep} "
                    f"t={elapsed:7.3f}s mem={result['peak_mb']:6.2f}MB "
                    f"arch={len(result['archive']):2d} complete={result['complete']}"
                )
    (out_dir / "raw.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nGuardado {out_dir / 'raw.json'} ({len(results)} ejecuciones)")


if __name__ == "__main__":
    main()
