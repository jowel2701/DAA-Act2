#!/usr/bin/env python3
"""Ejecuta los experimentos: cinco réplicas por algoritmo e instancia."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.model import load_instance
from exact_bb.solver import solve as solve_exact, _warmup
from geo_heuristic.solver import solve as solve_geo
from metaheuristic.solver import solve as solve_meta

ALGOS = {
    "exact_bb": (solve_exact, 4.0),
    "geo_heuristic": (solve_geo, 1.0),
    "metaheuristic": (solve_meta, 2.0),
}
REPLICAS = 5
SEMILLA_BASE = 1000


def main() -> None:
    resultados = []
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Compilación de Numba fuera de las réplicas medidas.
    _warmup()
    for instance_path in sorted((ROOT / "instances").glob("urban_n*.json")):
        inst = load_instance(instance_path)
        for algo, (solver, limite) in ALGOS.items():
            for rep in range(REPLICAS):
                seed = SEMILLA_BASE + 37 * rep
                t0 = time.perf_counter()
                result = solver(inst, time_limit=limite, seed=seed)
                elapsed = time.perf_counter() - t0
                result["elapsed"] = float(elapsed)
                result["rep"] = rep
                resultados.append(result)
                print(
                    f"{inst.name:10s} {algo:14s} rep={rep} "
                    f"t={elapsed:6.3f}s arch={len(result['archive']):2d} "
                    f"completo={result['complete']}",
                    flush=True,
                )
    (out_dir / "raw.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nGuardado {out_dir / 'raw.json'} ({len(resultados)} ejecuciones)")


if __name__ == "__main__":
    main()
