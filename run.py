#!/usr/bin/env python3
"""Punto de entrada único para resolver una instancia."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.model import load_instance
from exact_bb.solver import solve as solve_exact
from geo_heuristic.solver import solve as solve_geo
from metaheuristic.solver import solve as solve_meta

ALGOS = {
    "exact": solve_exact,
    "geo": solve_geo,
    "meta": solve_meta,
}


def jsonable(value):
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Rutas multiobjetivo de drones")
    parser.add_argument("--instance", required=True, help="ruta al JSON de instancia")
    parser.add_argument("--algo", choices=[*ALGOS, "all"], default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--out", default=None, help="archivo JSON de salida")
    args = parser.parse_args()

    inst = load_instance(args.instance)
    names = list(ALGOS) if args.algo == "all" else [args.algo]
    results = []
    for name in names:
        if args.time_limit is not None:
            result = ALGOS[name](inst, time_limit=args.time_limit, seed=args.seed)
        else:
            result = ALGOS[name](inst, seed=args.seed)
        results.append(result)
        best = result.get("best")
        if best:
            print(
                f"{name:9s} n={inst.n:2d} t={result['elapsed']:.3f}s "
                f"archivo={len(result['archive'])} "
                f"d={best['distance']:.2f} r={best['risk']:.2f} q={best['recharges']}"
            )
        else:
            print(f"{name:9s} n={inst.n:2d} sin solución")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(jsonable(results), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
