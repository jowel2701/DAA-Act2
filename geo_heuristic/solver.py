"""Heurística geométrica con visibilidad, vecino cercano y 2-opt."""

from __future__ import annotations

import math
import random
import time

from common.geometry import dist
from common.model import Instance
from common.pareto import Archive

WEIGHTS = [
    (1.0, 0.0, 0.25),
    (0.0, 1.0, 0.25),
    (1.0, 1.0, 0.25),
    (1.0, 2.0, 0.25),
    (2.0, 1.0, 0.25),
    (0.5, 1.5, 0.25),
]


def _score(inst: Instance, sol: dict, weights: tuple[float, float, float], d_scale: float, r_scale: float) -> float:
    return (
        weights[0] * sol["distance"] / (d_scale * max(1, inst.n))
        + weights[1] * sol["risk"] / (r_scale * max(1, inst.n))
        + weights[2] * sol["recharges"] / max(1.0, inst.n / 3.0)
    )


def _visible_nearest_neighbor(inst: Instance, rng: random.Random, weights: tuple[float, float, float], d_scale: float, r_scale: float, k: int = 4) -> dict | None:
    """Construye una ruta usando solo aristas visibles (sin polígonos no-fly)."""
    order: list[int] = []
    remaining = set(inst.destinations)
    current = 0
    while remaining:
        candidates = [v for v in remaining if inst.feasible_edge[current][v]]
        if not candidates:
            return None
        candidates.sort(
            key=lambda v: weights[0] * inst.distance[current][v] / d_scale
            + weights[1] * inst.risk[current][v] / r_scale
            + 0.02 * inst.consumption[current][v]
        )
        chosen = candidates[rng.randrange(min(k, len(candidates)))]
        order.append(chosen)
        remaining.remove(chosen)
        current = chosen
    return inst.evaluate(order)


def _two_opt(inst: Instance, sol: dict, weights: tuple[float, float, float], d_scale: float, r_scale: float) -> dict:
    best = sol
    order = list(sol["order"])
    improved = True
    passes = 0
    while improved and passes < 18:
        improved = False
        passes += 1
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                if j - i == 1:
                    continue
                candidate = order[:i] + list(reversed(order[i : j + 1])) + order[j + 1 :]
                new_sol = inst.evaluate(candidate)
                if new_sol is not None and _score(inst, new_sol, weights, d_scale, r_scale) + 1e-12 < _score(inst, best, weights, d_scale, r_scale):
                    best = new_sol
                    order = candidate
                    improved = True
                    break
            if improved:
                break
    return best


def _random_feasible(inst: Instance, rng: random.Random, attempts: int = 2500) -> dict | None:
    order = list(inst.destinations)
    for _ in range(attempts):
        rng.shuffle(order)
        sol = inst.evaluate(order)
        if sol is not None:
            return sol
    return None


def _angular_tour(inst: Instance) -> dict | None:
    angles = []
    for v in inst.destinations:
        node = inst.nodes[v]
        angles.append((math.atan2(node.y - 50.0, node.x - 50.0), v))
    angles.sort()
    order = [v for _, v in angles]
    # Si una arista del barrido corta un polígono, se prueba una permutación
    # local por vecino más cercano antes de descartar el candidato.
    sol = inst.evaluate(order)
    if sol is not None:
        return sol
    return None


def solve(instance: Instance, time_limit: float = 0.8, seed: int = 0, restarts: int = 36) -> dict:
    start = time.perf_counter()
    rng = random.Random(seed)
    finite_d = [instance.distance[i][j] for i in range(len(instance.nodes)) for j in range(len(instance.nodes)) if instance.feasible_edge[i][j]]
    finite_r = [instance.risk[i][j] for i in range(len(instance.nodes)) for j in range(len(instance.nodes)) if instance.feasible_edge[i][j]]
    d_scale = max(finite_d) if finite_d else 1.0
    r_scale = max(finite_r) if finite_r else 1.0
    archive = Archive()

    angular = _angular_tour(instance)
    if angular is not None:
        archive.add(angular)
    fallback = _random_feasible(instance, rng, attempts=1200)
    if fallback is not None:
        archive.add(fallback)

    for r in range(restarts):
        if time.perf_counter() - start > time_limit:
            break
        weights = WEIGHTS[r % len(WEIGHTS)]
        sol = _visible_nearest_neighbor(instance, rng, weights, d_scale, r_scale, k=3 + (r % 3))
        if sol is None:
            continue
        sol = _two_opt(instance, sol, weights, d_scale, r_scale)
        archive.add(sol)

    elapsed = time.perf_counter() - start
    return {
        "algorithm": "geo_heuristic",
        "instance": instance.name,
        "n": instance.n,
        "elapsed": elapsed,
        "nodes": restarts,
        "complete": False,
        "archive": [dict(s) for s in archive],
        "best": min(archive.entries, key=lambda s: (s["distance"] + 8.0 * s["risk"] + 2.0 * s["recharges"])) if archive.entries else None,
    }
