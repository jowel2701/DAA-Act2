"""Simulated annealing multiobjetivo con archivo de Pareto."""

from __future__ import annotations

import math
import random
import time

from common.model import Instance
from common.pareto import Archive

WEIGHTS = [
    (1.0, 0.0, 0.20),
    (0.0, 1.0, 0.20),
    (1.0, 1.0, 0.20),
    (1.0, 2.0, 0.20),
    (2.0, 1.0, 0.20),
    (0.4, 1.0, 0.20),
    (1.0, 0.4, 0.20),
]


def _nearest(inst: Instance, rng: random.Random, k: int = 5) -> dict | None:
    order: list[int] = []
    remaining = set(inst.destinations)
    current = 0
    while remaining:
        cand = [v for v in remaining if inst.feasible_edge[current][v]]
        if not cand:
            return None
        cand.sort(key=lambda v: inst.distance[current][v] + 6.0 * inst.risk[current][v])
        chosen = cand[rng.randrange(min(k, len(cand)))]
        order.append(chosen)
        remaining.remove(chosen)
        current = chosen
    return inst.evaluate(order)


def _energy(inst: Instance, sol: dict, weights: tuple[float, float, float], d_ref: float, r_ref: float) -> float:
    return (
        weights[0] * sol["distance"] / d_ref
        + weights[1] * sol["risk"] / r_ref
        + weights[2] * sol["recharges"] / max(1.0, inst.n / 3.0)
    )


def _random_feasible(inst: Instance, rng: random.Random, attempts: int = 2500) -> dict | None:
    order = list(inst.destinations)
    for _ in range(attempts):
        rng.shuffle(order)
        sol = inst.evaluate(order)
        if sol is not None:
            return sol
    return None


def _two_opt(inst: Instance, sol: dict, weights: tuple[float, float, float], d_ref: float, r_ref: float, budget: int = 25) -> dict:
    best = sol
    order = list(sol["order"])
    steps = 0
    improved = True
    while improved and steps < budget:
        improved = False
        steps += 1
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                if j - i == 1:
                    continue
                cand = order[:i] + list(reversed(order[i : j + 1])) + order[j + 1 :]
                new_sol = inst.evaluate(cand)
                if new_sol is not None and _energy(inst, new_sol, weights, d_ref, r_ref) + 1e-12 < _energy(inst, best, weights, d_ref, r_ref):
                    best = new_sol
                    order = cand
                    improved = True
                    break
            if improved:
                break
    return best


def _neighbor(order: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    arr = list(order)
    n = len(arr)
    kind = rng.random()
    if kind < 0.42:
        i, j = rng.sample(range(n), 2)
        arr[i], arr[j] = arr[j], arr[i]
    elif kind < 0.80:
        i, j = sorted(rng.sample(range(n), 2))
        arr[i : j + 1] = reversed(arr[i : j + 1])
    else:
        i, j = rng.sample(range(n), 2)
        value = arr.pop(i)
        arr.insert(j, value)
    return tuple(arr)


def solve(instance: Instance, time_limit: float = 2.0, seed: int = 0, restarts: int = 7, iterations: int = 6000) -> dict:
    start = time.perf_counter()
    rng = random.Random(seed)
    finite_d = [instance.distance[i][j] for i in range(len(instance.nodes)) for j in range(len(instance.nodes)) if instance.feasible_edge[i][j]]
    finite_r = [instance.risk[i][j] for i in range(len(instance.nodes)) for j in range(len(instance.nodes)) if instance.feasible_edge[i][j]]
    d_ref = max(finite_d) * max(1, instance.n) if finite_d else 1.0
    r_ref = max(finite_r) * max(1, instance.n) if finite_r else 1.0
    archive = Archive()

    for restart in range(restarts):
        if time.perf_counter() - start > time_limit:
            break
        weights = WEIGHTS[restart % len(WEIGHTS)]
        initial = _nearest(instance, rng, k=5) if restart % 2 == 0 else None
        if initial is None:
            initial = _random_feasible(instance, rng)
        if initial is None:
            continue
        current = initial
        current_energy = _energy(instance, current, weights, d_ref, r_ref)
        best = current
        best_energy = current_energy
        archive.add(current)

        t0 = 0.18
        t_end = 0.002
        alpha = (t_end / t0) ** (1.0 / max(1, iterations))
        temperature = t0
        for _ in range(iterations):
            if time.perf_counter() - start > time_limit:
                break
            candidate_order = _neighbor(current["order"], rng)
            candidate = instance.evaluate(candidate_order)
            if candidate is None:
                temperature *= alpha
                continue
            candidate_energy = _energy(instance, candidate, weights, d_ref, r_ref)
            delta = candidate_energy - current_energy
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(1e-12, temperature)):
                current = candidate
                current_energy = candidate_energy
                archive.add(candidate)
                if current_energy < best_energy:
                    best = current
                    best_energy = current_energy
            temperature *= alpha
        best = _two_opt(instance, best, weights, d_ref, r_ref)
        archive.add(best)

    elapsed = time.perf_counter() - start
    return {
        "algorithm": "metaheuristic",
        "instance": instance.name,
        "n": instance.n,
        "elapsed": elapsed,
        "nodes": restarts * iterations,
        "complete": False,
        "archive": [dict(s) for s in archive],
        "best": min(archive.entries, key=lambda s: (s["distance"] + 8.0 * s["risk"] + 2.0 * s["recharges"])) if archive.entries else None,
    }
