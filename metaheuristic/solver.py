"""Simulated annealing multiobjetivo con archivo de Pareto.

El estado es una permutación de los destinos. En cada iteración se genera un
vecino (intercambio, inversión o recolocación) y se acepta si mejora la energía
escalar o con probabilidad exp(-Δ/T). Cada solución aceptada se guarda en el
archivo de Pareto, y al final de cada reinicio se pule el mejor individuo con
2-opt, de modo que el resultado no depende de una única trayectoria.
"""

from __future__ import annotations

import math
import random
import time

from common.model import Instance
from common.pareto import Archive
from common.search import compromise, nearest_neighbor, random_feasible, two_opt

WEIGHTS = [
    (1.0, 0.0, 0.20),
    (0.0, 1.0, 0.20),
    (1.0, 1.0, 0.20),
    (1.0, 2.0, 0.20),
    (2.0, 1.0, 0.20),
    (0.4, 1.0, 0.20),
    (1.0, 0.4, 0.20),
]

T_INICIAL = 0.18
T_FINAL = 0.002


def _energy(inst: Instance, sol: dict, weights: tuple[float, float, float],
            d_ref: float, r_ref: float) -> float:
    return (
        weights[0] * sol["distance"] / d_ref
        + weights[1] * sol["risk"] / r_ref
        + weights[2] * sol["recharges"] / max(1.0, inst.n / 3.0)
    )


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
        valor = arr.pop(i)
        arr.insert(j, valor)
    return tuple(arr)


def solve(instance: Instance, time_limit: float = 2.0, seed: int = 0,
          restarts: int = 7, iterations: int = 6000) -> dict:
    start = time.perf_counter()
    rng = random.Random(seed)
    n = len(instance.nodes)
    ds = [instance.distance[i][j] for i in range(n) for j in range(n) if instance.feasible_edge[i][j]]
    rs = [instance.risk[i][j] for i in range(n) for j in range(n) if instance.feasible_edge[i][j]]
    d_ref = max(ds) * max(1, instance.n) if ds else 1.0
    r_ref = max(rs) * max(1, instance.n) if rs else 1.0
    archive = Archive()

    for restart in range(restarts):
        if time.perf_counter() - start > time_limit:
            break
        weights = WEIGHTS[restart % len(WEIGHTS)]
        if restart % 2 == 0:
            order = nearest_neighbor(
                instance, rng,
                lambda a, b, w=weights: w[0] * instance.distance[a][b]
                + w[1] * instance.risk[a][b] + 0.02 * instance.consumption[a][b],
                k=5,
            )
            initial = instance.evaluate(order) if order is not None else None
        else:
            initial = None
        if initial is None:
            initial = random_feasible(instance, rng, attempts=800)
        if initial is None:
            continue

        current = initial
        actual = _energy(instance, current, weights, d_ref, r_ref)
        best, best_energy = current, actual
        archive.add(current)

        temperature = T_INICIAL
        alpha = (T_FINAL / T_INICIAL) ** (1.0 / max(1, iterations))
        for _ in range(iterations):
            if time.perf_counter() - start > time_limit:
                break
            cand_order = _neighbor(current["order"], rng)
            candidate = instance.evaluate(cand_order)
            if candidate is None:
                temperature *= alpha
                continue
            energy = _energy(instance, candidate, weights, d_ref, r_ref)
            delta = energy - actual
            if delta <= 0.0 or rng.random() < math.exp(-delta / max(1e-12, temperature)):
                current, actual = candidate, energy
                archive.add(candidate)
                if actual < best_energy:
                    best, best_energy = current, actual
            temperature *= alpha

        best = two_opt(
            instance, best,
            lambda s, w=weights: _energy(instance, s, w, d_ref, r_ref),
            budget=25,
        )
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
        "best": min(archive.entries, key=compromise) if archive.entries else None,
    }
