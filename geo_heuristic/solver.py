"""Heurística geométrica: envolvente convexa, inserción y 2-opt sin cruces.

Construcción: envolvente convexa de los destinos (Andrew) recorrida desde el
destino más cercano al hub, inserción del resto en la posición más barata y
mejora con 2-opt, primero eliminando cruces de segmentos (test del tema 7) y
después con la búsqueda local clásica. Se repite con varios vectores de pesos y
varios órdenes, y el archivo de Pareto conserva lo no dominado.
"""

from __future__ import annotations

import math
import random
import time

from common.model import Instance
from common.pareto import Archive
from common.search import (
    compromise,
    crossings,
    hull_order,
    nearest_neighbor,
    random_feasible,
    tour_cost,
    two_opt,
    uncross,
)

WEIGHTS = [
    (1.0, 0.0, 0.25),
    (0.0, 1.0, 0.25),
    (1.0, 1.0, 0.25),
    (1.0, 2.0, 0.25),
    (2.0, 1.0, 0.25),
    (0.5, 1.5, 0.25),
]


def solve(instance: Instance, time_limit: float = 1.0, seed: int = 0, restarts: int = 36) -> dict:
    start = time.perf_counter()
    rng = random.Random(seed)
    archive = Archive()

    # Construcciones deterministas: envolvente convexa y barrido angular.
    for weights in WEIGHTS:
        order = hull_order(instance, weights)
        sol = instance.evaluate(order) if order else None
        if sol is not None:
            sol = uncross(instance, sol, weights)
            sol = two_opt(instance, sol, lambda s, w=weights: tour_cost(instance, list(s["order"]), w), budget=12)
            archive.add(sol)

    hub = instance.nodes[0]
    angular = sorted(
        instance.destinations,
        key=lambda v: math.atan2(instance.nodes[v].y - hub.y, instance.nodes[v].x - hub.x),
    )
    for weights in WEIGHTS[:3]:
        sol = instance.evaluate(angular)
        if sol is not None:
            archive.add(uncross(instance, sol, weights))

    fallback = random_feasible(instance, rng, attempts=300)
    if fallback is not None:
        archive.add(fallback)

    # Reinicios aleatorizados: vecino más cercano entre los k mejores.
    for r in range(restarts):
        if time.perf_counter() - start > time_limit:
            break
        weights = WEIGHTS[r % len(WEIGHTS)]
        order = nearest_neighbor(
            instance,
            rng,
            lambda a, b, w=weights: w[0] * instance.distance[a][b] + w[1] * instance.risk[a][b]
            + 0.02 * instance.consumption[a][b],
            k=3 + (r % 3),
        )
        if order is None:
            continue
        sol = instance.evaluate(order)
        if sol is None:
            continue
        sol = uncross(instance, sol, weights)
        sol = two_opt(instance, sol, lambda s, w=weights: tour_cost(instance, list(s["order"]), w), budget=18)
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
        "best": min(archive.entries, key=compromise) if archive.entries else None,
    }
