"""Búsqueda local y utilidades compartidas por los tres enfoques."""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence

from common.geometry import segments_intersect
from common.model import Instance

# Pesos de la función escalar de comparación: distancia + 8·riesgo + 2·recargas.
# Se usa para elegir la "mejor" solución de cada archivo en tablas y figuras.
COMPROMISE = (1.0, 8.0, 2.0)


def compromise(sol: dict) -> float:
    """Función escalar con la que se elige la solución de compromiso."""
    return COMPROMISE[0] * sol["distance"] + COMPROMISE[1] * sol["risk"] + COMPROMISE[2] * sol["recharges"]


def nearest_neighbor(
    inst: Instance, rng: random.Random, key: Callable[[int, int], float], k: int = 4
) -> list[int] | None:
    """Orden de visita por vecino más cercano aleatorizado entre los k mejores."""
    order: list[int] = []
    remaining = set(inst.destinations)
    current = 0
    while remaining:
        cand = [v for v in remaining if inst.feasible_edge[current][v]]
        if not cand:
            return None
        cand.sort(key=lambda v: key(current, v))
        chosen = cand[rng.randrange(min(k, len(cand)))]
        order.append(chosen)
        remaining.remove(chosen)
        current = chosen
    return order


def two_opt(
    inst: Instance,
    sol: dict,
    key: Callable[[dict], float],
    budget: int = 80,
) -> dict:
    """2-opt clásico: invierte segmentos si la función escalar mejora."""
    best = sol
    order = list(sol["order"])
    steps = 0
    improved = True
    while improved and steps < budget:
        improved = False
        steps += 1
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                cand = order[:i] + list(reversed(order[i : j + 1])) + order[j + 1 :]
                s = inst.evaluate(cand)
                if s is not None and key(s) < key(best):
                    best = s
                    order = cand
                    improved = True
                    break
            if improved:
                break
    return best


def random_feasible(inst: Instance, rng: random.Random, attempts: int = 2500) -> dict | None:
    """Permutación aleatoria factible, para garantizar al menos una solución."""
    order = list(inst.destinations)
    for _ in range(attempts):
        rng.shuffle(order)
        sol = inst.evaluate(order)
        if sol is not None:
            return sol
    return None


def normalize_edges(inst: Instance) -> tuple[float, float]:
    """Máxima distancia y máximo riesgo por arista, para normalizar objetivos."""
    n = len(inst.nodes)
    ds = [inst.distance[i][j] for i in range(n) for j in range(n) if inst.feasible_edge[i][j]]
    rs = [inst.risk[i][j] for i in range(n) for j in range(n) if inst.feasible_edge[i][j]]
    return (max(ds) if ds else 1.0, max(rs) if rs else 1.0)


def route_length(inst: Instance, order: Sequence[int]) -> float:
    route = inst.route_nodes(order)
    return sum(inst.distance[a][b] for a, b in zip(route, route[1:]))


def tour_cost(inst: Instance, order: Sequence[int], weights: tuple[float, float, float]) -> float:
    """Coste escalar de una ruta completa (inf si alguna arista no existe)."""
    route = inst.route_nodes(order)
    total = 0.0
    for a, b in zip(route, route[1:]):
        if not inst.feasible_edge[a][b]:
            return math.inf
        total += (
            weights[0] * inst.distance[a][b]
            + weights[1] * inst.risk[a][b]
            + 0.25 * inst.consumption[a][b]
        )
    return total


def convex_hull(points: list[tuple[float, float, int]]) -> list[int]:
    """Envolvente convexa (recorrido de Andrew); devuelve los identificadores."""
    pts = sorted(points)
    if len(pts) <= 2:
        return [p[2] for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [p[2] for p in lower[:-1] + upper[:-1]]


def hull_order(inst: Instance, weights: tuple[float, float, float]) -> list[int]:
    """Envolvente convexa desde el destino más cercano al hub y luego inserción."""
    puntos = [(inst.nodes[v].x, inst.nodes[v].y, v) for v in inst.destinations]
    hull = convex_hull(puntos)
    if not hull:
        return []
    hub = inst.nodes[0]
    inicio = min(
        range(len(hull)),
        key=lambda k: math.dist((inst.nodes[hull[k]].x, inst.nodes[hull[k]].y), hub.point),
    )
    order = hull[inicio:] + hull[:inicio]
    restantes = [v for v in inst.destinations if v not in hull]
    while restantes:
        mejor = None
        for v in restantes:
            for k in range(len(order) + 1):
                coste = tour_cost(inst, order[:k] + [v] + order[k:], weights)
                if mejor is None or coste < mejor[0]:
                    mejor = (coste, k, v)
        _, k, v = mejor
        order = order[:k] + [v] + order[k:]
        restantes.remove(v)
    return order


def crossings(inst: Instance, order: Sequence[int]) -> list[tuple[int, int]]:
    """Pares de aristas no contiguas del ciclo que se cruzan en el mapa."""
    route = inst.route_nodes(order)
    pts = [inst.nodes[v].point for v in route]
    out = []
    m = len(pts) - 1
    for i in range(m):
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue
            if segments_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                out.append((i, j))
    return out


def uncross(inst: Instance, sol: dict, weights: tuple[float, float, float]) -> dict:
    """2-opt restringido a los pares de aristas que se cruzan."""
    best = sol
    improved = True
    while improved:
        improved = False
        base = tour_cost(inst, list(best["order"]), weights)
        for i, j in crossings(inst, list(best["order"])):
            order = list(best["order"])
            cand = order[: i + 1] + list(reversed(order[i + 1 : j + 1])) + order[j + 1 :]
            nuevo = inst.evaluate(cand)
            if nuevo is not None and tour_cost(inst, cand, weights) < base - 1e-9:
                best = nuevo
                improved = True
                break
    return best
