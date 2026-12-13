"""Branch-and-bound exacto con enumeración completa para N pequeno.

Para N <= 10 se enumeran todas las permutaciones, por lo que la frontera
obtenida es exacta. Para N mayores se ejecuta una búsqueda en profundidad con
poda por cotas y un presupuesto de tiempo; en ese caso el resultado es la mejor
aproximación encontrada y se marca ``complete=False``.
"""

from __future__ import annotations

import itertools
import math
import random
import time
from typing import Sequence

from common.model import Instance
from common.pareto import Archive

WEIGHTS = [
    (1.0, 0.0, 0.20),
    (0.0, 1.0, 0.20),
    (1.0, 1.0, 0.20),
    (1.0, 2.0, 0.20),
    (2.0, 1.0, 0.20),
    (0.5, 1.0, 0.20),
    (1.0, 0.5, 0.20),
    (1.5, 1.0, 0.20),
]


class _Search:
    def __init__(self, inst: Instance, weights: tuple[float, float, float], deadline: float):
        self.inst = inst
        self.weights = weights
        self.deadline = deadline
        finite_d = [inst.distance[i][j] for i in range(len(inst.nodes)) for j in range(len(inst.nodes)) if inst.feasible_edge[i][j]]
        finite_r = [inst.risk[i][j] for i in range(len(inst.nodes)) for j in range(len(inst.nodes)) if inst.feasible_edge[i][j]]
        self.d_scale = max(finite_d) if finite_d else 1.0
        self.r_scale = max(finite_r) if finite_r else 1.0
        self.n = len(inst.nodes)
        self.min_in = [math.inf] * self.n
        self.min_hub_in = [math.inf] * self.n
        for i in range(self.n):
            for j in range(self.n):
                if i == j or not inst.feasible_edge[i][j]:
                    continue
                c = self.edge_cost(i, j)
                self.min_in[j] = min(self.min_in[j], c)
                if j == 0:
                    self.min_hub_in[i] = min(self.min_hub_in[i], c)
        self.best_scalar = math.inf
        self.best_order: tuple[int, ...] | None = None
        self.nodes = 0
        self.archive = Archive()

    def edge_cost(self, i: int, j: int) -> float:
        if not self.inst.feasible_edge[i][j]:
            return math.inf
        return self.weights[0] * self.inst.distance[i][j] / self.d_scale + self.weights[1] * self.inst.risk[i][j] / self.r_scale

    def objective(self, sol: dict) -> float:
        return (
            self.weights[0] * sol["distance"] / (self.d_scale * max(1, self.inst.n))
            + self.weights[1] * sol["risk"] / (self.r_scale * max(1, self.inst.n))
            + self.weights[2] * sol["recharges"] / max(1.0, self.inst.n / 3.0)
        )

    def search(self, order: list[int], visited: int, remaining: list[int], current: float) -> None:
        self.nodes += 1
        if (self.nodes & 2047) == 0 and time.perf_counter() > self.deadline:
            raise TimeoutError
        if not remaining:
            last = order[-1]
            if not self.inst.feasible_edge[last][0]:
                return
            sol = self.inst.evaluate(order)
            if sol is None:
                return
            self.archive.add(sol)
            value = self.objective(sol)
            if value < self.best_scalar:
                self.best_scalar = value
                self.best_order = tuple(order)
            return

        bound = current + sum(self.min_in[v] for v in remaining) + min((self.min_hub_in[v] for v in remaining), default=math.inf)
        if bound >= self.best_scalar:
            return

        current_node = order[-1]
        candidates = [v for v in remaining if self.inst.feasible_edge[current_node][v]]
        candidates.sort(key=lambda v: (self.edge_cost(current_node, v) + self.min_in[v], self.inst.distance[current_node][v]))
        for nxt in candidates:
            next_remaining = [v for v in remaining if v != nxt]
            self.search(order + [nxt], visited | (1 << nxt), next_remaining, current + self.edge_cost(current_node, nxt))


def _nearest_neighbor(inst: Instance, rng: random.Random, k: int = 4) -> dict | None:
    order: list[int] = []
    remaining = set(inst.destinations)
    current = 0
    while remaining:
        cand = [v for v in remaining if inst.feasible_edge[current][v]]
        if not cand:
            return None
        cand.sort(key=lambda v: inst.distance[current][v] + 8.0 * inst.risk[current][v])
        chosen = cand[rng.randrange(min(k, len(cand)))]
        order.append(chosen)
        remaining.remove(chosen)
        current = chosen
    return inst.evaluate(order)


def _two_opt(inst: Instance, sol: dict, budget: int = 80) -> dict:
    best = sol
    order = list(sol["order"])
    improved = True
    steps = 0
    while improved and steps < budget:
        improved = False
        steps += 1
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                cand = order[:i] + list(reversed(order[i : j + 1])) + order[j + 1 :]
                s = inst.evaluate(cand)
                if s is not None and s["distance"] + 8.0 * s["risk"] + 2.0 * s["recharges"] < best["distance"] + 8.0 * best["risk"] + 2.0 * best["recharges"]:
                    best = s
                    order = cand
                    improved = True
                    break
            if improved:
                break
    return best


def solve(instance: Instance, time_limit: float = 4.0, seed: int = 0) -> dict:
    start = time.perf_counter()
    rng = random.Random(seed)
    archive = Archive()
    complete = False
    nodes_explored = 0

    used_enum = False
    if instance.n <= 10:
        try:
            from exact_bb.exact_enum import solve_enum

            for sol in solve_enum(instance):
                sol["consumption"] = sum(
                    instance.consumption[a][b] for a, b in zip((0, *sol["order"], 0), (*sol["order"], 0))
                )
                archive.add(sol)
            complete = True
            used_enum = True
        except Exception:
            # Si Numba no está disponible se usa la búsqueda con poda.
            used_enum = False

    if not used_enum:
        # Incumbente factible para activar la poda.
        best_incumbent = None
        for _ in range(300):
            sol = _nearest_neighbor(instance, rng, k=5)
            if sol is not None:
                sol = _two_opt(instance, sol, budget=40)
                if best_incumbent is None or sol["distance"] + 8.0 * sol["risk"] + 2.0 * sol["recharges"] < best_incumbent["distance"] + 8.0 * best_incumbent["risk"] + 2.0 * best_incumbent["recharges"]:
                    best_incumbent = sol
                if len(archive) < 30:
                    archive.add(sol)
            if time.perf_counter() - start > 0.35 * time_limit:
                break

        deadline = start + time_limit
        for weights in WEIGHTS:
            remaining_time = deadline - time.perf_counter()
            if remaining_time <= 0.02:
                break
            search = _Search(instance, weights, min(deadline, time.perf_counter() + remaining_time / max(1, len(WEIGHTS))))
            if best_incumbent is not None:
                search.best_order = tuple(best_incumbent["order"])
                search.best_scalar = search.objective(best_incumbent)
            try:
                search.search([0], 1, instance.destinations, 0.0)
            except TimeoutError:
                pass
            archive.extend(search.archive.entries)
            nodes_explored += search.nodes
            if search.best_order is not None:
                sol = instance.evaluate(search.best_order)
                if sol is not None:
                    archive.add(sol)
                    if best_incumbent is None or sol["distance"] + 8.0 * sol["risk"] + 2.0 * sol["recharges"] < best_incumbent["distance"] + 8.0 * best_incumbent["risk"] + 2.0 * best_incumbent["recharges"]:
                        best_incumbent = sol

    elapsed = time.perf_counter() - start
    return {
        "algorithm": "exact_bb",
        "instance": instance.name,
        "n": instance.n,
        "elapsed": elapsed,
        "nodes": nodes_explored,
        "complete": complete,
        "archive": [dict(s) for s in archive],
        "best": min(archive.entries, key=lambda s: (s["distance"] + 8.0 * s["risk"] + 2.0 * s["recharges"])) if archive.entries else None,
    }
