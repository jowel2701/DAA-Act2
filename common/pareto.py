"""Frontera de Pareto, hipervolumen y diversidad."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

Objective = tuple[float, float, int]


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y + 1e-12 for x, y in zip(a, b)) and any(x < y - 1e-12 for x, y in zip(a, b))


def objective_tuple(sol: dict) -> Objective:
    return (
        float(sol["distance"]),
        float(sol["risk"]),
        int(sol["recharges"]),
    )


def pareto_filter(solutions: Iterable[dict]) -> list[dict]:
    result: list[dict] = []
    for sol in solutions:
        obj = objective_tuple(sol)
        if any(dominates(objective_tuple(other), obj) for other in result):
            continue
        result = [other for other in result if not dominates(obj, objective_tuple(other))]
        if not any(abs(obj[0] - objective_tuple(o)[0]) < 1e-9 and abs(obj[1] - objective_tuple(o)[1]) < 1e-9 and obj[2] == objective_tuple(o)[2] for o in result):
            copy = dict(sol)
            copy["order"] = tuple(sol["order"])
            result.append(copy)
    return result


@dataclass
class Archive:
    entries: list[dict] = field(default_factory=list)

    def add(self, sol: dict) -> bool:
        obj = objective_tuple(sol)
        for current in self.entries:
            if dominates(objective_tuple(current), obj):
                return False
        self.entries = [e for e in self.entries if not dominates(obj, objective_tuple(e))]
        if not any(
            abs(obj[0] - objective_tuple(e)[0]) < 1e-9
            and abs(obj[1] - objective_tuple(e)[1]) < 1e-9
            and obj[2] == objective_tuple(e)[2]
            for e in self.entries
        ):
            copy = dict(sol)
            copy["order"] = tuple(sol["order"])
            self.entries.append(copy)
        return True

    def extend(self, solutions: Iterable[dict]) -> None:
        for sol in solutions:
            self.add(sol)

    def sorted(self) -> list[dict]:
        return sorted(self.entries, key=lambda s: (s["distance"], s["risk"], s["recharges"]))

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.sorted())


def hypervolume_2d(points: Iterable[Sequence[float]], reference: Sequence[float]) -> float:
    """Hipervolumen 2D de minimización; points=(distancia, riesgo)."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    pts = [p for p in pts if p[0] <= reference[0] and p[1] <= reference[1]]
    if not pts:
        return 0.0
    pts = [p for p in pts if not any(q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1]) for q in pts)]
    pts.sort()
    area = 0.0
    for i, (x, y) in enumerate(pts):
        next_x = pts[i + 1][0] if i + 1 < len(pts) else reference[0]
        area += max(0.0, next_x - x) * max(0.0, reference[1] - y)
    return area


def diversity_2d(points: Iterable[Sequence[float]], ideal: Sequence[float], nadir: Sequence[float]) -> float:
    """Distancia media al vecino más próximo en el espacio normalizado."""
    pts = []
    for p in points:
        span = [max(1e-9, nadir[k] - ideal[k]) for k in (0, 1)]
        pts.append(((p[0] - ideal[0]) / span[0], (p[1] - ideal[1]) / span[1]))
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for i, p in enumerate(pts):
        total += min(math.dist(p, q) for j, q in enumerate(pts) if i != j)
    return total / len(pts)
