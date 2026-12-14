"""Frontera de Pareto, hipervolumen y diversidad."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

Objective = tuple[float, float, int]


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y + 1e-12 for x, y in zip(a, b)) and any(x < y - 1e-12 for x, y in zip(a, b))


def weakly_dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y + 1e-12 for x, y in zip(a, b))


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
        if not any(
            abs(obj[0] - objective_tuple(o)[0]) < 1e-9
            and abs(obj[1] - objective_tuple(o)[1]) < 1e-9
            and obj[2] == objective_tuple(o)[2]
            for o in result
        ):
            copy = dict(sol)
            copy["order"] = tuple(sol["order"])
            result.append(copy)
    return result


@dataclass
class Archive:
    entries: list[dict] = field(default_factory=list)

    def add(self, sol: dict) -> bool:
        obj = objective_tuple(sol)
        if any(dominates(objective_tuple(current), obj) for current in self.entries):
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

    def front_2d(self) -> list[tuple[float, float]]:
        """Proyección no dominada en (distancia, riesgo)."""
        pts = sorted((s["distance"], s["risk"]) for s in self.entries)
        front: list[tuple[float, float]] = []
        for p in pts:
            if any(q[0] <= p[0] + 1e-12 and q[1] <= p[1] + 1e-12 for q in front):
                continue
            front.append(p)
        return front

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
    pts = [
        p
        for p in pts
        if not any(q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1]) for q in pts)
    ]
    pts.sort()
    area = 0.0
    for i, (x, y) in enumerate(pts):
        next_x = pts[i + 1][0] if i + 1 < len(pts) else reference[0]
        area += max(0.0, next_x - x) * max(0.0, reference[1] - y)
    return area


def reference_from_front(points: Iterable[Sequence[float]], margin: float = 0.10) -> tuple[float, float]:
    """Punto de referencia del hipervolumen: nadir de la frontera 2D más un margen.

    Se calcula sobre las soluciones no dominadas en (distancia, riesgo), no
    sobre todas las del archivo, para que una solución aleatoria dominada no
    desplace la referencia y falsee la comparación.
    """
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    front: list[tuple[float, float]] = []
    for p in pts:
        if any(q[0] <= p[0] and q[1] <= p[1] for q in front):
            continue
        front.append(p)
    if not front:
        return (1.0, 1.0)
    far = max(front, key=lambda p: p[0])
    high = max(front, key=lambda p: p[1])
    span_x = max(1.0, far[0] - min(p[0] for p in front))
    span_y = max(1e-6, high[1] - min(p[1] for p in front))
    return (far[0] + margin * span_x, high[1] + max(0.10, margin * span_y))


def diversity_2d(
    points: Iterable[Sequence[float]],
    ideal: Sequence[float],
    nadir: Sequence[float],
) -> float:
    """Distancia media entre todos los pares de soluciones, normalizado.

    Es la métrica que pide el enunciado ("distancia media entre soluciones").
    Cada objetivo se escala con el rango ideal-nadir de la frontera conjunta.
    """
    raw = list(points)
    if len(raw) < 2:
        return 0.0
    span = [max(1e-9, nadir[k] - ideal[k]) for k in (0, 1)]
    pts = [((p[0] - ideal[0]) / span[0], (p[1] - ideal[1]) / span[1]) for p in raw]
    total = 0.0
    pairs = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            total += math.dist(pts[i], pts[j])
            pairs += 1
    return total / pairs if pairs else 0.0
