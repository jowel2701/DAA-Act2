"""Modelo de instancia, evaluación de rutas y métricas multiobjetivo.

Cada par de nodos tiene un tramo que evita las zonas no-fly: si el segmento
directo es visible se usa tal cual y, si no, el dron las rodea por sus vértices
(ver ``common.visibility``). La distancia, el riesgo y el consumo se calculan
sobre el tramo completo.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from common.geometry import dist, segment_inside_length, segment_polygon_intersects
from common.visibility import VisibilityGraph

Point = tuple[float, float]


@dataclass(frozen=True)
class Node:
    id: int
    x: float
    y: float
    charge: bool = False

    @property
    def point(self) -> Point:
        return (self.x, self.y)


@dataclass(frozen=True)
class Zone:
    id: str
    vertices: tuple[Point, ...]
    weight: float = 1.0


@dataclass
class Instance:
    name: str
    nodes: list[Node]
    no_fly: list[Zone]
    risk_zones: list[Zone]
    capacity: float
    consumption_rate: float = 1.12
    consumption_fixed: float = 0.30
    base_risk_rate: float = 0.012
    path: Path | None = None

    distance: list[list[float]] = field(init=False, repr=False)
    risk: list[list[float]] = field(init=False, repr=False)
    consumption: list[list[float]] = field(init=False, repr=False)
    feasible_edge: list[list[bool]] = field(init=False, repr=False)
    direct: list[list[bool]] = field(init=False, repr=False)
    _graph: VisibilityGraph = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._graph = VisibilityGraph([z.vertices for z in self.no_fly])
        n = len(self.nodes)
        self.distance = [[math.inf] * n for _ in range(n)]
        self.risk = [[math.inf] * n for _ in range(n)]
        self.consumption = [[math.inf] * n for _ in range(n)]
        self.feasible_edge = [[False] * n for _ in range(n)]
        self.direct = [[False] * n for _ in range(n)]
        obstacles = [z.vertices for z in self.no_fly]
        for i, a in enumerate(self.nodes):
            for j, b in enumerate(self.nodes):
                if i == j:
                    continue
                straight = not any(segment_polygon_intersects(a.point, b.point, z) for z in obstacles)
                path = [a.point, b.point] if straight else self._graph.shortest_path(a.point, b.point)
                if path is None:
                    continue
                self.direct[i][j] = straight
                self.distance[i][j] = sum(dist(p, q) for p, q in zip(path, path[1:]))
                risk = 0.0
                for p, q in zip(path, path[1:]):
                    risk += self.base_risk_rate * dist(p, q)
                    for z in self.risk_zones:
                        inside = segment_inside_length(p, q, z.vertices)
                        if inside > 0.0:
                            risk += z.weight * inside
                self.risk[i][j] = risk
                self.consumption[i][j] = (
                    self.consumption_rate * self.distance[i][j] + self.consumption_fixed
                )
                self.feasible_edge[i][j] = True

    def leg_path(self, i: int, j: int) -> list[Point]:
        """Puntos del tramo i→j, rodeando las zonas no-fly cuando hace falta."""
        if self.direct[i][j]:
            return [self.nodes[i].point, self.nodes[j].point]
        path = self._graph.shortest_path(self.nodes[i].point, self.nodes[j].point)
        return path if path is not None else []

    @property
    def n(self) -> int:
        return len(self.nodes) - 1

    @property
    def destinations(self) -> list[int]:
        return list(range(1, len(self.nodes)))

    @property
    def charging_nodes(self) -> set[int]:
        return {node.id for node in self.nodes if node.charge}

    def route_nodes(self, order: Sequence[int]) -> list[int]:
        return [0, *order, 0]

    def evaluate(self, order: Sequence[int]) -> dict | None:
        """Evalúa un ciclo completo. Devuelve None si es inviable."""
        if len(order) != self.n or len(set(order)) != self.n:
            return None
        if any(v < 1 or v >= len(self.nodes) for v in order):
            return None
        route = self.route_nodes(order)
        total_d = total_r = total_c = 0.0
        for a, b in zip(route, route[1:]):
            if not self.feasible_edge[a][b]:
                return None
            total_d += self.distance[a][b]
            total_r += self.risk[a][b]
            total_c += self.consumption[a][b]

        # Política voraz de recarga: se carga en una estación solo cuando la
        # energía restante no alcanza para el siguiente tramo hasta otra
        # estación o hasta el hub.
        stops = [i for i, v in enumerate(route) if self.nodes[v].charge]
        if stops[-1] != len(route) - 1:
            stops.append(len(route) - 1)
        recharges = 0
        remaining = self.capacity
        for p, q in zip(stops, stops[1:]):
            leg_energy = 0.0
            for a, b in zip(route[p:q], route[p + 1 : q + 1]):
                leg_energy += self.consumption[a][b]
            if leg_energy > self.capacity + 1e-9:
                return None
            if p != 0 and remaining + 1e-9 < leg_energy:
                recharges += 1
                remaining = self.capacity
            remaining -= leg_energy
        if remaining < -1e-9:
            return None
        return {
            "distance": total_d,
            "risk": total_r,
            "recharges": recharges,
            "consumption": total_c,
            "order": tuple(order),
        }

    def route_energy(self, order: Sequence[int]) -> float:
        route = self.route_nodes(order)
        return sum(self.consumption[a][b] for a, b in zip(route, route[1:]))

    def lower_bounds(self, weights: tuple[float, float, float]) -> tuple[list[float], list[float], list[float]]:
        """Cotas de insumo/salida por nodo para ramificación y poda."""
        n = len(self.nodes)
        min_in = [math.inf] * n
        min_out = [math.inf] * n
        min_hub_in = [math.inf] * n
        for i in range(n):
            for j in range(n):
                if i == j or not self.feasible_edge[i][j]:
                    continue
                c = self.scalar_edge(i, j, weights)
                min_out[i] = min(min_out[i], c)
                min_in[j] = min(min_in[j], c)
                if j == 0:
                    min_hub_in[i] = min(min_hub_in[i], c)
        return min_in, min_out, min_hub_in

    def scalar_edge(self, i: int, j: int, weights: tuple[float, float, float]) -> float:
        if not self.feasible_edge[i][j]:
            return math.inf
        return (
            weights[0] * self.distance[i][j]
            + weights[1] * self.risk[i][j]
            + weights[2] * self.consumption[i][j]
        )

    def scalar_objective(self, sol: dict, weights: tuple[float, float, float]) -> float:
        return (
            weights[0] * sol["distance"]
            + weights[1] * sol["risk"]
            + weights[2] * sol["recharges"]
        )

    def feasible_tour(self, order: Sequence[int]) -> bool:
        return self.evaluate(order) is not None


def _poly(points: Iterable[Sequence[float]]) -> tuple[Point, ...]:
    return tuple((float(p[0]), float(p[1])) for p in points)


def load_instance(path: str | Path) -> Instance:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    nodes = [
        Node(
            id=int(node["id"]),
            x=float(node["x"]),
            y=float(node["y"]),
            charge=bool(node.get("charge", False)),
        )
        for node in data["nodes"]
    ]
    no_fly = [Zone(str(z["id"]), _poly(z["vertices"]), float(z.get("weight", 1.0))) for z in data["no_fly"]]
    risk = [Zone(str(z["id"]), _poly(z["vertices"]), float(z.get("weight", 1.0))) for z in data["risk_zones"]]
    return Instance(
        name=str(data.get("name", path.stem)),
        nodes=nodes,
        no_fly=no_fly,
        risk_zones=risk,
        capacity=float(data["capacity"]),
        consumption_rate=float(data.get("consumption_rate", 1.12)),
        consumption_fixed=float(data.get("consumption_fixed", 0.30)),
        base_risk_rate=float(data.get("base_risk_rate", 0.012)),
        path=path,
    )


def order_key(order: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in order)
