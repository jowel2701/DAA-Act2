"""Grafo de visibilidad para rodear las zonas no-fly.

Cuando el segmento entre dos puntos de la ruta cruza un polígono no-fly, el
dron no puede volar en línea recta: debe rodear la zona. El camino más corto
que evita obstáculos poligonales pasa por sus vértices (propiedad clásica del
grafo de visibilidad), así que:

1. Se toman como puntos de paso los vértices de cada polígono, desplazados un
   margen hacia fuera para que el camino no roce el borde.
2. Dos puntos son visibles si el segmento que los une no corta ningún polígono
   (test de intersección de segmentos más punto en polígono).
3. El desvío entre dos nodos es el camino mínimo (Dijkstra) en ese grafo.
"""

from __future__ import annotations

import heapq
import math
from typing import Sequence

from common.geometry import Point, Polygon, dist, polygon_centroid, segment_polygon_intersects

MARGIN = 0.6  # km de separación respecto al borde de la zona no-fly


def inflate(poly: Polygon, margin: float = MARGIN) -> list[Point]:
    """Desplaza cada vértice hacia fuera del centroide una distancia ``margin``."""
    cx, cy = polygon_centroid(poly)
    out = []
    for x, y in poly:
        dx, dy = x - cx, y - cy
        norm = math.hypot(dx, dy) or 1.0
        out.append((x + margin * dx / norm, y + margin * dy / norm))
    return out


def visible(a: Point, b: Point, obstacles: Sequence[Polygon]) -> bool:
    """True si el segmento a-b no toca ni atraviesa ningún obstáculo."""
    return not any(segment_polygon_intersects(a, b, poly) for poly in obstacles)


class VisibilityGraph:
    """Puntos de paso alrededor de los obstáculos y aristas visibles entre ellos."""

    def __init__(self, obstacles: Sequence[Polygon], margin: float = MARGIN):
        self.obstacles = [tuple(p) for p in obstacles]
        cand = [w for poly in self.obstacles for w in inflate(poly, margin)]
        # Un punto de paso que cae dentro de otra zona no sirve.
        self.waypoints = [w for w in cand if visible(w, w, self.obstacles)]
        k = len(self.waypoints)
        self.adj: list[list[tuple[int, float]]] = [[] for _ in range(k)]
        for i in range(k):
            for j in range(i + 1, k):
                if visible(self.waypoints[i], self.waypoints[j], self.obstacles):
                    w = dist(self.waypoints[i], self.waypoints[j])
                    self.adj[i].append((j, w))
                    self.adj[j].append((i, w))

    def shortest_path(self, a: Point, b: Point) -> list[Point] | None:
        """Camino mínimo de a a b que evita los obstáculos (lista de puntos)."""
        if visible(a, b, self.obstacles):
            return [a, b]
        k = len(self.waypoints)
        source, target = k, k + 1  # nodos virtuales de a y b
        pts = [*self.waypoints, a, b]
        extra: dict[int, list[tuple[int, float]]] = {source: [], target: []}
        for i, w in enumerate(self.waypoints):
            if visible(a, w, self.obstacles):
                extra[source].append((i, dist(a, w)))
            if visible(w, b, self.obstacles):
                extra.setdefault(i, []).append((target, dist(w, b)))

        best = {source: 0.0}
        prev: dict[int, int] = {}
        heap = [(0.0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if u == target:
                break
            if d > best.get(u, math.inf):
                continue
            for v, w in extra.get(u, []) + (self.adj[u] if u < k else []):
                nd = d + w
                if nd < best.get(v, math.inf) - 1e-12:
                    best[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        if target not in best:
            return None
        path = [target]
        while path[-1] != source:
            path.append(prev[path[-1]])
        return [pts[i] for i in reversed(path)]


def path_length(path: Sequence[Point]) -> float:
    return sum(dist(p, q) for p, q in zip(path, path[1:]))
