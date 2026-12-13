"""Operaciones geométricas 2D usadas por los tres enfoques."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Point = tuple[float, float]
Polygon = Sequence[Point]


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def orient(a: Point, b: Point, c: Point) -> int:
    value = cross(a, b, c)
    if abs(value) <= 1e-12:
        return 0
    return 1 if value > 0 else -1


def on_segment(a: Point, b: Point, p: Point) -> bool:
    return (
        orient(a, b, p) == 0
        and min(a[0], b[0]) - 1e-12 <= p[0] <= max(a[0], b[0]) + 1e-12
        and min(a[1], b[1]) - 1e-12 <= p[1] <= max(a[1], b[1]) + 1e-12
    )


def segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Intersección cerrada, incluyendo solapamientos colineales."""
    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return (
        (o1 == 0 and on_segment(a, b, c))
        or (o2 == 0 and on_segment(a, b, d))
        or (o3 == 0 and on_segment(c, d, a))
        or (o4 == 0 and on_segment(c, d, b))
    )


def signed_area(poly: Polygon) -> float:
    area = 0.0
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        area += p[0] * q[1] - q[0] * p[1]
    return 0.5 * area


def point_in_polygon(p: Point, poly: Polygon) -> bool:
    """Ray casting; devuelve True en el borde."""
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if on_segment(a, b, p):
            return True
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
            if x > p[0]:
                inside = not inside
    return inside


def segment_polygon_intersects(a: Point, b: Point, poly: Polygon) -> bool:
    """True si el segmento toca o atraviesa el polígono."""
    if point_in_polygon(a, poly) or point_in_polygon(b, poly):
        return True
    n = len(poly)
    for i in range(n):
        c, d = poly[i], poly[(i + 1) % n]
        if segments_intersect(a, b, c, d):
            return True
    return False


def _segment_polygon_params(a: Point, b: Point, poly: Polygon) -> list[float]:
    params = {0.0, 1.0}
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = len(poly)
    for i in range(n):
        c, d = poly[i], poly[(i + 1) % n]
        ex, ey = d[0] - c[0], d[1] - c[1]
        den = dx * ey - dy * ex
        if abs(den) <= 1e-12:
            continue
        t = ((c[0] - a[0]) * ey - (c[1] - a[1]) * ex) / den
        u = ((c[0] - a[0]) * dy - (c[1] - a[1]) * dx) / den
        if -1e-12 <= t <= 1 + 1e-12 and -1e-12 <= u <= 1 + 1e-12:
            params.add(min(1.0, max(0.0, t)))
    return sorted(params)


def segment_inside_length(a: Point, b: Point, poly: Polygon) -> float:
    """Longitud del segmento contenida en un polígono (admite no convexos)."""
    length = dist(a, b)
    if length <= 1e-12:
        return 0.0
    params = _segment_polygon_params(a, b, poly)
    inside = 0.0
    for t0, t1 in zip(params, params[1:]):
        if t1 - t0 <= 1e-12:
            continue
        tm = 0.5 * (t0 + t1)
        p = (a[0] + tm * (b[0] - a[0]), a[1] + tm * (b[1] - a[1]))
        if point_in_polygon(p, poly):
            inside += (t1 - t0) * length
    return inside


def polygon_centroid(poly: Polygon) -> Point:
    area = signed_area(poly)
    if abs(area) <= 1e-12:
        return poly[0]
    cx = cy = 0.0
    n = len(poly)
    for i, p in enumerate(poly):
        q = poly[(i + 1) % n]
        factor = p[0] * q[1] - q[0] * p[1]
        cx += (p[0] + q[0]) * factor
        cy += (p[1] + q[1]) * factor
    return (cx / (6 * area), cy / (6 * area))


def iter_edges(poly: Polygon) -> Iterable[tuple[Point, Point]]:
    for i, p in enumerate(poly):
        yield p, poly[(i + 1) % len(poly)]
