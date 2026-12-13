"""Genera las cuatro instancias urbanas sintéticas de la actividad."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.geometry import point_in_polygon
OUT = ROOT / "instances"
HUB = (50.0, 50.0)

NO_FLY_CENTERS = [
    (18.0, 78.0, 6.0, 5.0),
    (82.0, 74.0, 7.0, 6.0),
    (35.0, 16.0, 5.0, 6.0),
]
RISK_CENTERS = [
    (52.0, 63.0, 28.0, 12.0, 0.8),
    (25.0, 40.0, 15.0, 16.0, 1.0),
    (74.0, 45.0, 13.0, 16.0, 1.3),
]
COUNTS = {
    10: (3, 3, 11),
    15: (3, 3, 23),
    20: (3, 3, 37),
    25: (3, 3, 53),
}


def rect(cx: float, cy: float, w: float, h: float, angle: float = 0.0) -> list[list[float]]:
    ca, sa = math.cos(angle), math.sin(angle)
    base = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    pts = []
    for x, y in base:
        pts.append([round(cx + ca * x - sa * y, 3), round(cy + sa * x + ca * y, 3)])
    return pts


def triangle(cx: float, cy: float, w: float, h: float, angle: float = 0.0) -> list[list[float]]:
    ca, sa = math.cos(angle), math.sin(angle)
    base = [(0.0, -h * 0.62), (-w * 0.5, h * 0.38), (w * 0.5, h * 0.38)]
    return [[round(cx + ca * x - sa * y, 3), round(cy + sa * x + ca * y, 3)] for x, y in base]


def make_polygons(n: int):
    nf_count, rz_count, seed = COUNTS[n]
    no_fly = []
    risk = []
    for idx in range(nf_count):
        cx, cy, w, h = NO_FLY_CENTERS[idx]
        angle = ((n * 7 + idx * 13) % 50 - 25) * math.pi / 180
        verts = rect(cx, cy, w, h, angle) if idx % 2 == 0 else triangle(cx, cy, w, h, angle)
        no_fly.append({"id": f"NF{idx + 1}", "vertices": verts})
    for idx in range(rz_count):
        cx, cy, w, h, weight = RISK_CENTERS[idx]
        angle = ((n * 5 + idx * 17) % 40 - 20) * math.pi / 180
        verts = rect(cx, cy, w, h, angle) if idx % 2 == 0 else triangle(cx, cy, w, h, angle)
        risk.append({"id": f"RZ{idx + 1}", "vertices": verts, "weight": weight})
    return no_fly, risk, seed


def generate(n: int) -> dict:
    no_fly, risk, seed = make_polygons(n)
    rng = random.Random(1000 + seed)
    nodes = [{"id": 0, "x": HUB[0], "y": HUB[1], "charge": True}]
    points: list[tuple[float, float]] = []
    tries = 0
    while len(points) < n:
        tries += 1
        if tries > 20000:
            raise RuntimeError(f"No se pudieron generar {n} puntos libres")
        x = rng.uniform(7.0, 93.0)
        y = rng.uniform(7.0, 93.0)
        p = (x, y)
        if math.dist(p, HUB) < 7.0:
            continue
        if any(point_in_polygon(p, z["vertices"]) for z in no_fly):
            continue
        if any(math.dist(p, q) < 4.0 for q in points):
            continue
        points.append(p)
    for i, (x, y) in enumerate(points, 1):
        nodes.append(
            {
                "id": i,
                "x": round(x, 3),
                "y": round(y, 3),
                "charge": i % 3 == 0,
            }
        )
    return {
        "name": f"urban_n{n}",
        "n": n,
        "hub": [HUB[0], HUB[1]],
        "capacity": 260.0,
        "consumption_rate": 1.12,
        "consumption_fixed": 0.30,
        "base_risk_rate": 0.012,
        "nodes": nodes,
        "no_fly": no_fly,
        "risk_zones": risk,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for n in (10, 15, 20, 25):
        data = generate(n)
        path = OUT / f"urban_n{n}.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"written {path}")


if __name__ == "__main__":
    main()
