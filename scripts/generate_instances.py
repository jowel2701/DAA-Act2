"""Genera las cuatro instancias urbanas sintéticas de la actividad.

Diseño:
- Mapa de 100×100 km con el hub en el centro y 3 polígonos no-fly convexos.
- 3 zonas de riesgo con pesos distintos, colocadas sobre los corredores entre
  el hub y los destinos, para que evitar el riesgo cueste distancia.
- La capacidad de la batería se fija a partir de la energía de una ruta de
  referencia, de modo que una buena solución necesite varias recargas y el
  tercer objetivo discrimine. El valor se escribe en el JSON y es reproducible.

Las instancias son deterministas: misma semilla, mismos nodos y polígonos.
"""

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
CONSUMPTION_RATE = 1.12
CONSUMPTION_FIXED = 0.30
BASE_RISK_RATE = 0.012

NO_FLY_CENTERS = [
    (18.0, 78.0, 6.0, 5.0),
    (82.0, 74.0, 7.0, 6.0),
    (35.0, 16.0, 5.0, 6.0),
]
# (cx, cy, ancho, alto, peso): pesos altos donde el desvío es caro.
RISK_CENTERS = [
    (50.0, 50.0, 96.0, 9.0, 5.0),
    (30.0, 26.0, 26.0, 22.0, 1.5),
    (76.0, 70.0, 20.0, 14.0, 2.5),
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
    return [
        [round(cx + ca * x - sa * y, 3), round(cy + sa * x + ca * y, 3)]
        for x, y in base
    ]


def triangle(cx: float, cy: float, w: float, h: float, angle: float = 0.0) -> list[list[float]]:
    ca, sa = math.cos(angle), math.sin(angle)
    base = [(0.0, -h * 0.62), (-w * 0.5, h * 0.38), (w * 0.5, h * 0.38)]
    return [
        [round(cx + ca * x - sa * y, 3), round(cy + sa * x + ca * y, 3)]
        for x, y in base
    ]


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


def _energy(dist: float) -> float:
    return CONSUMPTION_RATE * dist + CONSUMPTION_FIXED


def capacity_for(points: list[tuple[float, float]]) -> float:
    """Capacidad a partir de una ruta de referencia: unas tres recargas."""
    pendientes = list(range(len(points)))
    actual = HUB
    ruta = [HUB]
    while pendientes:
        i = min(pendientes, key=lambda k: math.dist(actual, points[k]))
        pendientes.remove(i)
        ruta.append(points[i])
        actual = points[i]
    ruta.append(HUB)
    total = sum(_energy(math.dist(a, b)) for a, b in zip(ruta, ruta[1:]))
    mayor = max(_energy(math.dist(a, b)) for a, b in zip(ruta, ruta[1:]))
    # ~2,5 recargas de media, con margen para que todo tramo quepa.
    return round(max(1.25 * mayor, total / 3.4), 1)


def _feasible_rate(inst, rng, intentos: int = 250) -> float:
    """Proporción de rutas aleatorias factibles (para calibrar la capacidad)."""
    ok = 0
    orden = list(inst.destinations)
    for _ in range(intentos):
        rng.shuffle(orden)
        if inst.evaluate(orden) is not None:
            ok += 1
    return ok / intentos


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
        nodes.append({"id": i, "x": round(x, 3), "y": round(y, 3), "charge": i % 2 == 0})
    return {
        "name": f"urban_n{n}",
        "n": n,
        "hub": [HUB[0], HUB[1]],
        "capacity": capacity_for(points),
        "consumption_rate": CONSUMPTION_RATE,
        "consumption_fixed": CONSUMPTION_FIXED,
        "base_risk_rate": BASE_RISK_RATE,
        "nodes": nodes,
        "no_fly": no_fly,
        "risk_zones": risk,
    }


def main() -> None:
    """Genera las instancias y ajusta la capacidad hasta que sean resolubles."""
    from common.model import load_instance

    OUT.mkdir(parents=True, exist_ok=True)
    for n in (10, 15, 20, 25):
        data = generate(n)
        path = OUT / f"urban_n{n}.json"
        rng = random.Random(7)
        capacidad = data["capacity"]
        for intento in range(15):
            data["capacity"] = round(capacidad, 1)
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            inst = load_instance(path)
            tasa = _feasible_rate(inst, rng)
            if tasa >= 0.25:
                break
            capacidad *= 1.08
        print(f"escrito {path} (capacidad {data['capacity']}, factibles {tasa:.2f})")


if __name__ == "__main__":
    main()
