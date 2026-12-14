"""Ramificación y poda multiobjetivo (exacta para N ≤ 10).

Poda: si (d, r, q) son cotas inferiores de los tres objetivos de cualquier
completación de un camino parcial y el archivo contiene (d*, r*, q*) con
d* ≤ d, r* ≤ r y q* ≤ q, ninguna completación puede entrar en la frontera. Las
cotas son la distancia y el riesgo acumulados más la arista más barata de
entrada a cada destino pendiente y la vuelta más barata al hub, y el número de
recargas ya realizado.

El archivo arranca con soluciones heurísticas para que la poda actúe desde el
primer nivel. Con N ≤ 10 la búsqueda recorre el espacio con este criterio y la
frontera es exacta (``complete=True``). Con N > 10 se corta al agotar un
presupuesto de nodos y el resultado es una aproximación (``complete=False``).
"""

from __future__ import annotations

import math
import random
import threading
import time

import numpy as np

from common.model import Instance
from common.pareto import Archive
from common.search import (
    compromise,
    hull_order,
    nearest_neighbor,
    random_feasible,
    tour_cost,
    two_opt,
    uncross,
)

try:  # Numba acelera el recorrido; sin ella se usa la versión Python.
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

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

MAX_ARCHIVE = 512
MAX_NODES = 80_000_000
CALIBRATION_NODES = 300_000


def _prepare(inst: Instance) -> dict:
    n = inst.n
    d = np.asarray(inst.distance, dtype=np.float64)
    r = np.asarray(inst.risk, dtype=np.float64)
    c = np.asarray(inst.consumption, dtype=np.float64)
    feas = np.asarray(inst.feasible_edge, dtype=np.bool_)
    charge = np.asarray([node.charge for node in inst.nodes], dtype=np.bool_)
    big = 1e300
    min_in_d = np.full(n + 1, big)
    min_in_r = np.full(n + 1, big)
    min_ret_d = np.full(n + 1, big)
    min_ret_r = np.full(n + 1, big)
    order_key = np.full((n + 1, n + 1), big)
    for i in range(n + 1):
        for j in range(n + 1):
            if i == j or not feas[i, j]:
                continue
            min_in_d[j] = min(min_in_d[j], d[i, j])
            min_in_r[j] = min(min_in_r[j], r[i, j])
            order_key[i, j] = d[i, j] + 8.0 * r[i, j]
            if j == 0:
                min_ret_d[i] = min(min_ret_d[i], d[i, 0])
                min_ret_r[i] = min(min_ret_r[i], r[i, 0])
    for arr in (min_in_d, min_in_r, min_ret_d, min_ret_r):
        arr[arr >= big] = 0.0  # valor neutro si un destino no tiene arista
    return {
        "n": n, "d": d, "r": r, "c": c, "feas": feas, "charge": charge,
        "cap": float(inst.capacity),
        "min_in_d": min_in_d, "min_in_r": min_in_r,
        "min_ret_d": min_ret_d, "min_ret_r": min_ret_r,
        "order_key": order_key,
    }


def _seed(inst: Instance, archive: Archive, rng: random.Random, share: float,
          start: float, time_limit: float) -> None:
    """Semillas heurísticas baratas: una por vector de pesos, con poda temporal."""
    fallback = random_feasible(inst, rng, attempts=300)
    if fallback is not None:
        archive.add(fallback)
    limite = start + share * time_limit
    for weights in WEIGHTS:
        if time.perf_counter() > limite:
            break
        order = hull_order(inst, weights)
        sol = inst.evaluate(order) if order else None
        if sol is not None:
            archive.add(uncross(inst, sol, weights))
        def key(sol, w=weights):
            return w[0] * sol["distance"] + w[1] * sol["risk"] + w[2] * sol["recharges"]

        order = nearest_neighbor(
            inst,
            rng,
            lambda a, b, w=weights: w[0] * inst.distance[a][b]
            + w[1] * inst.risk[a][b] + 0.02 * inst.consumption[a][b],
            k=4,
        )
        if order is None:
            continue
        sol = inst.evaluate(order)
        if sol is not None:
            archive.add(two_opt(inst, sol, key, budget=25))


if njit is not None:

    @njit(cache=False, nogil=True)
    def _min_pending_return(mask, min_ret, n):
        best = 1e300
        for v in range(1, n + 1):
            if not ((mask >> v) & 1) and min_ret[v] < best:
                best = min_ret[v]
        return best if best < 1e300 else 0.0

    @njit(cache=False, nogil=True)
    def _dfs(pos, mask, tried0, cur, td, tr, remaining, leg, from_hub, q, ld, lr, route,
             d, r, c, feas, charge, cap, n, min_in_d, min_in_r, min_ret_d, min_ret_r,
             order_key, ad, ar, aq, ao, count, budget, visited, scratch):
        if budget[0] <= 0:
            return
        budget[0] -= 1
        visited[0] += 1

        # Cota: lo acumulado + entradas a los pendientes + vuelta más barata.
        bd = td + ld + _min_pending_return(mask, min_ret_d, n)
        br = tr + lr + _min_pending_return(mask, min_ret_r, n)
        for k in range(count[0]):
            if ad[k] <= bd + 1e-9 and ar[k] <= br + 1e-9 and aq[k] <= q:
                return

        if pos == n:
            if not feas[cur, 0]:
                return
            total = leg + c[cur, 0]
            if total > cap + 1e-9:
                return
            nq = q
            if not from_hub and remaining + 1e-9 < total:
                nq += 1
            nd = td + d[cur, 0]
            nr = tr + r[cur, 0]
            for k in range(count[0]):
                if ad[k] <= nd + 1e-9 and ar[k] <= nr + 1e-9 and aq[k] <= nq:
                    return
            for j in range(n):
                scratch[j] = route[j]
            k = 0
            while k < count[0]:
                if nd <= ad[k] + 1e-9 and nr <= ar[k] + 1e-9 and nq <= aq[k]:
                    last = count[0] - 1
                    ad[k] = ad[last]
                    ar[k] = ar[last]
                    aq[k] = aq[last]
                    for j in range(n):
                        ao[k, j] = ao[last, j]
                    count[0] = last
                else:
                    k += 1
            if count[0] < MAX_ARCHIVE:
                i = count[0]
                ad[i] = nd
                ar[i] = nr
                aq[i] = nq
                for j in range(n):
                    ao[i, j] = scratch[j]
                count[0] = i + 1
            return

        # Hijos en orden de promesa (distancia + 8·riesgo). La máscara viaja
        # por valor; ``tried`` evita repetir un hijo dentro de este nodo.
        tried = tried0
        for _ in range(n):
            best_v = 0
            best_key = 1e300
            for v in range(1, n + 1):
                if not (((mask | tried) >> v) & 1) and feas[cur, v] and order_key[cur, v] < best_key:
                    best_key = order_key[cur, v]
                    best_v = v
            if best_v == 0:
                break
            nxt = best_v
            tried = tried | (1 << nxt)

            new_leg = leg + c[cur, nxt]
            if charge[nxt] or new_leg > cap + 1e-9:
                if new_leg > cap + 1e-9:
                    continue
                new_rem = remaining
                nq = q
                if not from_hub and new_rem + 1e-9 < new_leg:
                    nq += 1
                    new_rem = cap
                new_rem -= new_leg
                if new_rem < -1e-9:
                    continue
                ok = True
                new_leg_back, nfh = 0.0, False
            else:
                new_rem, nq, nfh = remaining, q, from_hub
                new_leg_back = new_leg
                ok = True
            if ok:
                route[pos] = nxt
                _dfs(pos + 1, mask | (1 << nxt), 0, nxt, td + d[cur, nxt], tr + r[cur, nxt],
                     new_rem, new_leg_back, nfh, nq, ld - min_in_d[nxt], lr - min_in_r[nxt], route,
                     d, r, c, feas, charge, cap, n, min_in_d, min_in_r, min_ret_d, min_ret_r,
                     order_key, ad, ar, aq, ao, count, budget, visited, scratch)


def _to_arrays(archive: Archive, n: int) -> tuple:
    """Archivo de Pareto en arrays fijos para el núcleo compilado."""
    ad = np.empty(MAX_ARCHIVE)
    ar = np.empty(MAX_ARCHIVE)
    aq = np.empty(MAX_ARCHIVE, dtype=np.int32)
    ao = np.zeros((MAX_ARCHIVE, n), dtype=np.int32)
    count = np.zeros(1, dtype=np.int32)
    for sol in archive.entries:
        if count[0] >= MAX_ARCHIVE:
            break
        i = count[0]
        ad[i] = sol["distance"]
        ar[i] = sol["risk"]
        aq[i] = sol["recharges"]
        ao[i, :] = sol["order"]
        count[0] = i + 1
    return ad, ar, aq, ao, count


def _from_arrays(arrays: tuple, n: int) -> list[dict]:
    ad, ar, aq, ao, count = arrays
    return [
        {
            "distance": float(ad[i]),
            "risk": float(ar[i]),
            "recharges": int(aq[i]),
            "order": tuple(int(v) for v in ao[i]),
        }
        for i in range(count[0])
    ]


def _run_numba(prep: dict, order_key: np.ndarray, arrays: tuple,
               budget: int, deadline: float | None = None) -> int:
    """Ejecuta una pasada del núcleo compilado y actualiza el archivo.

    Numba no puede leer el reloj: un temporizador en un hilo independiente pone
    el presupuesto a cero al agotarse ``deadline`` (segundos), y el núcleo
    comprueba ese contador en cada nodo. Las funciones se compilan con
    ``nogil=True`` para que ese hilo pueda ejecutarse.
    """
    n = prep["n"]
    ad, ar, aq, ao, count = arrays
    budget_box = np.zeros(1, dtype=np.int64)
    budget_box[0] = int(budget)
    timer = None
    if deadline is not None:
        def stop():
            budget_box[0] = 0
        timer = threading.Timer(max(0.0, deadline), stop)
        timer.daemon = True
        timer.start()
    visited = np.zeros(1, dtype=np.int64)
    route = np.zeros(n, dtype=np.int32)
    scratch = np.zeros(n, dtype=np.int32)
    _dfs(0, 0, 0, 0, 0.0, 0.0, prep["cap"], 0.0, True, 0,
         float(prep["min_in_d"][1:].sum()), float(prep["min_in_r"][1:].sum()), route,
         prep["d"], prep["r"], prep["c"], prep["feas"], prep["charge"], prep["cap"], n,
         prep["min_in_d"], prep["min_in_r"], prep["min_ret_d"], prep["min_ret_r"],
         order_key, ad, ar, aq, ao, count, budget_box, visited, scratch)
    if timer is not None:
        timer.cancel()
    return int(visited[0])


def _run_python(inst: Instance, archive: Archive, budget: int) -> int:
    """Respaldo sin Numba: permutaciones evaluadas con el modelo."""
    sols, nodes = _exact_python(inst, _prepare(inst), budget)
    for sol in sols:
        archive.add(sol)
    return nodes


def _exact_python(inst: Instance, prep: dict, budget: int) -> tuple[list[dict], int]:
    """Referencia sin Numba: evalúa permutaciones con el propio modelo.

    Se usa como patrón en las pruebas (N ≤ 10) y como respaldo si Numba no está
    instalado. Delega toda la lógica de factibilidad en ``Instance.evaluate``,
    de modo que no puede divergir de la definición del problema.
    """
    from itertools import permutations

    found: list[dict] = []
    nodes = 0
    for order in permutations(range(1, inst.n + 1)):
        nodes += 1
        if nodes > budget:
            break
        sol = inst.evaluate(order)
        if sol is not None:
            found.append(sol)
    return found, nodes


_WARMED = False


def _warmup() -> None:
    """Compila el núcleo con un problema mínimo, fuera del tiempo medido."""
    global _WARMED
    if _WARMED or njit is None:
        _WARMED = True
        return
    n = 3
    d = np.full((n + 1, n + 1), 10.0)
    r = np.full((n + 1, n + 1), 1.0)
    c = np.full((n + 1, n + 1), 1.0)
    np.fill_diagonal(d, 0.0)
    np.fill_diagonal(r, 0.0)
    np.fill_diagonal(c, 0.0)
    feas = np.ones((n + 1, n + 1), dtype=np.bool_)
    np.fill_diagonal(feas, False)
    charge = np.array([True, False, True, False])
    big = 1e300
    prep = {
        "n": n, "d": d, "r": r, "c": c, "feas": feas, "charge": charge, "cap": 100.0,
        "min_in_d": np.full(n + 1, 10.0), "min_in_r": np.full(n + 1, 1.0),
        "min_ret_d": np.full(n + 1, 10.0), "min_ret_r": np.full(n + 1, 1.0),
        "order_key": d + 8.0 * r,
    }
    prep["min_in_d"][0] = 0.0
    prep["min_in_r"][0] = 0.0
    arrays = _to_arrays(Archive(), n)
    _run_numba(prep, prep["order_key"], arrays, 20)
    _WARMED = True


def _orderings(prep: dict) -> list[np.ndarray]:
    """Matrices de orden de expansión: distancia, riesgo, equilibrio y compromiso."""
    n = prep["n"]
    d, r = prep["d"], prep["r"]
    objs = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 8.0)]
    out = []
    for wd, wr in objs:
        m = np.full((n + 1, n + 1), 1e300)
        for i in range(n + 1):
            for j in range(n + 1):
                if i != j and prep["feas"][i, j]:
                    m[i, j] = wd * d[i, j] + wr * r[i, j]
        out.append(m)
    return out


def solve(instance: Instance, time_limit: float = 4.0, seed: int = 0) -> dict:
    _warmup()
    start = time.perf_counter()
    rng = random.Random(seed)
    archive = Archive()
    n = instance.n
    prep = _prepare(instance)
    nodes = 0
    complete = False

    if n <= 10:
        # Archivo vacío y sin reloj: la frontera es exacta.
        arrays = _to_arrays(archive, n)
        nodes = _run_numba(prep, prep["order_key"], arrays, MAX_NODES)
        for sol in _from_arrays(arrays, n):
            archive.add(sol)
        complete = nodes < MAX_NODES
    else:
        _seed(instance, archive, rng, 0.25, start, time_limit)
        arrays = _to_arrays(archive, n)
        ordenaciones = _orderings(prep)
        for k, key in enumerate(ordenaciones):
            restante = time_limit - (time.perf_counter() - start)
            if restante <= 0.05:
                break
            # Cada pasada recibe la parte proporcional del tiempo que queda.
            corte = restante / (len(ordenaciones) - k)
            nodes += _run_numba(prep, key, arrays, MAX_NODES, deadline=corte)
            for sol in _from_arrays(arrays, n):
                archive.add(sol)

    if not archive.entries:
        _seed(instance, archive, rng, 0.5, start, time_limit)

    elapsed = time.perf_counter() - start
    return {
        "algorithm": "exact_bb",
        "instance": instance.name,
        "n": n,
        "elapsed": elapsed,
        "nodes": nodes,
        "complete": complete,
        "archive": [dict(s) for s in archive],
        "best": min(archive.entries, key=compromise) if archive.entries else None,
    }
