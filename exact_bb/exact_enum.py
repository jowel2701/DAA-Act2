"""Enumeración exacta de permutaciones acelerada con Numba (opcional)."""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

MAX_FRONT = 20000


if njit is not None:

    @njit
    def _dfs(
        pos,
        mask,
        cur,
        total_d,
        total_r,
        remaining,
        leg,
        leg_from_hub,
        recharges,
        order,
        d,
        r,
        c,
        feas,
        charge,
        capacity,
        n,
        front_d,
        front_r,
        front_q,
        front_order,
        count,
    ):
        if pos == n:
            if not feas[cur, 0]:
                return
            new_leg = leg + c[cur, 0]
            if new_leg > capacity + 1e-9:
                return
            new_recharges = recharges
            if not leg_from_hub and remaining + 1e-9 < new_leg:
                new_recharges += 1
            nd = total_d + d[cur, 0]
            nr = total_r + r[cur, 0]

            for k in range(count[0]):
                if (
                    front_d[k] <= nd + 1e-9
                    and front_r[k] <= nr + 1e-9
                    and front_q[k] <= new_recharges
                    and (front_d[k] < nd - 1e-9 or front_r[k] < nr - 1e-9 or front_q[k] < new_recharges)
                ):
                    return
            k = 0
            while k < count[0]:
                if (
                    nd <= front_d[k] + 1e-9
                    and nr <= front_r[k] + 1e-9
                    and new_recharges <= front_q[k]
                    and (nd < front_d[k] - 1e-9 or nr < front_r[k] - 1e-9 or new_recharges < front_q[k])
                ):
                    count[0] -= 1
                    front_d[k] = front_d[count[0]]
                    front_r[k] = front_r[count[0]]
                    front_q[k] = front_q[count[0]]
                    for j in range(n):
                        front_order[k, j] = front_order[count[0], j]
                else:
                    k += 1
            idx = count[0]
            front_d[idx] = nd
            front_r[idx] = nr
            front_q[idx] = new_recharges
            for j in range(n):
                front_order[idx, j] = order[j]
            count[0] = idx + 1
            return

        for nxt in range(1, n + 1):
            if (mask >> nxt) & 1:
                continue
            if not feas[cur, nxt]:
                continue
            new_leg = leg + c[cur, nxt]
            new_remaining = remaining
            new_recharges = recharges
            new_leg_from_hub = leg_from_hub
            if charge[nxt]:
                if new_leg > capacity + 1e-9:
                    continue
                if not leg_from_hub and new_remaining + 1e-9 < new_leg:
                    new_recharges += 1
                    new_remaining = capacity
                new_remaining -= new_leg
                new_leg = 0.0
                new_leg_from_hub = False
            order[pos] = nxt
            _dfs(
                pos + 1,
                mask | (1 << nxt),
                nxt,
                total_d + d[cur, nxt],
                total_r + r[cur, nxt],
                new_remaining,
                new_leg,
                new_leg_from_hub,
                new_recharges,
                order,
                d,
                r,
                c,
                feas,
                charge,
                capacity,
                n,
                front_d,
                front_r,
                front_q,
                front_order,
                count,
            )

    @njit
    def enumerate_front(d, r, c, feas, charge, capacity, n):
        front_d = np.empty(MAX_FRONT, dtype=np.float64)
        front_r = np.empty(MAX_FRONT, dtype=np.float64)
        front_q = np.empty(MAX_FRONT, dtype=np.int16)
        front_order = np.empty((MAX_FRONT, n), dtype=np.int16)
        count = np.zeros(1, dtype=np.int32)
        order = np.empty(n, dtype=np.int16)
        _dfs(
            0,
            0,
            0,
            0.0,
            0.0,
            capacity,
            0.0,
            True,
            0,
            order,
            d,
            r,
            c,
            feas,
            charge,
            capacity,
            n,
            front_d,
            front_r,
            front_q,
            front_order,
            count,
        )
        k = count[0]
        return front_d[:k].copy(), front_r[:k].copy(), front_q[:k].copy(), front_order[:k, :].copy()


def solve_enum(instance) -> list[dict]:
    if njit is None:
        raise RuntimeError("Numba no está disponible")
    n = instance.n
    d = np.asarray(instance.distance, dtype=np.float64)
    r = np.asarray(instance.risk, dtype=np.float64)
    c = np.asarray(instance.consumption, dtype=np.float64)
    feas = np.asarray(instance.feasible_edge, dtype=np.bool_)
    charge = np.asarray([node.charge for node in instance.nodes], dtype=np.bool_)
    fd, fr, fq, fo = enumerate_front(d, r, c, feas, charge, float(instance.capacity), n)
    result = []
    for i in range(len(fd)):
        result.append(
            {
                "distance": float(fd[i]),
                "risk": float(fr[i]),
                "recharges": int(fq[i]),
                "consumption": 0.0,
                "order": tuple(int(v) for v in fo[i]),
            }
        )
    return result
