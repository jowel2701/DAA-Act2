"""Pruebas de geometría, modelo, Pareto, desvíos y de los tres solvers."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from common.geometry import (
    point_in_polygon,
    segment_inside_length,
    segment_polygon_intersects,
    segments_intersect,
)
from common.model import Instance, Node, Zone
from common.pareto import Archive, diversity_2d, dominates, hypervolume_2d, reference_from_front
from common.search import crossings, hull_order, uncross
from common.visibility import VisibilityGraph, inflate
from exact_bb.solver import _exact_python, _prepare, solve as solve_exact
from geo_heuristic.solver import solve as solve_geo
from metaheuristic.solver import solve as solve_meta


class GeometryTests(unittest.TestCase):
    def test_segment_intersection(self):
        self.assertTrue(segments_intersect((0, 0), (4, 4), (0, 4), (4, 0)))
        self.assertFalse(segments_intersect((0, 0), (1, 1), (2, 2), (3, 3)))

    def test_point_in_polygon(self):
        square = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertTrue(point_in_polygon((2, 2), square))
        self.assertFalse(point_in_polygon((5, 2), square))

    def test_inside_length(self):
        square = [(0, 0), (2, 0), (2, 2), (0, 2)]
        self.assertAlmostEqual(segment_inside_length((-1, 1), (3, 1), square), 2.0)
        self.assertTrue(segment_polygon_intersects((-1, 1), (3, 1), square))

    def test_inflate_aleja_del_centro(self):
        square = [(0, 0), (4, 0), (4, 4), (0, 4)]
        inflado = inflate(square, 0.5)
        self.assertTrue(all(
            math.dist((2, 2), p) > math.dist((2, 2), q)
            for p, q in zip(inflado, square)
        ))


class VisibilityTests(unittest.TestCase):
    def test_desvio_rodea_el_muro(self):
        muro = ((4.0, -1.0), (6.0, -1.0), (6.0, 1.0), (4.0, 1.0))
        grafo = VisibilityGraph([muro])
        a, b = (0.0, 0.0), (10.0, 0.0)
        camino = grafo.shortest_path(a, b)
        self.assertIsNotNone(camino)
        self.assertGreater(len(camino), 2)  # no es la recta
        self.assertGreater(
            sum(math.dist(p, q) for p, q in zip(camino, camino[1:])), 10.0
        )
        for p, q in zip(camino, camino[1:]):
            self.assertFalse(segment_polygon_intersects(p, q, muro))

    def test_sin_obstaculo_es_recto(self):
        grafo = VisibilityGraph([((4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0))])
        self.assertEqual(grafo.shortest_path((0.0, 0.0), (10.0, 0.0)), [(0.0, 0.0), (10.0, 0.0)])


class ModelTests(unittest.TestCase):
    def make_instance(self, capacity=100.0):
        nodes = [
            Node(0, 0.0, 0.0, True),
            Node(1, 0.0, 1.0, False),
            Node(2, 1.0, 1.0, True),
            Node(3, 1.0, 0.0, False),
        ]
        return Instance("cuadrado", nodes, [], [], capacity)

    def test_feasible_cycle(self):
        inst = self.make_instance()
        sol = inst.evaluate([1, 2, 3])
        self.assertIsNotNone(sol)
        self.assertAlmostEqual(sol["distance"], 4.0)
        self.assertEqual(sol["recharges"], 0)

    def test_la_pared_obliga_a_rodear(self):
        nodes = [Node(0, 0.0, 0.0, True), Node(1, 4.0, 0.0, False)]
        wall = Zone("muro", ((1.0, -1.0), (2.0, -1.0), (2.0, 1.0), (1.0, 1.0)))
        inst = Instance("rodeo", nodes, [wall], [], 100.0)
        # La arista existe, pero es más larga que la recta y rodea el muro.
        self.assertTrue(inst.feasible_edge[0][1])
        self.assertGreater(inst.distance[0][1], 4.0)
        camino = inst.leg_path(0, 1)
        for p, q in zip(camino, camino[1:]):
            self.assertFalse(segment_polygon_intersects(p, q, wall.vertices))

    def test_battery_recharge(self):
        # Capacidad 3.0: el primer tramo (1,42 + 1,42) cabe, pero al llegar a la
        # estación ya no alcanza para volver, así que hay que recargar.
        inst = self.make_instance(capacity=3.0)
        sol = inst.evaluate([1, 2, 3])
        self.assertIsNotNone(sol)
        self.assertEqual(sol["recharges"], 1)

    def test_ruta_incompleta_no_es_valida(self):
        inst = self.make_instance()
        self.assertIsNone(inst.evaluate([1, 2]))
        self.assertIsNone(inst.evaluate([1, 1, 3]))


class ParetoTests(unittest.TestCase):
    def test_dominance(self):
        self.assertTrue(dominates((1, 2, 1), (2, 2, 1)))
        self.assertFalse(dominates((1, 2, 1), (1, 1, 2)))

    def test_hypervolume(self):
        self.assertAlmostEqual(hypervolume_2d([(1, 1), (2, 0.5)], (3, 3)), 4.5)

    def test_diversidad_es_distancia_media_entre_pares(self):
        self.assertAlmostEqual(diversity_2d([(0, 0), (1, 1)], (0, 0), (1, 1)), math.sqrt(2))
        self.assertEqual(diversity_2d([(0, 0)], (0, 0), (1, 1)), 0.0)

    def test_referencia_sale_de_la_frontera(self):
        # Un punto dominado y lejano no debe desplazar la referencia.
        frente = [(10, 10), (20, 5), (30, 1)]
        referencia = reference_from_front(frente + [(200, 200)])
        self.assertLess(referencia[0], 60)
        self.assertLess(referencia[1], 40)

    def test_archive(self):
        a = Archive()
        a.add({"distance": 2, "risk": 2, "recharges": 1, "order": (1,)})
        a.add({"distance": 1, "risk": 3, "recharges": 1, "order": (1,)})
        self.assertEqual(len(a), 2)
        a.add({"distance": 3, "risk": 3, "recharges": 1, "order": (1,)})
        self.assertEqual(len(a), 2)


class GeometricHeuristicTests(unittest.TestCase):
    def make_instance(self):
        rng = random.Random(3)
        nodes = [Node(0, 50.0, 50.0, True)]
        for i in range(1, 12):
            nodes.append(Node(i, rng.uniform(5, 95), rng.uniform(5, 95), i % 3 == 0))
        return Instance("geo", nodes, [], [], 100000.0)

    def test_envolvente_es_un_recorrido_valido(self):
        inst = self.make_instance()
        order = hull_order(inst, (1.0, 1.0, 0.25))
        self.assertEqual(sorted(order), inst.destinations)
        self.assertIsNotNone(inst.evaluate(order))

    def test_el_2_opt_elimina_cruces(self):
        nodes = [
            Node(0, 0.5, 2.0, True),
            Node(1, 0.0, 0.0, False),
            Node(2, 1.0, 1.0, False),
            Node(3, 0.0, 1.0, False),
            Node(4, 1.0, 0.0, False),
        ]
        inst = Instance("cuadrado", nodes, [], [], 100000.0)
        malo = [1, 2, 3, 4]
        self.assertGreater(len(crossings(inst, malo)), 0)
        limpio = uncross(inst, inst.evaluate(malo), (1.0, 0.0, 0.0))
        self.assertLess(
            len(crossings(inst, list(limpio["order"]))),
            len(crossings(inst, malo)),
        )


class ExactTests(unittest.TestCase):
    def make_instance(self, seed=5, n=6):
        rng = random.Random(seed)
        nodes = [Node(0, 50.0, 50.0, True)]
        for i in range(1, n + 1):
            nodes.append(Node(i, rng.uniform(10, 90), rng.uniform(10, 90), i % 2 == 0))
        zonas = [Zone("RZ", ((30.0, 30.0), (45.0, 30.0), (45.0, 45.0), (30.0, 45.0)), 1.0)]
        return Instance("pequena", nodes, [], zonas, 100000.0)

    def test_bb_coincide_con_la_fuerza_bruta(self):
        inst = self.make_instance()
        referencia, _ = _exact_python(inst, _prepare(inst), 10**9)
        frente_ref = Archive()
        for sol in referencia:
            frente_ref.add(sol)
        salida = solve_exact(inst)
        self.assertTrue(salida["complete"])
        a = sorted((round(s["distance"], 6), round(s["risk"], 6), s["recharges"]) for s in frente_ref.entries)
        b = sorted((round(s["distance"], 6), round(s["risk"], 6), s["recharges"]) for s in salida["archive"])
        self.assertEqual(a, b)

    def test_bb_encuentra_el_optimo_en_n_cuatro(self):
        inst = self.make_instance(seed=9, n=4)
        salida = solve_exact(inst)
        mejor = min(
            (inst.evaluate(o) for o in itertools.permutations(inst.destinations)),
            key=lambda s: (s is None, s["distance"] if s else 0.0),
        )
        self.assertIsNotNone(mejor)
        self.assertAlmostEqual(
            min(s["distance"] for s in salida["archive"]), mejor["distance"], places=6
        )


class SolverSmokeTests(unittest.TestCase):
    def make_instance(self):
        nodes = [
            Node(0, 0.0, 0.0, True),
            Node(1, 0.0, 3.0, False),
            Node(2, 3.0, 3.0, True),
            Node(3, 3.0, 0.0, False),
            Node(4, 1.5, 1.5, False),
        ]
        return Instance("smoke", nodes, [], [], 100.0)

    def test_geo(self):
        result = solve_geo(self.make_instance(), time_limit=0.2, seed=1, restarts=4)
        self.assertGreaterEqual(len(result["archive"]), 1)
        self.assertIsNotNone(result["best"])

    def test_meta(self):
        result = solve_meta(self.make_instance(), time_limit=0.2, seed=1, restarts=1, iterations=100)
        self.assertGreaterEqual(len(result["archive"]), 1)
        self.assertIsNotNone(result["best"])

    def test_soluciones_son_factibles(self):
        inst = self.make_instance()
        for result in (
            solve_geo(inst, time_limit=0.2, seed=2, restarts=3),
            solve_meta(inst, time_limit=0.2, seed=2, restarts=1, iterations=80),
        ):
            for sol in result["archive"]:
                self.assertIsNotNone(inst.evaluate(sol["order"]))


if __name__ == "__main__":
    unittest.main()
