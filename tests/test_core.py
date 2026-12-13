import math
import unittest

from common.geometry import point_in_polygon, segment_inside_length, segment_polygon_intersects, segments_intersect
from common.model import Instance, Node, Zone
from common.pareto import Archive, diversity_2d, dominates, hypervolume_2d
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

    def test_no_fly_blocks_edge(self):
        nodes = [Node(0, 0.0, 0.0, True), Node(1, 4.0, 0.0, False)]
        wall = Zone("muro", ((1.0, -1.0), (2.0, -1.0), (2.0, 1.0), (1.0, 1.0)))
        inst = Instance("bloqueada", nodes, [wall], [], 100.0)
        self.assertFalse(inst.feasible_edge[0][1])
        self.assertIsNone(inst.evaluate([1]))

    def test_battery_recharge(self):
        inst = self.make_instance(capacity=3.0)
        sol = inst.evaluate([1, 2, 3])
        self.assertIsNotNone(sol)
        self.assertGreaterEqual(sol["recharges"], 1)


class ParetoTests(unittest.TestCase):
    def test_dominance(self):
        self.assertTrue(dominates((1, 2, 1), (2, 2, 1)))
        self.assertFalse(dominates((1, 2, 1), (1, 1, 2)))

    def test_hypervolume(self):
        self.assertAlmostEqual(hypervolume_2d([(1, 1), (2, 0.5)], (3, 3)), 4.5)

    def test_diversity(self):
        self.assertAlmostEqual(diversity_2d([(0, 0), (1, 1)], (0, 0), (1, 1)), math.sqrt(2))

    def test_archive(self):
        a = Archive()
        a.add({"distance": 2, "risk": 2, "recharges": 1, "order": (1,)})
        a.add({"distance": 1, "risk": 3, "recharges": 1, "order": (1,)})
        self.assertEqual(len(a), 2)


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

    def test_meta(self):
        result = solve_meta(self.make_instance(), time_limit=0.2, seed=1, restarts=1, iterations=100)
        self.assertGreaterEqual(len(result["archive"]), 1)


if __name__ == "__main__":
    unittest.main()
