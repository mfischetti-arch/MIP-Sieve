"""Benders decomposition against a quadratic program, complete enumeration and the original model, on random inputs."""
import itertools
import sys
import unittest
from pathlib import Path

import gurobipy as gp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benders
from mip_sieve import facility, location


class BendersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = gp.Env(empty=True)
        cls.env.setParam("OutputFlag", 0)
        cls.env.setParam("Threads", 1)
        cls.env.start()
        cls.addClassCleanup(cls.env.dispose)

    def test_separation(self):
        rng = np.random.default_rng(7)
        solved = 0
        for t in range(60):
            n, m = int(rng.integers(2, 12)), int(rng.integers(1, 6))
            c = rng.integers(0 if t % 3 == 0 else 1, 30, (n, m)).astype(float)
            y = rng.random(n) * (rng.random(n) < .7)
            y[rng.integers(n)] = 1 if t % 2 else .3
            y = np.minimum(1, y * max(1, 1 / y.sum()))
            if y.sum() < 1:
                y = np.maximum(y, 1 / n)
            with gp.Model(env=self.env) as q:
                on = np.flatnonzero(y > 0)
                x = {(i, j): q.addVar(ub=y[i]) for i in on for j in range(m)}
                q.addConstrs(gp.quicksum(x[i, j] for i in on) == 1 for j in range(m))
                q.setObjective(gp.quicksum(c[i, j] / y[i] * x[i, j] * x[i, j] for i in on for j in range(m)))
                q.Params.BarConvTol = 1e-10
                q.optimize()
                if q.Status == 2:
                    a, h = benders.Separator(c).cut(y)
                    self.assertAlmostEqual(a - h @ y, q.ObjVal, delta=1e-5 * max(1, q.ObjVal))
                    solved += 1
        self.assertGreater(solved, 40)

    def test_enumeration(self):
        rng = np.random.default_rng(8)
        for t in range(20):
            n, m = 9, int(rng.integers(3, 15))
            c = rng.integers(0 if t % 4 == 0 else 1, 40, (n, m)).astype(float)
            f = rng.integers(1, 60, n).astype(float)
            sep = benders.Separator(c)
            best = min(f[list(s)].sum() + sep.cost(np.isin(np.arange(n), s))
                       for r in range(1, n + 1) for s in itertools.combinations(range(n), r))
            plan = location.Projection(None, None, None, f, c, 5.)
            for base in (False, True):
                mip, _ = benders.solve(plan, self.env, t % 3, 60., base)
                with mip:
                    self.assertEqual(mip.Status, 2)
                    self.assertAlmostEqual(mip.ObjVal - 5, best, delta=1.0001e-4 * best)
                    self.assertLessEqual(mip.ObjBound - 5, best * (1 + 1e-4))

    def test_original_model(self):
        rng = np.random.default_rng(9)
        for t in range(3):
            n, m = 25, 30
            c = rng.integers(0 if t == 2 else 1000, 2001, (n, m)).astype(float)
            f = rng.integers(1000, 20000, n).astype(float)
            with gp.Model(env=self.env) as orig:
                y, x, z = orig.addVars(n, vtype="B", obj=f.tolist()), orig.addVars(n, m, ub=1), orig.addVars(n, m, obj=c.ravel().tolist())
                orig.addConstrs(x.sum("*", j) == 1 for j in range(m))
                for i in range(n):
                    for j in range(m):
                        orig.addConstr(x[i, j] <= y[i])
                        orig.addQConstr(x[i, j] * x[i, j] <= y[i] * z[i, j])
                orig.update()
                plan = location.recognize(orig)
                mip, _ = benders.solve(plan, self.env, 0, 60., False)
                with mip:
                    ok, *_, p = facility.verify_original_model(orig, plan.recover(orig, mip))
                    orig.optimize()
                    self.assertTrue(ok and mip.Status == orig.Status == 2)
                    self.assertAlmostEqual(p, mip.ObjBound, delta=1.0001e-4 * p)
                    self.assertLessEqual(mip.ObjBound, orig.ObjVal * (1 + 1e-6))
                    self.assertLessEqual(orig.ObjBound, p * (1 + 1e-6))


if __name__ == "__main__":
    unittest.main()
