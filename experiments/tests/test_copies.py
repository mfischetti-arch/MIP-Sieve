"""Substitution of copied variables on small random location models. Run from experiments: python -B -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import gurobipy as gp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mip_sieve import copies, facility, groups, location
from synthetic_copies import disguise


def solve(m):
    m.Params.MIPGap = m.Params.MIPGapAbs = 0
    m.Params.IntFeasTol = m.Params.FeasibilityTol = 1e-9
    m.optimize()
    assert m.Status == 2, m.Status
    m.Params.IntFeasTol, m.Params.FeasibilityTol = 1e-5, 1e-6
    return m.ObjVal


class CopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = gp.Env(empty=True)
        cls.env.setParam("OutputFlag", 0)
        cls.env.setParam("Threads", 1)
        cls.env.start()
        cls.addClassCleanup(cls.env.dispose)

    def test_recognition_and_recovery(self):
        rng = np.random.default_rng(20261224)
        for trial in range(30):
            mode, side = trial % 3, trial // 3 % 2
            n, m = int(rng.integers(3, 6)), int(rng.integers(2, 6))
            f, c = rng.uniform(1, 20, n), rng.uniform(1, 60, (n, m))
            if trial % 5 == 0:
                c[0, 0] = 0
            with self.subTest(trial=trial), disguise(rng, f, c, self.env, side, mode) as orig:
                self.assertIsNone(location.recognize(orig))
                self.assertIsNone(groups.recognize(orig))
                out = copies.substitute(orig, self.env)
                small = out.model
                self.assertIsNone(copies.once(small, self.env))
                self.assertEqual(small.NumVars, n + 2 * n * m)
                plan = location.recognize(small)
                whole = plan is not None
                plan = plan or groups.recognize(small)
                self.assertIsNotNone(plan)
                self.assertEqual(whole, not side and mode < 2)
                build = facility.build_location_compact if whole else facility.build_groups_compact
                work, _ = build(plan, self.env)
                values = [solve(orig), solve(small), solve(work)]
                self.assertLessEqual(max(values) - min(values), 2e-4 * max(1, abs(values[0])))
                for x, value in ((small.getAttr("X"), values[1]), (plan.recover(small, work), values[0])):
                    ok, *_, p = facility.verify_original_model(orig, out.expand(x))
                    self.assertTrue(ok)
                    self.assertAlmostEqual(p, value, delta=2e-4 * max(1, abs(p)))

    def test_nothing_to_do(self):
        with gp.Model(env=self.env) as g:                        # two binary variables: no continuous copy
            a = g.addVars(3, vtype="B", obj=1)
            g.addConstr(a[0] == a[1])
            g.addConstr(a.sum() >= 1)
            g.update()
            self.assertIsNone(copies.substitute(g, self.env))
        with gp.Model(env=self.env) as g:                        # a cycle that forces zero is left to the solver
            v = g.addVars(2)
            g.addConstr(v[0] == v[1])
            g.addConstr(v[0] == 2 * v[1])
            g.update()
            self.assertIsNone(copies.substitute(g, self.env))

    def test_constants(self):
        with gp.Model(env=self.env) as g:                        # x = 3 in x w + x x + 2 w <= 20, cost x - w, w = 2 u
            x, w, u = g.addVar(lb=3, ub=3, obj=1), g.addVar(obj=-1), g.addVar(ub=50)
            g.addConstr(w == 2 * u)
            g.addQConstr(x * w + x * x + 2 * w <= 20)
            g.update()
            out = copies.substitute(g, self.env)
            self.assertEqual(out.model.NumVars, 1)
            self.assertAlmostEqual(solve(out.model), 3 - 11 / 5, places=6)
            self.assertAlmostEqual(out.expand(out.model.getAttr("X"))[1], 2.2, places=6)


if __name__ == "__main__":
    unittest.main()
