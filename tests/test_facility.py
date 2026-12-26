"""Quadratic location: cuts, relaxations and optimal values of the formulations on small random inputs."""
import unittest
from itertools import product

import gurobipy as gp
import numpy as np

from mip_sieve import facility, location


def perspective(env, f, c, quadratic=False):
    n, m = c.shape
    w = gp.Model(env=env)
    y = w.addVars(n, vtype="B", obj=f.tolist())
    x = w.addVars(n, m, ub=1.0)
    z = {} if quadratic else w.addVars(n, m, obj=c.ravel().tolist())
    w.addConstrs(x.sum("*", j) == 1 for j in range(m))
    for i in range(n):
        for j in range(m):
            w.addConstr(x[i, j] <= y[i])
            if not quadratic:
                w.addQConstr(x[i, j] * x[i, j] <= y[i] * z[i, j])
    if quadratic:
        w.setObjective(gp.quicksum(f[i] * y[i] for i in range(n))
                       + gp.quicksum(c[i, j] * x[i, j] * x[i, j] for i in range(n) for j in range(m)))
    w.update()
    return w


class FacilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = gp.Env(empty=True)
        cls.env.setParam("OutputFlag", 0)
        cls.env.setParam("Threads", 1)
        cls.env.start()
        cls.addClassCleanup(cls.env.dispose)

    def relaxation(self, model):
        with model.relax() as r:
            r.optimize()
            self.assertEqual(r.Status, 2)
            return r.ObjVal

    def optimum(self, model):
        model.Params.MIPGap = model.Params.MIPGapAbs = 0
        model.optimize()
        self.assertEqual(model.Status, 2)
        return model.ObjVal

    def test_cuts_are_valid(self):
        rng = np.random.default_rng(377)
        for trial in range(50):
            n = int(rng.integers(2, 8))
            c = rng.uniform(.5, 50, n)
            if trial % 3 == 0:
                c[0] = 0
            for lam in [*facility.choose_lambdas(c[c > 0], k=4), 0., 1.5 * c.max()]:
                h = facility.tangent_h(c, lam)
                for y in product((0, 1), repeat=n):
                    if any(y):
                        used = c[np.array(y) == 1]
                        for u in (0, .25, .5, 1):
                            cost = 0 if (used == 0).any() else u * u / (1 / used).sum()
                            self.assertLessEqual(2 * lam * u - h @ y, cost + 1e-10)

    def test_formulations_agree(self):
        rng = np.random.default_rng(1)
        for _ in range(3):
            f, c = rng.uniform(10, 40, 6), rng.uniform(1, 50, (6, 10))
            c[0, 0] = 0
            with perspective(self.env, f, c) as model:
                plan = location.recognize(model)
                drop = facility.build_persp_nolink(model, self.env, loc_plan=plan)
                project, _ = facility.build_location_compact(plan, self.env, tangents_k=0)
                cuts, count = facility.build_location_compact(plan, self.env, tangents_k=3)
                self.assertGreater(count, 0)
                a, b, p, t = map(self.relaxation, (model, drop, project, cuts))
                self.assertAlmostEqual(b, p, delta=1e-4 * max(1, p))
                self.assertTrue(p - 1e-4 <= t <= a + 1e-4)
                best = self.optimum(model)
                for other in (project, cuts):
                    self.assertAlmostEqual(best, self.optimum(other), delta=1e-4)
                    ok, *_, cost = facility.verify_original_model(model, plan.recover(model, other))
                    self.assertTrue(ok)
                    self.assertAlmostEqual(cost, best, delta=1e-4)

    def test_quadratic_objective(self):
        rng = np.random.default_rng(2)
        f, c = rng.uniform(10, 40, 6), rng.uniform(1, 50, (6, 10))
        with perspective(self.env, f, c, True) as model:
            plan = facility.recognize_quad_obj(model)
            self.assertIsNotNone(plan)
            other, _ = plan.compact(self.env, tangents_k=3)
            best = self.optimum(model)
            self.assertAlmostEqual(best, self.optimum(other), delta=1e-4)
            ok, *_, cost = facility.verify_original_model(model, plan.recover(model, other))
            self.assertTrue(ok)
            self.assertAlmostEqual(cost, best, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
