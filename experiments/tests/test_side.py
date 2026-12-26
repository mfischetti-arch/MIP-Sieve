"""Side constraints: groups expected from the data, equal optimal values and accepted points on small random models."""
import itertools
import sys
import unittest
from pathlib import Path

import gurobipy as gp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import side_constraints as side
from mip_sieve import facility, groups


class SideTests(unittest.TestCase):
    def test_groups_and_values(self):
        rng = np.random.default_rng(200)
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        self.addCleanup(env.dispose)
        compared = 0
        for k in range(24):
            n, m, K, kind = int(rng.integers(4, 7)), int(rng.integers(2, 5)), int(rng.integers(2, 5)), "RB"[k % 2]
            f = rng.integers(1, 30, n).astype(float) if k % 4 < 2 else np.full(n, 15.)
            c = rng.integers(0 if k % 3 == 0 else 1, 40, (n, m)).astype(float)
            with self.subTest(k=k), side.build(env, f, c) as full:
                full.optimize()
                shares = side.shares(c, np.rint(full.getAttr("X")[:n]))
                limit = side.limit(kind, f, c, K, shares)[2]
                w = side.build(env, f, c, kind, K, limit)
                label = np.repeat(side.zones(f, c, K)[:, None], m, 1) if kind == "R" else side.bands(c, K)
                want = sorted((j, *map(int, np.flatnonzero(label[:, j] == v))) for j in range(m)
                              for v in np.unique(label[:, j]) if (label[:, j] == v).sum() > 1)
                plan = groups.recognize(w)
                got = []
                for g in plan.groups if plan else ():
                    place = plan.triples[g.ids, 0] - n
                    self.assertEqual(len(set(place % m)), 1)
                    got.append((int(place[0] % m), *sorted(map(int, place // m))))
                self.assertEqual(want, sorted(got))
                if plan is None:
                    continue
                values = []
                for q in (w.copy(), facility.build_persp_nolink(w, env, grp_plan=plan), facility.build_groups_compact(plan, env)[0]):
                    q.Params.MIPGap = 1e-7
                    q.optimize()
                    values.append(q.ObjVal if q.Status == 2 else np.inf)
                    if q.Status == 2 and len(values) > 1:
                        x = np.asarray(q.getAttr("X"))
                        x = side.from_drop(plan, x[:w.NumVars]) if len(values) == 2 else side.from_project(plan, x)
                        self.assertTrue(facility.verify_original_model(w, x)[0])
                best = np.inf
                for y in itertools.product((0, 1), repeat=n):
                    if any(y):
                        with w.copy() as q:
                            for v, t in zip(q.getVars(), y):
                                v.LB = v.UB = t
                            q.optimize()
                            best = min(best, q.ObjVal if q.Status == 2 else np.inf)
                values.append(best)
                if np.isfinite(values).any():
                    self.assertLessEqual(max(values) - min(values), 1e-3 * max(1, min(values)))
                    compared += 1
        self.assertGreater(compared, 8)


if __name__ == "__main__":
    unittest.main()
