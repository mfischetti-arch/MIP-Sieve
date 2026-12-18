"""Offline validity checks, no timed benchmark solves."""
import unittest
from itertools import product as cartesian
from fractions import Fraction as F
import os
from pathlib import Path
import gurobipy as gp
from mip_sieve.oracle307 import product, build
from mip_sieve.tls303 import Input


class OracleTests(unittest.TestCase):
    def test_capacity(self):
        for left, right, d in cartesian(({0: 1}, {0: 2, 1: 5}, {0: 3, 1: 3, 2: 8}),
                                        ({4: 9}, {4: 2, 5: 7}, {4: 1, 5: 4, 6: 5}),
                                        (F(1, 2), 3, 8, 39, 200)):
            rows, cost = product(left, right, d, 7)
            self.assertEqual(len(cost), min(len(left), len(right)))
            for i, j in cartesian([None, *left], [None, *right]):
                fixed = {k: int(k in (i, j)) for k in (*left, *right)}
                # Each auxiliary has its own gate. At most one can be positive.
                bounds = {}
                for k in cost:
                    bounds[k] = min((rhs - sum(a * fixed.get(t, 0)
                                               for t, a in r.items())) / F(r[k])
                                    for r, sense, rhs in rows if k in r)
                    self.assertGreaterEqual(bounds[k], 0)
                self.assertLessEqual(sum(v > 0 for v in bounds.values()), 1)
                point = {**fixed, **bounds}
                for r, sense, rhs in rows:
                    self.assertEqual(sense, 'L-')
                    self.assertLessEqual(sum(a * point[t] for t, a in r.items()), rhs)
                self.assertEqual(sum(cost[k] * bounds[k] for k in cost),
                                 min(d, left.get(i, 0) * right.get(j, 0)))

    @unittest.skipUnless(os.getenv('TLS_DATA'), 'point TLS_DATA at the six CBF files')
    def test_build(self):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.setParam('Threads', 1)
            env.start()
            for n in (2, 4, 5, 6, 7, 12):
                f = Path(os.environ['TLS_DATA']) / f'tls{n}.cbf.gz'
                m = Input(f.read_bytes())
                w, p, x = build(m, env)
                with w:
                    self.assertEqual(w.NumQConstrs, 0)
                    self.assertEqual(w.NumIntVars, len(m.I))
                    self.assertEqual(set(x).intersection(range(m.n)), set(range(m.n)) - p.drop)
                    self.assertEqual(w.NumVars, m.n - len(m.q) + sum(
                        min(len(p.menus[u]), len(p.menus[v]))
                        for g in p.groups.values() for u, v, _ in g))
                    print(n, w.NumVars, w.NumConstrs)


if __name__ == '__main__':
    unittest.main()
