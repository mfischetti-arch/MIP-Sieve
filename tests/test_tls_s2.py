"""Run with MIP-Sieve on PYTHONPATH. Set TLS_ARCHIVE to replay R304 offline."""
import hashlib
import json
import os
from pathlib import Path
import tarfile
import unittest

import gurobipy as gp
import numpy as np
from mip_sieve.tls_s2 import recognize


class TLS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = gp.Env(empty=True)
        cls.env.setParam('OutputFlag', 0)
        cls.env.setParam('Threads', 1)
        cls.env.start()

    @classmethod
    def tearDownClass(cls):
        cls.env.dispose()

    def fixture(self, variant='', reverse=False):
        w = gp.Model(env=self.env)
        self.addCleanup(w.dispose)
        inf = gp.GRB.INFINITY
        types = {'u':'I', 'v':'I', 'a':'C', 'b':'I', 'x':'C'}
        if variant == 'relax':
            types['v'] = 'C'
        cols = {k:w.addVar(lb=0 if k in 'ab' else -inf, vtype=types[k])
                for k in (reversed(types) if reverse else types)}
        u,v,a,b,x = (cols[k] for k in 'uvabx')
        rows = [-u >= -1, -v >= -1, v >= 0, a-3*u == 1, b-8*v == 1,
                x-u-2*v >= 3]
        if variant != 'unsigned':
            rows.append(u >= 0)
        if variant == 'offset':
            rows[3] = a-3*u == 2
        if variant == 'nonsquare':
            rows[4] = b-7*v == 1
        if variant == 'cancellation':
            rows[5] = x-u-v >= 3
        if variant == 'movable':
            rows[5] = x-u-2*v <= 3
        if variant == 'external':
            rows.append(x <= 4)
        for row in (reversed(rows) if reverse else rows):
            w.addConstr(row)
        w.addQConstr(x*x <= a*b+(1 if variant == 'qoffset' else 0))
        w.setObjective(u+v+(x if variant == 'cost' else 0))
        if variant == 'bound':
            x.UB = 5
        w.update()
        return w, cols

    def test_driver(self):
        from mip_sieve import application
        from mip_sieve import portfolio
        for rev in (False,True):
            w, cols = self.fixture(reverse=rev)
            out = application.run(w,tuple(portfolio.BASE)+(('tls',recognize),),self.env,30)
            self.assertEqual((out.selected,out.used,out.status,out.objective),
                             ('tls','tls',gp.GRB.OPTIMAL,2.),out)
            self.assertEqual([out.point[cols[k].index] for k in 'uvabx'],[1,1,4,9,6])

    def test_abstain(self):
        for reason in ('cost','offset','nonsquare','movable','external','qoffset',
                       'bound','unsigned','relax','cancellation'):
            with self.subTest(reason=reason):
                self.assertIsNone(recognize(self.fixture(reason)[0]))

    def test_recovery_rejects_bad_points(self):
        w, cols = self.fixture()
        p = recognize(w)
        class Candidate:
            ObjVal = 2.
            def getAttr(self, attr):
                return values
        for values in ([.5,1,4,9], [0,1,1,9], [2,1,7,9]):
            with self.assertRaises(ValueError):
                p.recover(w,Candidate())

    @unittest.skipUnless(os.environ.get('TLS_ARCHIVE'),'Optional archive replay')
    def test_archived_points(self):
        from mip_sieve.pilot304 import build
        from mip_sieve.tls303 import Input
        path = Path(os.environ['TLS_ARCHIVE'])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         'bbcf71bfd1975f9fe3ba84afc553fa13a3096c438818836c2b6a02d8be4dfe1b')
        count = 0
        with tarfile.open(path) as ar:
            data = [json.loads(line) for lane in range(4)
                    for line in ar.extractfile(f'lane{lane}.jsonl')]
            for k in (2,4,5,6,7,12):
                m = Input(ar.extractfile(f'tls{k}.cbf.gz').read())
                with build(self.env,m,False)[0] as w:
                    p = recognize(w)
                    self.assertIsNotNone(p)
                    with p.compact(self.env) as s:
                        size = (s.NumVars,s.NumConstrs)
                        self.assertEqual(s.NumQConstrs,0)
                    for r in data:
                        if r['instance'] != k or 'point' not in r:
                            continue
                        if r['arm'] == 'transport':
                            self.assertEqual(size,(r['n'],r['r']))
                        pt = dict(r['point'])
                        class Candidate:
                            ObjVal = r['obj']
                            def getAttr(self, attr):
                                return [pt[j] for j in p.kept]
                        z = p.recover(w,Candidate())
                        self.assertTrue(np.isfinite(z).all())
                        rational = p.plan.lift(pt)
                        # CBF decimal data and Gurobi binary64 data may have
                        # different affine costs. Check each convention separately.
                        from mip_sieve.tls303 import Plan
                        exact = Plan(m).lift(pt)
                        self.assertAlmostEqual(float(m.verify(exact)),r['obj'],6)
                        self.assertTrue(np.max(np.abs(z-np.array(exact,float))) < 1e-6)
                        self.assertEqual([rational[j] for j in m.I],[exact[j] for j in m.I])
                        count += 1
        self.assertEqual(count,44)


if __name__ == '__main__':
    unittest.main()
