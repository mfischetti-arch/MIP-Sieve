"""Functional tests for embedded quadratic location, no performance data."""
import unittest
import numpy as np
import gurobipy as gp
from mip_sieve.application import run
from test_location import original
from mip_sieve import location
from mip_sieve import embedded


def variables(m, n, k, seed):
    a = np.asarray(m.getVars(),object)[np.random.default_rng(seed).permutation(n+2*n*k)]
    x,z = a[n:].reshape(2,n,k)
    return a[:n],x,z


class Embedded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e = gp.Env(empty=True)
        e.setParam('OutputFlag',0)
        e.setParam('Threads',1)
        e.start()
        cls.e = e
        cls.addClassCleanup(e.dispose)
        cls.mods = (('whole',location.recognize),('partial',embedded.recognize))

    def compare(self, m, count, value=None):
        m.update()
        f = m.Fingerprint
        self.assertIsNone(location.recognize(m))
        p = embedded.recognize(m)
        self.assertEqual(len(p.blocks) if p else 0,count)
        m.Params.MIPGap = 1e-8
        with m.copy() as native:
            a = run(native,(),self.e,30)
        b = run(m,self.mods,self.e,30)
        self.assertEqual(f,m.Fingerprint)
        self.assertEqual(b.used,'partial' if count else 'native',b.reason)
        self.assertEqual((a.status,b.status),(2,2))
        np.testing.assert_allclose(a.objective,b.objective,atol=2e-6,rtol=1e-6)
        if value is not None:
            self.assertAlmostEqual(b.objective,value,places=5)

    def test_pinned(self):
        for seed in range(3):
            with original(self.e,[0,0],np.ones((2,3)),seed) as m:
                y,x,z = variables(m,2,3,seed)
                m.addConstr(y[0]+y[1] == 2)
                m.addConstr(x[0,0] == .25)
                self.compare(m,2,3.25 + .625 + 2*.5)

    def test_masks(self):
        c = np.array([[0.,2.,0.],[0.,0.,4.],[0.,1.,3.]])
        for seed in range(3):
            for mask in range(1,8):
                with original(self.e,[0,0,0],c,seed) as m:
                    y,x,z = variables(m,3,3,seed)
                    on = ((mask >> np.arange(3)) & 1).astype(int)
                    for var,bit in zip(y,on):
                        m.addConstr(var == int(bit))
                    h = m.addVar(vtype='I',obj=2)
                    m.addConstr(h >= y[0]+y[1])
                    opt = 3.25 + 2*sum(on[:2]) + sum(
                        0 if 0 in col else 1/sum(1/col) for col in c[on==1].T)
                    self.compare(m,3,opt)

    def test_touched(self):
        for err,expected in [('capacity',0),('reuse',1),('extra',0),('cross',0),
                             ('lazy',0),('bound',2),('linear',2),('link',2),
                             ('range',2),('repeat',2),('cone',2)]:
            with self.subTest(err=err), original(self.e,[1,2],np.ones((2,3)),7,err) as m:
                plan = embedded.recognize(m)
                self.assertEqual(len(plan.blocks) if plan else 0,expected)
        with original(self.e,[0,0],np.ones((2,3)),2) as m:
            y,x,z = variables(m,2,3,2)
            m.addConstr(z[1,2] <= .0625)
            m.addConstr(x[0,0] + x[0,1] <= .5)
            self.compare(m,0)
        with original(self.e,[0,0],np.ones((2,3)),2) as m:
            y,x,z = variables(m,2,3,2)
            m.addConstr(z[1,2] <= .0625)
            self.compare(m,2,3.25+.625+1)

    def test_distinct_neighborhoods(self):
        with gp.Model(env=self.e) as m:
            y = m.addVars(3,vtype='B',obj=[1,10,2])
            for pair in [(0,1),(1,2)]:
                x = m.addVars(pair,ub=1)
                z = m.addVars(pair)
                m.addConstr(x.sum() == 1)
                for i in pair:
                    m.addConstr(x[i] <= y[i])
                    m.addQConstr(x[i]*x[i] <= y[i]*z[i])
            self.compare(m,2,3)

    def test_full_size(self):
        with original(self.e,[0,0],np.ones((2,1000)),11) as m:
            y,x,z = variables(m,2,1000,11)
            m.addConstr(gp.quicksum(x[0,:50]) <= 20)
            m.update()
            p = embedded.recognize(m)
            self.assertEqual(len(p.blocks),950)
            with p.compact(self.e) as small:
                self.assertEqual(small.NumQConstrs,1050)
                self.assertEqual(small.NumVars,2102)
