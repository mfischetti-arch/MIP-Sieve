"""Synthetic tests of the post-experiment verifier. No timing claims."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import gurobipy as gp
from mip_sieve.application import run
from mip_sieve.portfolio import BASE
from mip_sieve.verify_point import check
import test_counts, test_packing, test_location, test_embedded, test_tls_s2
from mip_sieve import tls_s2


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e = gp.Env(empty=True)
        e.setParam('OutputFlag',0)
        e.setParam('Threads',1)
        e.start()
        cls.e = e
        cls.addClassCleanup(e.dispose)

    def verify_route(self,m,name):
        m.update()
        with m.copy() as original:
            r = run(m,BASE+(('tls',tls_s2.recognize),),self.e,30)
            self.assertEqual((r.selected,r.status),(name,2))
            self.assertAlmostEqual(check(original,r),r.objective,places=5)
            with self.assertRaisesRegex(ValueError,'objective mismatch'):
                check(original,replace(r,objective=r.objective+1))

    def test_routes(self):
        with test_packing.instance(self.e,[1,3,2,2],5,3,(),0) as m:
            self.verify_route(m,'packing')
        with test_counts.build(self.e,3,2,0) as m:
            self.verify_route(m,'counts')
        with test_location.original(self.e,[0,0],np.ones((2,2)),0) as m:
            self.verify_route(m,'location')
        with test_location.original(self.e,[0]*4,np.ones((4,2)),0) as m:
            y,x,z=test_embedded.variables(m,4,2,0)
            m.addConstr(gp.quicksum(y)==4)
            m.addConstr(x[0,0]+x[1,0]>=.75)
            self.verify_route(m,'groups')
        fixture=test_tls_s2.TLS()
        fixture.env=self.e
        self.addCleanup(fixture.doCleanups)
        m,_=fixture.fixture()
        self.verify_route(m,'tls')

    def test_corruption(self):
        with gp.Model(env=self.e) as m:
            x=m.addVar(vtype='B')
            y=m.addVar(ub=4)
            m.addConstr(x+y>=1)
            m.addQConstr(y*y+x<=5)
            m.setObjective(3+x*y+2*y*y)
            good=SimpleNamespace(point=[1,2],objective=13)
            self.assertEqual(check(m,good),13)
            for x0,y0,why in [(.5,1,'integrality'),(0,0,'linear row'),
                              (1,3,'quadratic row'),(1,5,'variable bound'),
                              (1,float('nan'),'invalid point')]:
                with self.assertRaisesRegex(ValueError,why):
                    check(m,SimpleNamespace(point=[x0,y0],objective=13))
            m.addGenConstrIndicator(x,1,y<=2)
            with self.assertRaisesRegex(ValueError,'unsupported model'):
                check(m,good)

