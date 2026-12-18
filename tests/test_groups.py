"""Exercise the actual portfolio, including overlap, refusal and recovery."""
import unittest
from itertools import product
from unittest.mock import patch
import gurobipy as gp
import numpy as np
from mip_sieve.application import run
from test_location import original
from test_embedded import variables
from test_packing import instance
from test_counts import build as choices
from mip_sieve import groups
from mip_sieve import portfolio


class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e=gp.Env(empty=True)
        e.setParam('OutputFlag',0)
        e.setParam('Threads',1)
        e.start()
        cls.e=e
        cls.addClassCleanup(e.dispose)

    def compare(self,m,route,modules=portfolio.BASE):
        m.update()
        fp=m.Fingerprint
        with m.copy() as native:
            baseline=run(native,portfolio.NATIVE,self.e,30)
        result=run(m,modules,self.e,30)
        self.assertEqual(result.selected,route)
        self.assertEqual(result.used,route or 'native',result.reason)
        self.assertEqual((baseline.status,result.status),(2,2))
        np.testing.assert_allclose(baseline.objective,result.objective,rtol=3e-6,atol=2e-6)
        self.assertEqual(m.Fingerprint,fp)
        return result

    def test_priority_and_linear_routes(self):
        for seed in range(3):
            with original(self.e,[0,0],np.ones((2,2)),seed) as m:
                self.assertIsNotNone(groups.recognize(m))
                r=self.compare(m,'location')
                self.assertEqual(len(r.probes),1)
            with choices(self.e,3,2,seed) as m:
                r=self.compare(m,'counts')
                self.assertEqual([p[0] for p in r.probes],['location','groups','packing','counts'])
            with instance(self.e,[1,3,2,2],5,3,(),seed) as m:
                r=run(m,portfolio.BASE,self.e,30)
                self.assertEqual((r.selected,r.used,r.objective),('packing','packing-direct',14.))
            with choices(self.e,2,1,seed,'indicator') as m:
                self.compare(m,None)

    def test_two_zone_quota_and_external_integer(self):
        # All openings forced. An unconstrained customer splits uniformly.
        # A constrained customer puts 3/8 on each of the first two facilities.
        for k,seed in product((1,2),range(3)):
            with original(self.e,[0]*4,np.ones((4,2)),seed) as m:
                y,x,z=variables(m,4,2,seed)
                staff=m.addVar(vtype='I',obj=2)
                m.addConstr(gp.quicksum(y)==4)
                m.addConstr(2*staff>=gp.quicksum(y))
                for j in range(k):
                    m.addConstr(x[0,j]+x[1,j]>=.75)
                m.update()
                p=groups.recognize(m)
                self.assertEqual(len(p.groups),2+k)
                ans=self.compare(m,'groups')
                self.assertAlmostEqual(ans.objective,3.25+4+k*.3125+(2-k)*.25,places=5)
                if k==1:
                    old=self.compare(m,'customers',portfolio.CUSTOMERS)
                    self.assertAlmostEqual(ans.objective,old.objective,places=5)
                else:
                    self.compare(m,None,portfolio.CUSTOMERS)

    def test_variable_mass(self):
        for costs,mask,u in product(((0,0),(0,2),(1,4)),range(4),(0.,.25,1.)):
            with self.subTest(costs=costs,mask=mask,u=u), original(
                    self.e,[0]*3,np.array([3.,*costs]).reshape(3,1),2) as m:
                y,x,z=variables(m,3,1,2)
                m.addConstr(x[0,0]==1-u)
                for i,bit in enumerate((1,mask&1,mask>>1)):
                    m.addConstr(y[i]==bit)
                m.update()
                p=groups.recognize(m)
                if u>0 and mask==0:
                    with p.compact(self.e) as a:
                        a.optimize()
                        m.optimize()
                        self.assertEqual((a.Status,m.Status),(3,3))
                    continue
                a=self.compare(m,'groups')
                opened=[c for i,c in enumerate(costs) if mask & (1<<i)]
                cost=0. if u==0 or 0 in opened else u*u/sum(1/c for c in opened)
                self.assertAlmostEqual(a.objective,3.25+3*(1-u)**2+cost,places=5)

    def test_capacity_and_near_match(self):
        for mode in ('one','all','bit','side','lazy'):
            with original(self.e,[1]*4,np.ones((4,2)),1) as m:
                y,x,z=variables(m,4,2,1)
                if mode in ('one','all'):
                    for i in range(1 if mode=='one' else 4):
                        m.addConstr(gp.quicksum(x[i])<=1)
                elif mode=='bit':
                    for j in range(2):
                        m.addConstr(x[0,j]+np.nextafter(1.,2.)*x[1,j]<=.8)
                        m.addConstr(x[2,j]<=.8)
                elif mode=='side':
                    m.addConstr(z[1,0]<=.1)
                else:
                    m.addConstr(y[0]+y[1]<=2).Lazy=1
                m.update()
                p=groups.recognize(m)
                if mode in ('all','bit','lazy'):
                    self.assertIsNone(p,mode)
                else:
                    self.assertEqual(sorted(len(g.ids) for g in p.groups),
                                     [3,3] if mode=='one' else [3,4])
                    self.compare(m,'groups')

    def test_invalid_lift_falls_back(self):
        with original(self.e,[0]*3,np.ones((3,1)),4) as m:
            y,x,z=variables(m,3,1,4)
            m.addConstr(x[0,0]==.25)
            m.update()
            with patch.object(groups.Plan,'recover',side_effect=ValueError('bad group lift')):
                a=run(m,portfolio.BASE,self.e,30)
            self.assertEqual((a.selected,a.used,a.reason,a.status),
                             ('groups','native','bad group lift',2))
            self.assertAlmostEqual(a.objective,3.25+.25**2+2*.375**2,places=5)
