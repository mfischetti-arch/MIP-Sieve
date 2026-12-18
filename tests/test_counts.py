"""Functional tests for two different application modules in the same runner."""
import unittest
import gurobipy as gp
import numpy as np
from mip_sieve.application import run
from mip_sieve import counts
from mip_sieve import location
from test_location import original


MODULES=(('location',location.recognize),('counts',counts.recognize))


def build(e,k,d,seed,alter=''):
    rng=np.random.default_rng(seed)
    m=gp.Model(env=e)
    v=m.addVars(4*k,vtype='B')
    x=np.array([v[int(j)] for j in rng.permutation(4*k)],dtype=object).reshape(k,4)
    y=m.addVar(lb=-2,ub=2,obj=.125)
    for i in rng.permutation(k):
        m.addConstr(gp.quicksum(x[i])==d)
        for j,c in enumerate((1,4,2,2)):
            x[i,j].Obj=c
    m.ObjCon=-7.25
    m.addConstr(gp.quicksum(x[:,0])<=1)
    m.addConstr(gp.quicksum(3*x[i,1]-x[i,2]-x[i,3] for i in range(k))+y>=-10)
    if alter=='cost':
        x[0,0].Obj=np.nextafter(1.,2.)
    if alter=='external':
        m.addConstr(x[0,1]+y>=-1)
    if alter=='lazy':
        m.addConstr(y<=1).Lazy=1
    if alter=='indicator':
        m.addGenConstrIndicator(x[0,0],True,y<=1)
    m.update()
    return m


class Integers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e=gp.Env(empty=True)
        e.setParam('OutputFlag',0)
        e.setParam('Threads',1)
        e.start()
        cls.e=e
        cls.addClassCleanup(e.dispose)

    def test_paired(self):
        for k in (2,3,4):
            for d in (1,2,3):
                for seed in range(3):
                    with build(self.e,k,d,seed) as m,m.copy() as native:
                        fp=m.Fingerprint
                        a=run(native,(),self.e,30)
                        b=run(m,MODULES,self.e,30)
                        self.assertEqual((a.status,b.status,b.used),(2,2,'counts'),b)
                        self.assertEqual([(n,t) for n,_,t in b.probes],
                                         [('location',False),('counts',True)])
                        self.assertEqual(m.Fingerprint,fp)
                        self.assertEqual(m.Status,gp.GRB.LOADED)
                        self.assertAlmostEqual(a.objective,b.objective)

    def test_abstain(self):
        for alter in ('cost','external','lazy','indicator'):
            with build(self.e,2,1,1,alter) as m:
                self.assertIsNone(counts.recognize(m),alter)
        with build(self.e,2,1,1,'external') as m:
            a=run(m,MODULES,self.e,30)
            self.assertEqual((a.selected,a.used,a.status),(None,'native',2))

    def test_multiple_layers(self):
        with gp.Model(env=self.e) as m:
            x=m.addVars(3,5,vtype='B')
            m.addConstrs(x.sum(i,'*')==d for i,d in enumerate((1,1,2)))
            m.addConstrs(x.sum('*',j)<=1 for j in range(5))
            m.setObjective(gp.quicksum(j*x[i,j] for i,j in x))
            m.update()
            p=counts.recognize(m)
            with p.compact(self.e) as red:
                self.assertEqual(len(p.stack),2)
                self.assertEqual(red.NumVars,5)
            b=run(m,MODULES,self.e,30)
            self.assertEqual((b.used,b.status,b.objective),('counts',2,6.))
            self.assertEqual(b.point.reshape(3,5).sum(axis=1).tolist(),[1,1,2])

    def test_first_selection(self):
        for seq in (MODULES,MODULES[::-1]):
            with original(self.e,[1.,2.],np.array([[2.,1.],[1.,0.]]),0) as m:
                r=run(m,seq,self.e,30)
                self.assertEqual((r.used,r.status),('location',2))
                self.assertEqual(r.probes[-1][0],'location')
                self.assertEqual(len(r.probes),1 if seq==MODULES else 2)

    def test_failure_after_acceptance(self):
        def faulty(m):
            p=counts.recognize(m)
            p.recover=lambda m,s: np.zeros(m.NumVars)+np.nan
            return p
        def never(m):
            self.fail('unexpected second acceptance')
        with build(self.e,2,1,1) as m:
            r=run(m,(('fault',faulty),('never',never)),self.e,30)
            self.assertEqual((r.selected,r.used,r.status),('fault','native',2))
