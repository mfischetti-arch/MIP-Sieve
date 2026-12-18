"""Functional checks only. Run with Gurobi from the kit directory."""
import unittest
from itertools import product
import gurobipy as gp
import numpy as np
from mip_sieve.application import run
from mip_sieve.location import recognize


def original(env,f,c,seed,err=''):
    rng=np.random.default_rng(seed)
    n,m=c.shape
    mdl=gp.Model(env=env)
    v=mdl.addVars(n+2*n*m)
    a=np.array([v[int(i)] for i in rng.permutation(len(v))],dtype=object)
    y=a[:n]
    x,z=a[n:].reshape(2,n,m)
    for i in range(n):
        y[i].VType='B'
        y[i].UB=1
        y[i].Obj=f[i]
        for j in range(m):
            x[i,j].UB=1
            if err=='implicit':x[i,j].UB=gp.GRB.INFINITY
            z[i,j].Obj=c[i,j]
    mdl.ObjCon=3.25
    if err=='binary':y[0].VType='C'
    if err=='bound':x[0,0].UB=.8
    if err=='cost':z[0,0].Obj=0
    if err=='linear':x[0,0].Obj=1
    if err=='range':z[0,0].Obj=1e-8
    if err=='max':mdl.ModelSense=-1
    if err=='capacity':mdl.addConstr(gp.quicksum(x[0])<=1)
    for idx in rng.permutation((2*n+1)*m):
        i,j=divmod(int(idx),m)
        if i==2*n:
            row=mdl.addConstr(gp.quicksum(x[:,j])==1)
            if j==0 and err=='lazy':row.Lazy=1
            if j==0 and err=='demand':row.RHS=2
        elif i<n:
            k=int(i==j==0 and err in ('link','repeat'))
            mdl.addConstr(x[i,j]<=y[i+k])
        else:
            i-=n
            defect=err if i==j==0 else ''
            p=y[i+int(defect in ('cone','repeat'))]
            zz=z[i,j+int(defect=='reuse')]
            if err=='milp':continue
            lhs=x[i,j]*x[i,j]*(2 if defect=='scale' else 1)
            if defect=='extra':lhs+=x[0,1]
            if defect=='cross':lhs=x[0,0]*x[0,1]
            mdl.addQConstr(lhs<=zz*p)
    mdl.update()
    return mdl



class TestLocation(unittest.TestCase):
    def test_implied_unit_bound(self):
        from mip_sieve import embedded,groups
        with original(self.e,self.f,np.ones((3,4)),91,'implicit') as mdl:
            before=mdl.Fingerprint
            for test in (recognize,embedded.recognize,groups.recognize):
                self.assertIsNotNone(test(mdl))
            mdl.update()
            self.assertEqual(before,mdl.Fingerprint)

    @classmethod
    def setUpClass(cls):
        e=gp.Env(empty=True)
        e.setParam('OutputFlag',0)
        e.setParam('Threads',1)
        e.start()
        cls.e=e
        cls.f=np.array([2.,3.,1.])
        cls.c=np.array([[1.,2.,3.],[4.,5.,6.],[3.,1.,9.]])
        cls.modules=(('location',recognize),)
        cls.addClassCleanup(e.dispose)

    def test_bad_inputs(self):
        for fault in 'capacity bound binary linear max lazy demand link cone reuse repeat scale extra cross milp range'.split():
            with original(self.e,self.f,self.c,198,fault) as m:
                self.assertIsNone(recognize(m),fault)

    def test_native_fallback(self):
        with original(self.e,self.f,self.c,198,'capacity') as m:
            timelimit=m.Params.TimeLimit
            r=run(m,self.modules,self.e,30)
            self.assertEqual((r.selected,r.used,r.status),(None,'native',2))
            self.assertEqual(timelimit,m.Params.TimeLimit)

    def test_bad_recovery(self):
        def bad(m):
            p=recognize(m)
            p.recover=lambda m,s: np.full(m.NumVars,np.nan)
            return p
        with original(self.e,self.f,self.c,198) as m:
            r=run(m,(('bad',bad),),self.e,30)
            self.assertEqual((r.selected,r.used,r.status),('bad','native',2))
            self.assertIn('invalid lifted',r.reason)

    def test_stop(self):
        with original(self.e,self.f,self.c,198) as m:
            self.assertIsNone(run(m,self.modules,self.e,0).used)
            timer=iter((0.,0.,0.,2.,2.,2.))
            r=run(m,self.modules,self.e,1,clock=lambda:next(timer))
            self.assertEqual((r.selected,r.used,r.status),('location',None,9))
            self.assertEqual(m.Status,gp.GRB.LOADED)
            m.Params.NodeLimit=2
            with self.assertRaises(ValueError):
                run(m,self.modules,self.e,30)

    def test_vs_enumeration(self):
        for k,col in enumerate(product((0.,1.,5.),repeat=3)):
            c=self.c.copy()
            c[:,0]=col
            if k==0:c[:]=0.
            def exact(mask):
                active=c[np.array(mask,dtype=bool)]
                return self.f@mask+3.25+sum(0 if 0 in a else 1/sum(1/a) for a in active.T)
            target=min(exact(mask) for mask in product((0,1),repeat=3) if any(mask))
            with original(self.e,self.f,c,k) as m:
                m.Params.MIPGap=1e-8
                route=(('decline',lambda m:None),)+self.modules
                result=run(m,route,self.e,30)
                self.assertEqual((result.used,result.status),('location',2),result)
                self.assertAlmostEqual(result.objective,target,places=6)
                self.assertEqual(m.Status,gp.GRB.LOADED)
                self.assertEqual([x[2] for x in result.probes],[False,True])
