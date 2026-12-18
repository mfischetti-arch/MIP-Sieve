"""Check both packing formulations and the common application runner."""
import unittest
from itertools import product
from unittest.mock import patch
import gurobipy as gp
import numpy as np
from scipy.sparse import csr_matrix
from mip_sieve import location,counts,packing
from mip_sieve.application import run


def natural(weights,cap,k,price=7):
    n=len(weights)
    m=k*(n+1)
    A=np.zeros((n+k,m))
    for i,w in enumerate(weights):
        j=np.arange(k)
        A[i,i*k+j]=1
        A[n+j,i*k+j]=w
    A[n:,n*k:]=-cap*np.eye(k)
    return [A,np.array(["="]*n+["<"]*k),np.r_[np.ones(n),np.zeros(k)],
            np.r_[np.zeros(n*k),np.full(k,price)],np.zeros(m),np.ones(m),np.full(m,"B")]


def build(weights,capacity,k,modes):
    a,s,b,c,l,u,t=natural(weights,capacity,k)
    n=len(weights)
    x=np.arange(n*k).reshape(n,k)
    z=np.arange(n*k,n*k+k)
    extra=[]
    senses=[]
    def add(terms,sense="<"):
        row=np.zeros(len(c))
        for j,w in terms:
            row[j]=w
        extra.append(row)
        senses.append(sense)
    for j in range(1,k):
        if "open" in modes:
            add([(z[j-1],-1),(z[j],1)])
        if "cycle" in modes:
            add([(z[j-1],1),(z[j],-1)])
        for mode,score in (("load",weights),("units",[1]*n)):
            if mode in modes:
                add([(x[i,h],v*score[i]*j) for i in range(n) for h,v in ((j,1),(j-1,-1))])
        for i in range(n):
            if "first" in modes:
                add([(x[i,j],1)]+[(x[h,j-1],-1) for h in range(i)])
            if j>i:
                if "bound" in modes:
                    u[x[i,j]]=0
                if "zero" in modes:
                    add([(x[i,j],1)],"=")
    if "link" in modes:
        for i,j in product(range(n),range(k)):
            add([(x[i,j],1),(z[j],-1)])
    if extra:
        a=np.vstack([a,*extra])
        s=np.r_[s,senses]
        b=np.r_[b,np.zeros(len(extra))]
    return [a,s,b,c,l,u,t]


def args(data):
    return (csr_matrix(data[0]),*data[1:])


MODULES=(('location',location.recognize),('packing',packing.recognize),('counts',counts.recognize))
MODES=((),('open','load','link'),('open','first','bound','link'))


def instance(e,weights,cap,k,modes,seed):
    a,s,b,c,l,u,t=args(build(weights,cap,k,modes))
    rng=np.random.default_rng(seed)
    perm=rng.permutation(len(c))
    rows=rng.permutation(len(b))
    m=gp.Model(env=e)
    x=m.addMVar(len(c),vtype='B',obj=c[perm],ub=u[perm])
    m.addMConstr(a[rows,:][:,perm],x,s[rows],b[rows])
    m.update()
    return m


class TestPacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e=gp.Env(empty=True)
        e.setParam('OutputFlag',0)
        e.setParam('Threads',1)
        e.start()
        cls.e=e
        cls.addClassCleanup(e.dispose)

    def test_direct_and_flow(self):
        for mode,seed in product(MODES,range(3)):
            with instance(self.e,[1,3,2,2],5,3,mode,seed) as m:
                fp=m.Fingerprint
                r=run(m,MODULES,self.e,30)
                self.assertEqual((r.selected,r.used,r.status,r.objective),('packing','packing-direct',2,14.),r)
                self.assertEqual(m.Fingerprint,fp)
                with patch.object(packing.Packing,'prove',return_value=None):
                    r=run(m,MODULES,self.e,30)
                    self.assertEqual((r.selected,r.used,r.status,r.objective),('packing','packing',2,14.),r)
                    self.assertEqual(m.Fingerprint,fp)
                a=run(m,(),self.e,30)
                self.assertEqual((a.status,a.objective),(2,14.))

    def test_volume_guard(self):
        # Test a tight volume bound, then one that cannot be attained.
        for mode in MODES:
            with instance(self.e,[4,4,1,1,1,1],6,4,mode,1) as m:
                p=packing.recognize(m)
                self.assertTrue(p.saturated)
                with self.assertRaises(ValueError):
                    p.verify_optimum(21)
                r=run(m,MODULES,self.e,30)
                self.assertEqual((r.status,r.objective),(2,14.),r)
            with instance(self.e,[6,6,6,1,1,2],11,4,mode,2) as m:
                r=run(m,MODULES,self.e,30)
                self.assertEqual((r.status,r.bound,r.objective),(None,14,21.),r)

    def test_restricted_cover(self):
        for seed in range(5):
            with instance(self.e,[1,3,6,2,2,6,4,3,3],10,5,(),seed) as m:
                before=m.Fingerprint
                r=run(m,MODULES,self.e,30)
                self.assertEqual((r.used,r.status,r.objective,r.bound),('packing-triples',2,21.,21.))
                self.assertEqual((m.Fingerprint,m.Status),(before,gp.GRB.LOADED))
        # Every item occurs in a triple, but no triple partition exists.
        with instance(self.e,[1,1,1,2,3,3,5,7,7],10,5,(),9) as m:
            p=packing.recognize(m)
            self.assertTrue(packing.exact_triples(p.weights,10,float('inf')))
            self.assertIsNone(packing.triple_proof(m,p.weights,10,p.fields[0],p.fields[2],float('inf')))
            r=run(m,MODULES,self.e,30)
            self.assertNotEqual(r.used,'packing-triples')
            self.assertEqual((r.status,r.objective),(2,21.))
        self.assertIsNone(packing.exact_triples([1]*60,3,float('inf')))
        self.assertIsNone(packing.exact_triples([1]*6,3,0))

    def test_size_refusals(self):
        for reason in ('too_many_visits','too_many_arcs'):
            with instance(self.e,[1,3,2,2],5,3,(),1) as m:
                with patch.object(packing.Packing,'prove',return_value=None), \
                        patch.object(packing,reason,return_value=True):
                    r=run(m,MODULES,self.e,30)
                    self.assertEqual((r.selected,r.used,r.status,r.objective),('packing','native',2,14.))
                    self.assertIn('budget',r.reason)

    def test_timeout_reserve(self):
        for mode,seed in product(MODES,range(3)):
            with instance(self.e,[6,6,6,1,1,2],11,4,mode,seed) as m:
                p=packing.recognize(m)
                self.assertIsNone(p.prove(m,5))
                z,v,b,bad=p.timeout_reserve(None,24.)
                self.assertEqual((z,b,bad),(21.,14.,True))
                self.assertEqual(m.NumStart,0)
                self.assertEqual(m.Status,gp.GRB.LOADED)
                self.assertIsNone(p.timeout_reserve(21.,14.))
                self.assertIsNone(p.timeout_reserve(14.,14.))
                self.assertEqual(p.timeout_reserve(28.,14.)[0],21.)
                v[:]=0
                self.assertIsNotNone(p.timeout_reserve(None,None))
                p.reserve[1][:]=0
                self.assertIsNone(p.timeout_reserve(None,None))
                p.prepare_reserve(0.)
                self.assertIsNone(p.reserve)
        with instance(self.e,[6,6,6,1,1,2],11,2,(),4) as m:
            p=packing.recognize(m)
            p.prepare_reserve(float('inf'))
            self.assertIsNone(p.reserve)

    def test_timeout_in_runner(self):
        for fallback in (False,True):
            with instance(self.e,[6,6,6,1,1,2],11,4,(),1) as m:
                # Exhaust the simulated budget on entry to either optimization.
                times=iter([0.]*7)
                def stop():
                    return next(times,2.)
                with patch.object(packing,'too_many_visits',return_value=fallback):
                    r=run(m,(('packing',packing.recognize),),self.e,1,clock=stop)
                self.assertEqual((r.status,r.objective,r.bound),(9,21.,14.),r)
                self.assertTrue(r.reserve_used)
                self.assertFalse(r.reserve_bound_conflict)
                self.assertEqual(m.NumStart,0)
                self.assertEqual(m.Status,gp.GRB.LOADED)
                self.assertIn('transition' if fallback else 'construction',r.reason)
        with instance(self.e,[1,3,2,2],5,3,(),1) as m:
            r=run(m,MODULES,self.e,30)
            self.assertFalse(r.reserve_used)
            self.assertEqual(r.status,2)

    def test_solver_timeout_responses(self):
        # Inject solver answers without relying on machine-dependent deadlines.
        class Reply:
            Status=gp.GRB.LOADED
            def __init__(self,m,point,bound):
                from types import SimpleNamespace
                self.m=m
                self.Params=SimpleNamespace(TimeLimit=m.Params.TimeLimit)
                for key in ('LazyConstraints','WorkLimit','NodeLimit','SolutionLimit','IterationLimit',
                            'Cutoff','PoolSearchMode','BestObjStop','BestBdStop'):
                    setattr(self.Params,key,getattr(m.Params,key))
                self.X=point
                self.SolCount=int(point is not None)
                self.ObjVal=14.
                self.ObjBound=bound
            def __getattr__(self,key):
                return getattr(self.m,key)
            def getAttr(self,key):
                return self.X if key=='X' else self.m.getAttr(key)
            def optimize(self):
                self.Status=gp.GRB.TIME_LIMIT
            def setParam(self,key,value):
                setattr(self.Params,key,value)
            def __enter__(self):
                return self
            def __exit__(self,*args):
                pass
        for mode,native,incumbent,bad in product(MODES,(False,True),(False,True),(False,True)):
            with self.subTest(mode=mode,native=native,incumbent=incumbent,bad=bad), \
                    instance(self.e,[4,4,1,1],6,3,mode,1) as m:
                p=packing.recognize(m)
                p.prepare_reserve(float('inf'))
                val,v=p.reserve
                self.assertEqual(val,14.)
                saved=m.Params.TimeLimit
                reply=Reply(m,v if incumbent else None,15. if bad else 7.)
                with patch.object(p,'prove',return_value=None), \
                     patch.object(p,'compact',side_effect=ValueError('forced') if native else None,
                                  return_value=reply),patch.object(p,'recover',return_value=v):
                    out=run(reply if native else m,(('packing',lambda _:p),),self.e,30)
                self.assertEqual((out.status,out.objective),(gp.GRB.TIME_LIMIT,14.))
                self.assertEqual(out.used,'native' if native else 'packing')
                self.assertEqual(out.reserve_used,not incumbent)
                self.assertEqual(out.reserve_bound_conflict,bad)
                self.assertEqual(out.bound,14. if bad else 7.)
                self.assertTrue(np.array_equal(out.point,v))
                self.assertEqual(m.Params.TimeLimit,saved)
                if native:
                    self.assertEqual(reply.Params.TimeLimit,saved)

    def test_reject(self):
        for mode in MODES:
            with instance(self.e,[2,3,2,3],5,3,mode,0) as m:
                m.addConstr(m.getVars()[0]>=1)
                m.update()
                self.assertIsNone(packing.recognize(m))
        with instance(self.e,[2,3,2,3],5,3,('open','cycle'),1) as m:
            self.assertIsNone(packing.recognize(m))
