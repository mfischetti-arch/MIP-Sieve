"""Static perspective location. Inputs are updated Gurobi models, no names required.
Adapted from the application implementations, without any optional strengthening.
"""
from dataclasses import dataclass
import numpy as np
import gurobipy as gp


def reduce_costs(cost):
    if cost.ndim!=2 or not (np.isfinite(cost)&(cost>0)).all():
        raise ValueError('strictly positive finite costs required')
    # Scale the reciprocal columns to put coefficients in (0,1].
    best=cost.min(axis=0)
    weights=best/cost
    if not (weights>=1e-10).all():raise ValueError('scaling')
    return best,weights

def build(opening,cost,env):
    # Model builder for this explicit problem only. No optimization here.
    import gurobipy as gp
    n,m=cost.shape
    best,weights=reduce_costs(cost)
    model=gp.Model(env=env)
    y=model.addVars(n,vtype=gp.GRB.BINARY)
    s=model.addVars(m,lb=weights.min(axis=0).tolist(),ub=weights.sum(axis=0).tolist())
    t=model.addVars(m,lb=(1/weights.sum(axis=0)).tolist(),ub=(1/weights.min(axis=0)).tolist())
    model.addConstr(y.sum()>=1)
    for j in range(m):
        model.addConstr(s[j]==gp.quicksum(float(weights[i,j])*y[i] for i in range(n)))
        model.addQConstr(s[j]*t[j]>=1.)
    model.setObjective(gp.quicksum(float(opening[i])*y[i] for i in range(n))+
                       gp.quicksum(float(best[j])*t[j] for j in range(m)))
    model.update()
    return model


@dataclass
class Projection:
    y:np.ndarray
    x:np.ndarray
    z:np.ndarray
    opening:np.ndarray
    cost:np.ndarray
    constant:float

    def lift(self,mask):
        y=np.asarray(mask)
        if y.shape!=self.y.shape or not np.isin(y,[0,1]).all() or not y.any():
            raise ValueError('nonempty binary mask required')
        w=reduce_costs(self.cost)[1]*y[:,None]
        x=w/w.sum(axis=0)
        sol=np.empty(self.y.size+2*x.size)
        sol[self.y]=y
        sol[self.x]=x
        sol[self.z]=x*x
        return sol

    def compact(self,env):
        model=build(self.opening,self.cost,env)
        model.ObjCon=self.constant
        model.update()
        return model

    def recover(self,model,small):
        y=np.array([v.X for v in small.getVars()[:len(self.y)]])
        if not np.isfinite(y).all() or abs(y-np.rint(y)).max()>model.Params.IntFeasTol:
            raise ValueError('nonintegral opening')
        sol=self.lift(np.rint(y))
        x,z=sol[self.x],sol[self.z]
        u=sol[self.y][:,None]
        vio=max(abs(x.sum(axis=0)-1).max(),(x-u).max(),(x*x-z*u).max(),
                -x.min(),-z.min())
        if not np.isfinite(sol).all() or vio>model.Params.FeasibilityTol:
            raise ValueError('infeasible reconstruction')
        return sol


class Nonnegative(Projection):
    def lift(self,mask):
        y=np.asarray(mask)
        if y.shape!=self.y.shape or not np.isin(y,[0,1]).all() or not y.any():
            raise ValueError('nonempty binary mask required')
        free=(self.cost==0)&(y[:,None]==1)
        use=free.any(axis=0)
        x=np.zeros_like(self.cost)
        x[free.argmax(axis=0)[use],np.flatnonzero(use)]=1.
        c=self.cost[:,~use]
        w=y[:,None]/np.where(c>0,c,np.inf)
        x[:,~use]=w/w.sum(axis=0)
        sol=np.empty(self.y.size+2*x.size)
        sol[self.y]=y
        sol[self.x]=x
        sol[self.z]=x*x
        return sol

    def compact(self,env):
        m=gp.Model(env=env)
        y=m.addVars(len(self.y),vtype=gp.GRB.BINARY,obj=self.opening.tolist())
        m.ObjCon=self.constant
        m.addConstr(y.sum()>=1)
        for c in self.cost.T:
            paid=np.flatnonzero(c>0)
            if not len(paid):continue
            free=np.flatnonzero(c==0)
            b=float(c[paid].min())
            a=b/c[paid]
            floor=0. if len(free) else float(a.min())
            s=m.addVar(lb=floor,ub=float(a.sum()))
            t=m.addVar(lb=0. if len(free) else float(1/a.sum()),ub=float(1/a.min()),obj=b)
            m.addConstr(s==gp.LinExpr(a.tolist(),[y[int(i)] for i in paid]))
            if len(free):
                r=m.addVar(ub=1.)
                m.addConstr(r+gp.quicksum(y[int(i)] for i in free)>=1)
                m.addQConstr(r*r<=s*t)
            else:
                m.addQConstr(s*t>=1.)
        m.update()
        return m


def recognize(model):
    """Refuse extra structure, even side constraints involving only openings."""
    q=model.NumQConstrs
    if not q:return None
    n,m=model.NumVars-2*q,model.NumConstrs-q
    if n<2 or m<1 or n*m!=q:return None
    if (model.ModelSense!=1 or model.NumObj!=1 or model.NumQNZs or model.NumSOS
        or model.NumGenConstrs or model.NumPWLObjVars or model.NumScenarios
        or model.IsMultiObj or any(model.getAttr('Lazy'))):return None
    t,lb,ub,c,s,r=[np.asarray(model.getAttr(k)) for k in ('VType','LB','UB','Obj','Sense','RHS')]
    if np.any(lb!=0) or not np.isfinite(c).all():return None
    Y=(t=='B')&(ub==1)
    if Y.sum()!=n:return None
    y=np.flatnonzero(Y)
    demand=np.flatnonzero((s=='=')&(r==1))
    links=np.flatnonzero((s=='<')&(r==0))
    if (len(demand),len(links))!=(m,q):return None
    A=model.getA().tocsr()
    D,L=A[demand],A[links]
    if (np.any(np.diff(D.indptr)!=n) or np.any(D.data!=1) or
        np.any(np.diff(L.indptr)!=2) or not np.isin(L.data,[1.,-1.]).all()):return None
    # Classify by demand incidence. An assignment may lack an explicit
    # unit upper bound, since the nonnegative demand row implies it.
    X=np.zeros(len(t),dtype=bool)
    X[D.indices]=True
    Z=~(X|Y)
    if (np.any(X&Y) or not np.all((t[X]=='C')&(ub[X]>=1)&(c[X]==0))
            or not np.all((t[Z]=='C')&np.isposinf(ub[Z])&(c[Z]>=0))):
        return None
    xi=np.flatnonzero(X)
    if not np.array_equal(np.sort(D.indices),xi):return None
    col=L.indices.reshape(-1,2)
    first=L.data[::2]==1
    if np.any(L.data[1::2]!=-L.data[::2]):return None
    u=np.where(first,col[:,0],col[:,1])
    v=np.where(first,col[:,1],col[:,0])
    if not Y[v].all() or not np.array_equal(np.sort(u),xi):return None
    facility=np.full(len(c),-1)
    client=facility.copy()
    facility[u]=np.searchsorted(y,v)
    client[D.indices]=np.repeat(np.arange(m),n)
    if np.unique(facility[xi]*m+client[xi]).size!=q:return None
    x=np.empty((n,m),int)
    x[facility[xi],client[xi]]=xi
    partner=np.full(len(c),-1)
    for row in model.getQConstrs():
        if row.QCSense!='<' or row.QCRHS!=0:return None
        expr=model.getQCRow(row)
        if expr.size()!=2 or expr.getLinExpr().size():return None
        a=int(expr.getCoeff(0)<0)
        if expr.getCoeff(a)!=1 or expr.getCoeff(1-a)!=-1:return None
        i=expr.getVar1(a).index
        if expr.getVar2(a).index!=i or not X[i] or partner[i]!=-1:return None
        j,k=expr.getVar1(1-a).index,expr.getVar2(1-a).index
        if Y[k]:j,k=k,j
        if j!=y[facility[i]] or not Z[k] or partner[k]!=-1:return None
        partner[i]=k
        partner[k]=i
    z=partner[x]
    if (z<0).any():return None
    cost=c[z]
    if np.any(cost==0):
        positive=cost[cost>0]
        if positive.size and (positive.min()<1e-6 or positive.max()>1e9):return None
        scale=np.where(cost>0,cost,np.inf).min(axis=0)
        if np.any(scale<1e-6*cost.max(axis=0)):return None
        return Nonnegative(y,x,z,c[y],cost,model.ObjCon)
    if cost.min()<1e-6 or cost.max()>1e9 or np.any(cost.min(axis=0)/cost.max(axis=0)<1e-6):
        return None
    return Projection(y,x,z,c[y],cost,model.ObjCon)
