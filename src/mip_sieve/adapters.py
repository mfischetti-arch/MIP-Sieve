"""Binary API. Import only the backend requested by the caller."""
from time import monotonic
from mip_sieve.sieve import Answer


def highs(m,seconds):
    start=monotonic()
    import numpy as np
    from scipy.optimize import Bounds,LinearConstraint,milp
    from scipy.sparse import coo_matrix
    n=len(m.cost)
    I,J,V=[],[],[]
    for i,(terms,b) in enumerate(m.rows):
        for j,a in terms:
            I.append(i)
            J.append(j)
            V.append(a)
    A=coo_matrix((V,(I,J)),shape=(len(m.rows),n)).tocsc()
    rows=LinearConstraint(A,-np.inf,[b for _,b in m.rows]) if m.rows else None
    sign=-1 if m.maximize else 1
    left=seconds-(monotonic()-start)
    if left<=0:
        return Answer('limit')
    r=milp(sign*np.asarray(m.cost,dtype=float),integrality=1,bounds=Bounds(0,1),
           constraints=rows,options={'time_limit':left,'mip_rel_gap':0.0})
    if r.status in (0,1) and r.x is not None and r.fun is not None:
        return Answer('optimal' if r.status==0 else 'feasible',tuple(r.x),sign*r.fun+m.offset)
    return Answer({1:'limit',2:'infeasible'}.get(r.status,'unverified'))


def gurobi(m,seconds):
    start=monotonic()
    import gurobipy as gp
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag',0)
        env.start()
        with gp.Model(env=env) as w:
            x=w.addVars(len(m.cost),vtype='B',obj=list(m.cost))
            w.ObjCon=m.offset
            w.ModelSense=-1 if m.maximize else 1
            for terms,b in m.rows:
                w.addConstr(gp.quicksum(a*x[j] for j,a in terms)<=b)
            w.Params.Threads=1
            w.Params.MIPGap=w.Params.MIPGapAbs=0
            left=seconds-(monotonic()-start)
            if left<=0:
                return Answer('limit')
            w.Params.TimeLimit=left
            w.optimize()
            if w.Status in (gp.GRB.OPTIMAL,gp.GRB.TIME_LIMIT) and w.SolCount:
                return Answer('optimal' if w.Status==gp.GRB.OPTIMAL else 'feasible',
                              tuple(x[j].X for j in range(len(x))),w.ObjVal)
            return Answer({gp.GRB.INFEASIBLE:'infeasible',
                           gp.GRB.TIME_LIMIT:'limit'}.get(w.Status,'unverified'))
