"""Project allocation groups with identical external columns, using no names."""
from dataclasses import dataclass
import numpy as np
import gurobipy as gp


@dataclass(frozen=True)
class Group:
    ids: np.ndarray
    pattern: tuple


@dataclass
class Plan:
    source: gp.Model
    groups: list
    triples: np.ndarray
    links: np.ndarray
    keep: np.ndarray
    costs: np.ndarray

    def compact(self, env):
        m = self.source.copy(env=env)
        try:
            var, rows, qc = m.getVars(), m.getConstrs(), m.getQConstrs()
            ids = np.concatenate([g.ids for g in self.groups])
            m.remove([qc[i] for i in ids])
            m.remove([rows[self.links[i]] for i in ids])
            m.remove([var[i] for i in self.triples[ids][:,[0,2]].ravel()])
            m.update()
            if any(var[j].index != i for i,j in enumerate(self.keep)):
                raise ValueError('invalid column order')
            # Insert the common coefficient in every external row, demand included.
            totals = [m.addVar(ub=1,column=gp.Column(
                      [a for _,a in g.pattern], [rows[i] for i,_ in g.pattern]))
                      for g in self.groups]
            for u,g in zip(totals,self.groups):
                y = self.triples[g.ids,1]
                c = self.costs[g.ids]
                m.addConstr(u <= gp.quicksum(var[i] for i in y))
                if not np.any(c > 0):
                    continue
                base = float(c[c>0].min())
                w = base/c[c>0]
                s = m.addVar(ub=float(w.sum()))
                t = m.addVar(ub=1/float(w.min()),obj=base)
                m.addConstr(s == gp.LinExpr(w.tolist(), [var[i] for i in y[c>0]]))
                r = u
                if np.any(c == 0):
                    r = m.addVar(ub=1)
                    m.addConstr(r + gp.quicksum(var[i] for i in y[c==0]) >= u)
                m.addQConstr(r*r <= s*t)
            m.update()
            if any(u.index != len(self.keep)+i for i,u in enumerate(totals)):
                raise ValueError('invalid total map')
            return m
        except Exception:
            m.dispose()
            raise

    def recover(self, model, small):
        if model is not self.source:
            raise ValueError('wrong source')
        vals = np.asarray(small.getAttr('X'))
        if not np.isfinite(vals).all():
            raise ValueError('invalid solution')
        v = np.empty(model.NumVars)
        v[self.keep] = vals[:len(self.keep)]
        tol = model.Params.FeasibilityTol
        ycols = np.unique(self.triples[:,1])
        if np.any(abs(v[ycols]-np.rint(v[ycols])) > model.Params.IntFeasTol):
            raise ValueError('fractional interface')
        v[ycols] = np.rint(v[ycols])
        for u,g in zip(vals[len(self.keep):],self.groups):
            x,y,z = self.triples[g.ids].T
            c = self.costs[g.ids]
            opened = v[y] == 1
            free = np.flatnonzero(opened & (c == 0))
            w = np.zeros(len(x))
            if free.size:
                w[free[0]] = 1
            elif opened.any():
                w[opened] = 1/c[opened]
                w /= w.sum()
            elif u > tol:
                raise ValueError('positive mass with no opening')
            v[x] = np.clip(u,0.,1.)*w
            v[z] = v[x]**2
        ints = np.asarray(model.getAttr('VType')) != 'C'
        if (not np.isfinite(v).all() or np.any(v < np.asarray(model.getAttr('LB'))-tol)
                or np.any(v > np.asarray(model.getAttr('UB'))+tol)
                or np.any(abs(v[ints]-np.rint(v[ints])) > model.Params.IntFeasTol)):
            raise ValueError('domain')
        d = model.getA() @ v - model.getAttr('RHS')
        sense = np.asarray(model.getAttr('Sense'))
        x,y,z = self.triples.T
        q = v[x]**2 - v[y]*v[z]
        if (not np.isfinite(d).all() or not np.isfinite(q).all() or np.any(q>tol)
                or np.any(d[sense!='>']>tol) or np.any(d[sense!='<'] < -tol)):
            raise ValueError('original row')
        return v


def recognize(model):
    q = model.NumQConstrs
    if (q < 2 or model.ModelSense != 1 or model.NumObj != 1 or model.NumQNZs
            or model.NumSOS or model.NumGenConstrs or model.NumPWLObjVars
            or model.NumScenarios or model.IsMultiObj or any(model.getAttr('Lazy'))):
        return None
    t,lb,ub,c,s,r = [np.asarray(model.getAttr(k)) for k in
                     ('VType','LB','UB','Obj','Sense','RHS')]
    if not np.isin(t,['C','B','I']).all() or not np.isfinite(c).all():
        return None
    triples = np.empty((q,3),int)
    for k,row in enumerate(model.getQConstrs()):
        e = model.getQCRow(row)
        if row.QCSense != '<' or row.QCRHS != 0 or e.size()!=2 or e.getLinExpr().size():
            return None
        a = int(e.getCoeff(0)<0)
        if e.getCoeff(a)!=1 or e.getCoeff(1-a)!=-1:
            return None
        x = e.getVar1(a).index
        y,z = e.getVar1(1-a).index,e.getVar2(1-a).index
        if t[z]=='B':
            y,z = z,y
        if (e.getVar2(a).index!=x or t[y]!='B' or t[z]!='C'
                or t[x]!='C' or lb[z]<0 or x==z):
            return None
        triples[k] = x,y,z
    A = model.getA().tocsr()
    B = A.tocsc()
    degree = np.diff(B.indptr)
    qdegree = np.bincount(triples.ravel(),minlength=len(c))
    x,y,z = triples.T
    valid = ((degree[z]==0) & (qdegree[x]==1) & (qdegree[z]==1)
             & (lb[x]==0) & (ub[x]>=1) & (c[x]==0) & (lb[z]==0)
             & np.isposinf(ub[z]) & (c[z]>=0))
    cone = np.full(len(c),-1)
    cone[x[valid]] = np.flatnonzero(valid)
    links = np.full(q,-1)
    for i in np.flatnonzero((s=='<') & (r==0) & (np.diff(A.indptr)==2)):
        j = A.indptr[i]
        p = j+int(A.data[j]<0)
        h = 2*j+1-p
        k = cone[A.indices[p]]
        if k>=0 and A.data[p]==1 and A.data[h]==-1 and A.indices[h]==y[k]:
            links[k] = i
    # A common unit-demand row certifies u <= 1 even if all other rows
    # containing the assignments are unrelated to the facility problem.
    bounded = np.zeros(len(c),bool)
    for i in np.flatnonzero((s=='=') & (r==1) & (np.diff(A.indptr)>=2)):
        sl = slice(*A.indptr[i:i+2])
        cols = A.indices[sl]
        if np.all(A.data[sl]==1) and np.all(lb[cols]>=0):
            bounded[cols] = True
    by_pattern = {}
    for k in np.flatnonzero((links>=0) & bounded[x]):
        sl = slice(*B.indptr[x[k]:x[k]+2])
        pattern = tuple((int(i),float(a)) for i,a in zip(B.indices[sl],B.data[sl])
                        if i!=links[k])
        by_pattern.setdefault(pattern,[]).append(k)
    groups = []
    keep = np.ones(len(c),bool)
    for pattern,idx in by_pattern.items():
        if len(idx)<2 or len(np.unique(y[idx]))!=len(idx):
            continue
        paid = c[z[idx]]
        paid = paid[paid>0]
        if paid.size and (paid.max()>1e9 or paid.min()<max(1e-6,1e-6*paid.max())):
            continue
        groups.append(Group(np.array(idx),pattern))
        keep[x[idx]] = keep[z[idx]] = False
    if groups:
        return Plan(model,groups,triples,links,np.flatnonzero(keep),c[z])
    return None
