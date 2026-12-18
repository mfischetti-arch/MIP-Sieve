"""Project private quadratic allocation blocks in an updated static model.

The source is immutable between recognition and recovery. No variable names,
generator labels or optimization calls are used for recognition.
"""
from dataclasses import dataclass
import gurobipy as gp
import numpy as np


@dataclass(frozen=True)
class Customer:
    demand: int
    links: np.ndarray
    cones: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    costs: np.ndarray


@dataclass
class Partial:
    source: gp.Model
    blocks: list
    triples: np.ndarray
    keep: np.ndarray

    def compact(self, env):
        m = self.source.copy(env=env)
        try:
            var, rows, qc = m.getVars(), m.getConstrs(), m.getQConstrs()
            m.remove([qc[i] for b in self.blocks for i in b.cones])
            m.remove([rows[b.demand] for b in self.blocks])
            m.remove([rows[i] for b in self.blocks for i in b.links])
            m.remove([var[i] for b in self.blocks for cols in (b.x, b.z) for i in cols])
            m.update()
            if any(var[j].index != i for i, j in enumerate(self.keep)):
                raise ValueError('column map changed')
            seen = set()
            for block in self.blocks:
                c, y = block.costs, block.y
                key = tuple(sorted(y))
                if key not in seen:
                    m.addConstr(gp.quicksum(var[i] for i in key) >= 1)
                    seen.add(key)
                paid, free = y[c > 0], y[c == 0]
                if not paid.size:
                    continue
                base = float(c[c > 0].min())
                a = base / c[c > 0]
                lo, hi = float(a.min()), float(a.sum())
                s = m.addVar(lb=0 if free.size else lo, ub=hi)
                t = m.addVar(lb=0 if free.size else 1/hi, ub=1/lo, obj=base)
                m.addConstr(s == gp.LinExpr(a.tolist(), [var[i] for i in paid]))
                if free.size:
                    r = m.addVar(ub=1)
                    m.addConstr(r + gp.quicksum(var[i] for i in free) >= 1)
                    m.addQConstr(r*r <= s*t)
                else:
                    m.addQConstr(s*t >= 1)
            m.update()
            return m
        except Exception:
            m.dispose()
            raise

    def recover(self, model, small):
        if model is not self.source:
            raise ValueError('wrong source')
        v = np.empty(model.NumVars)
        v[self.keep] = small.getAttr('X')[:len(self.keep)]
        y = np.unique(np.concatenate([b.y for b in self.blocks]))
        if np.any(abs(v[y]-np.rint(v[y])) > model.Params.IntFeasTol):
            raise ValueError('fractional interface')
        v[y] = np.rint(v[y])
        for b in self.blocks:
            opened = v[b.y] == 1
            if not opened.any():
                raise ValueError('unserved neighborhood')
            free = np.flatnonzero(opened & (b.costs == 0))
            w = np.zeros(len(b.x))
            if free.size:
                w[free[0]] = 1
            else:
                w[opened] = 1 / b.costs[opened]
                w /= w.sum()
            v[b.x], v[b.z] = w, w*w
        # Rounding an opening may also affect a retained side constraint.
        tol = model.Params.FeasibilityTol
        ints = np.asarray(model.getAttr('VType')) != 'C'
        if (not np.isfinite(v).all() or np.any(v < np.asarray(model.getAttr('LB'))-tol)
                or np.any(v > np.asarray(model.getAttr('UB'))+tol)
                or np.any(abs(v[ints]-np.rint(v[ints])) > model.Params.IntFeasTol)):
            raise ValueError('original domain')
        d = model.getA() @ v - model.getAttr('RHS')
        sense = np.asarray(model.getAttr('Sense'))
        if (not np.isfinite(d).all() or np.any(d[sense != '>'] > tol)
                or np.any(d[sense != '<'] < -tol)):
            raise ValueError('original linear row')
        x, y, z = self.triples.T
        residual = v[x]**2 - v[y]*v[z]
        if not np.isfinite(residual).all() or np.any(residual > tol):
            raise ValueError('original cone')
        return v


def recognize(model):
    q = model.NumQConstrs
    if (q < 2 or model.ModelSense != 1 or model.NumObj != 1 or model.NumQNZs
            or model.NumSOS or model.NumGenConstrs or model.NumPWLObjVars
            or model.NumScenarios or model.IsMultiObj or any(model.getAttr('Lazy'))):
        return None
    t, lb, ub, c, sense, rhs = [np.asarray(model.getAttr(k)) for k in
                               ('VType','LB','UB','Obj','Sense','RHS')]
    if not np.isin(t, ['C','B','I']).all() or not np.isfinite(c).all():
        return None
    triples = np.empty((q,3), dtype=int)
    for k, row in enumerate(model.getQConstrs()):
        e = model.getQCRow(row)
        if row.QCSense != '<' or row.QCRHS != 0 or e.size() != 2 or e.getLinExpr().size():
            return None
        a = int(e.getCoeff(0) < 0)
        if e.getCoeff(a) != 1 or e.getCoeff(1-a) != -1:
            return None
        x = e.getVar1(a).index
        y, z = e.getVar1(1-a).index, e.getVar2(1-a).index
        if t[z] == 'B':
            y, z = z, y
        if (e.getVar2(a).index != x or t[y] != 'B' or t[z] != 'C'
                or t[x] != 'C' or lb[z] < 0 or x == z):
            return None
        triples[k] = x,y,z
    A = model.getA().tocsr()
    degree = np.bincount(A.indices, minlength=len(c))
    qdegree = np.bincount(triples.ravel(), minlength=len(c))
    x,y,z = triples.T
    private = ((degree[x] == 2) & (degree[z] == 0) & (qdegree[x] == 1)
               & (qdegree[z] == 1) & (lb[x] == 0) & (ub[x] >= 1)
               & (c[x] == 0) & (lb[z] == 0) & np.isposinf(ub[z]) & (c[z] >= 0))
    cone = np.full(len(c), -1)
    cone[x[private]] = np.flatnonzero(private)
    links = np.full(len(c), -1)
    for i in np.flatnonzero((sense == '<') & (rhs == 0) & (np.diff(A.indptr) == 2)):
        j = A.indptr[i]
        p = j + int(A.data[j] < 0)
        r = 2*j + 1 - p
        u = A.indices[p]
        if (A.data[p] == 1 and A.data[r] == -1 and cone[u] >= 0
                and A.indices[r] == y[cone[u]]):
            links[u] = i
    blocks = []
    keep = np.ones(len(c), dtype=bool)
    for i in np.flatnonzero((sense == '=') & (rhs == 1) & (np.diff(A.indptr) >= 2)):
        sl = slice(*A.indptr[i:i+2])
        u = A.indices[sl]
        if np.any(links[u] < 0) or np.any(A.data[sl] != 1):
            continue
        k = cone[u]
        if len(np.unique(y[k])) != len(k):
            continue
        costs = c[z[k]]
        paid = costs[costs > 0]
        if paid.size and (paid.max() > 1e9 or paid.min() < max(1e-6, 1e-6*paid.max())):
            continue
        blocks.append(Customer(i, links[u], k, u.copy(), y[k], z[k], costs))
        keep[u] = keep[z[k]] = False
    if blocks:
        return Partial(model, blocks, triples, np.flatnonzero(keep))
    return None
