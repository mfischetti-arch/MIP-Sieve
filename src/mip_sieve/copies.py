"""Substitution of copied and fixed variables, a step before the location tests. No names, no optimization.

A row a v + b w = 0 with v continuous gives v = -(b/a) w. The bounds of v pass to w, the row disappears and w
takes the place of v everywhere. A variable with equal bounds is replaced by its value. If v and w are both
continuous either one can go, otherwise the integer one stays. The step is repeated until nothing changes.
"""
from dataclasses import dataclass
import numpy as np
import gurobipy as gp
import scipy.sparse as sp


@dataclass
class Copies:
    """x = factor * z[column] + value, where z is a point of the reduced model."""
    model: gp.Model
    column: np.ndarray
    factor: np.ndarray
    value: np.ndarray

    def expand(self, z):
        return self.factor * np.asarray(z, dtype=np.float64)[self.column] + self.value


def once(model, env):
    """One pass. None if there is nothing to substitute or the model has parts we do not handle."""
    if (model.NumObj != 1 or model.NumQNZs or model.NumSOS or model.NumGenConstrs or model.NumPWLObjVars
            or model.NumScenarios or model.IsMultiObj):
        return None
    t, lb, ub, c, s, r = [np.asarray(model.getAttr(k)) for k in ('VType', 'LB', 'UB', 'Obj', 'Sense', 'RHS')]
    fixed = lb == ub
    A = model.getA().tocsr()
    A.eliminate_zeros()
    rows = np.flatnonzero((s == '=') & (r == 0) & (np.diff(A.indptr) == 2))
    if not rows.size and not fixed.any():
        return None
    if not np.isin(t, ['C', 'B', 'I']).all() or any(model.getAttr('Lazy')):
        return None
    n = len(t)
    lb, ub = lb.copy(), ub.copy()
    up, used = {}, []                                       # v -> (parent, k) with v = k parent

    def root(v):
        k = 1.0
        while v in up:
            v, a = up[v]
            k *= a
        return v, k

    start = A.indptr[rows]
    pairs = zip(rows.tolist(), A.indices[start].tolist(), A.data[start].tolist(),
                A.indices[start + 1].tolist(), A.data[start + 1].tolist())
    whole = (t != 'C').tolist()
    still = fixed.tolist()
    for i, v, a, w, b in pairs:
        if still[v] or still[w]:
            continue
        (v, p), (w, q) = root(v), root(w)
        a, b = a * p, b * q
        if v == w:                                          # a cycle of copies
            if a + b:
                return None
            used.append(i)
            continue
        if whole[v]:
            v, a, w, b = w, b, v, a
        if whole[v]:
            continue
        k = -b / a                                          # v = k w
        lo, hi = lb[v] / k, ub[v] / k
        if k < 0:
            lo, hi = hi, lo
        lb[w], ub[w] = max(lb[w], lo), min(ub[w], hi)
        up[v] = w, k
        used.append(i)
    if not used and not fixed.any():
        return None
    factor, value, target = np.ones(n), np.zeros(n), np.arange(n)
    for v in up:
        target[v], factor[v] = root(v)
    factor[fixed], value[fixed] = 0.0, lb[fixed]
    keep = ~fixed
    keep[list(up)] = False
    if not keep.any():
        return None
    place = np.cumsum(keep) - 1
    column = np.where(fixed, 0, place[target])
    T = sp.csr_matrix((factor[~fixed], (np.flatnonzero(~fixed), column[~fixed])), shape=(n, int(keep.sum())))
    stay = np.ones(A.shape[0], dtype=bool)
    stay[used] = False
    B, rhs = (A[stay] @ T).tocsr(), r[stay] - A[stay] @ value
    B.eliminate_zeros()
    full = np.diff(B.indptr) > 0
    d, sn = rhs[~full], s[stay][~full]
    if np.any(d[sn != '>'] < 0) or np.any(d[sn != '<'] > 0):    # 0 <= d, 0 >= d or 0 = d fails: leave it to the solver
        return None
    m = gp.Model(env=env)
    m.ModelSense = model.ModelSense
    x = m.addMVar(int(keep.sum()), lb=lb[keep], ub=ub[keep], obj=T.T @ c, vtype=t[keep])
    m.ObjCon = float(model.ObjCon + c @ value)
    if full.any():
        m.addMConstr(B[full], x, s[stay][full], rhs[full])
    x = x.tolist()
    col, f, g = column.tolist(), factor.tolist(), value.tolist()
    for row in model.getQConstrs():
        e = model.getQCRow(row)
        quad, lin = gp.QuadExpr(), e.getLinExpr()
        for h in range(e.size()):
            a, i, j = e.getCoeff(h), e.getVar1(h).index, e.getVar2(h).index
            if f[i] and f[j]:
                quad.addTerms(a * f[i] * f[j], x[col[i]], x[col[j]])
            if g[j] and f[i]:
                quad.addTerms(a * f[i] * g[j], x[col[i]])
            if g[i] and f[j]:
                quad.addTerms(a * f[j] * g[i], x[col[j]])
            if g[i] and g[j]:
                quad.addConstant(a * g[i] * g[j])
        quad.addConstant(lin.getConstant())
        for h in range(lin.size()):
            a, i = lin.getCoeff(h), lin.getVar(h).index
            if f[i]:
                quad.addTerms(a * f[i], x[col[i]])
            quad.addConstant(a * g[i])
        m.addQConstr(quad, row.QCSense, row.QCRHS)
    m.update()
    return Copies(m, column, factor, value)


def substitute(model, env):
    """All the passes. None if the model does not change."""
    out = once(model, env)
    while out is not None:
        more = once(out.model, env)
        if more is None:
            return out
        out.model.dispose()
        out = Copies(more.model, more.column[out.column], out.factor * more.factor[out.column],
                     out.factor * more.value[out.column] + out.value)
    return None
