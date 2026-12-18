"""S2 module. Append ('tls', recognize) to portfolio.BASE.

Input: updated Gurobi minimization model, as for application.run. Only
unscaled rotated cones x^2 <= U V, with nonnegative factors,
free x and free remaining variables. Nonnegativity and menu limits on the
integer switches must be explicit rows. No names or external metadata.
"""
from fractions import Fraction as F
import math
import gurobipy as gp
import numpy as np
from mip_sieve.tls303 import Input, Plan, require


def _read(model):
    # Reconstruct the three equivalent CBF expressions for each rotated
    # cone. Use the actual binary64 coefficients as exact rationals.
    m = Input.__new__(Input)
    m.n = model.NumVars
    typ = model.getAttr('VType')
    require(set(typ) <= {'C', 'I'})
    m.I = {j for j, t in enumerate(typ) if t == 'I'}
    m.obj = {j: F(a) for j, a in enumerate(model.getAttr('Obj')) if a}
    lb, ub = model.getAttr('LB'), model.getAttr('UB')
    require(all(b == math.inf for b in ub))
    require(all(b in (-math.inf, 0.) for b in lb))
    require(not any(model.getAttr('Lazy')))
    m.q, m.A, m.b, m.dom = [], [], [], []
    factors = set()
    for q in model.getQConstrs():
        require(q.QCSense == '<' and q.QCRHS == 0)
        expr = model.getQCRow(q)
        lin = expr.getLinExpr()
        require(lin.size() == 0 and lin.getConstant() == 0 and expr.size() == 2)
        i = 0 if expr.getCoeff(0) == 1 else 1
        require(expr.getCoeff(i) == 1 and expr.getCoeff(1-i) == -1)
        x = expr.getVar1(i).index
        u, v = expr.getVar1(1-i).index, expr.getVar2(1-i).index
        require(x == expr.getVar2(i).index and len({u,v,x}) == 3)
        require(typ[x] == 'C')
        require(lb[x] == -math.inf and lb[u] == lb[v] == 0)
        factors.update((u,v))
        m.q.append(len(m.dom))
        m.dom.extend(('Q',)*3)
        m.A.extend(({u:1,v:1}, {u:1,v:-1}, {x:2}))
        m.b.extend((F(0),)*3)
    require(factors == {j for j, b in enumerate(lb) if b == 0})
    A = model.getA().tocsr()
    require(A.has_canonical_format)
    for i, (s, rhs) in enumerate(zip(model.getAttr('Sense'), model.getAttr('RHS'))):
        require(abs(rhs) <= 10**9)
        m.b.append(F(-rhs))
        m.dom.append({'<':'L-', '>':'L+', '=':'L='}[s])
        m.A.append({int(A.indices[k]): F(float(A.data[k]))
                    for k in range(A.indptr[i], A.indptr[i+1])})
    return m


class Transport:
    def __init__(self, m):
        self.plan = p = Plan(m)
        # Exact subtraction of the constant term in the demand row.
        require(all(F(float(d)) == d and d >= 1 for d in p.rhs.values()))
        # Certify in advance that the affine part of lift() is triangular
        # in input order. No arbitrary continuous choices in postsolve.
        unknown = set(range(m.n)) - p.drop - m.I - set(p.menus)
        for t, row in zip(m.dom, m.A):
            if t == 'L=':
                cols = unknown.intersection(row)
                if len(cols) == 1:
                    unknown.difference_update(cols)
        require(not unknown)
        self.kept = tuple(j for j in range(m.n) if j not in p.drop)

    def compact(self, env):
        p, w = self.plan, gp.Model(env=env)
        m = p.m
        try:
            cols = {j:w.addVar(lb=0 if j in p.menus else -gp.GRB.INFINITY,
                               vtype='I' if j in m.I else 'C',
                               obj=float(m.obj.get(j,0))) for j in self.kept}
            for row, t, rhs in p.linear():
                for j in row:
                    if j not in cols:
                        require(j >= m.n)
                        cols[j] = w.addVar(lb=0)
                expr = gp.LinExpr([float(a) for a in row.values()], [cols[j] for j in row])
                w.addLConstr(expr, {'L+':'>', 'L-':'<', 'L=':'='}[t], float(rhs))
            w.update()
            return w
        except BaseException:
            w.dispose()
            raise

    def recover(self, model, small):
        vals = dict(zip(self.kept, small.getAttr('X')))
        z = self.plan.lift(vals)  # checks every original row, integrality and cone
        require(all(z[j] >= 0 for j in self.plan.menus))
        vec = np.asarray(z, dtype=float)
        require(np.isfinite(vec).all())
        require(abs(float(self.plan.m.verify(z))-small.ObjVal) <= 1e-6)
        # Check the returned floating point vector too, after conversion.
        m = self.plan.m
        tol = F(model.Params.FeasibilityTol)
        v = list(map(F,map(float,vec)))
        require(all(z[j] == v[j] for j in m.I | self.plan.drop | set(self.plan.menus)))
        for t, b, row in zip(m.dom, m.b, m.A):
            if t == 'Q':
                continue  # all cone entries are identical to the exact lift
            residual = b + sum(a*v[j] for j,a in row.items())
            require((t == 'L-' or residual >= -tol) and (t == 'L+' or residual <= tol))
        return vec


def recognize(model):
    if (not model.NumQConstrs or not model.NumIntVars or model.NumBinVars
            or model.NumQCNZs != 2*model.NumQConstrs or model.NumQNZs
            or model.ModelSense != 1 or model.ObjCon != 0 or model.NumObj != 1
            or model.NumSOS or model.NumGenConstrs or model.NumPWLObjVars
            or model.NumScenarios or model.IsMultiObj or model.NumQConstrs > 4096
            or model.NumVars + model.NumConstrs > 50000 or model.DNumNZs > 250000):
        return None
    try:
        return Transport(_read(model))
    except (ValueError, ArithmeticError):
        return None
