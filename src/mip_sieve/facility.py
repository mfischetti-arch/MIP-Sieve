"""Formulations of quadratic facility location after recognition, and an independent check of a point.

build_persp_nolink      the Drop formulation: allocations kept, links x_ij <= y_i of positive-cost pairs removed
build_location_compact  the Project formulation for a plan of location.recognize
build_groups_compact    the Project formulation for a plan of groups.recognize
recognize_quad_obj      the same problem with a separable quadratic objective in place of the cones
verify_original_model   largest violation of rows, cones, bounds and integrality, and cost, in the model as written

With tangents_k > 0 the two Project formulations get static cuts b t >= 2 l u - sum_i h_i(l) y_i, valid for every
l >= 0, where h_i(l) = l^2/c_i if c_i >= l and 2 l - c_i otherwise.
"""
from dataclasses import dataclass
import math
import numpy as np
import gurobipy as gp


def tangent_h(c_arr, lam):
    """Exact h_i(lam) for c_i >= 0, lam >= 0."""
    c = np.asarray(c_arr, dtype=np.float64)
    out = np.empty_like(c)
    ge = c >= lam
    # When lam == 0, h_i(0) = 0 for all c_i >= 0.
    if lam <= 0.0:
        out.fill(0.0)
        return out
    out[ge] = (lam * lam) / c[ge]
    out[~ge] = 2.0 * lam - c[~ge]
    return out


def choose_lambdas(costs_pos, k=1):
    """Choose up to k distinct positive lambda values from a customer/group's positive costs.
    k == 1: lambda = max(costs_pos), which recovers the
    exact linked perspective value on the boundary u = sum(y) with no parameter to tune.
    """
    cp = np.sort(np.unique(np.asarray(costs_pos, dtype=np.float64)))
    cp = cp[cp > 0.0]
    if cp.size == 0 or k <= 0:
        return []
    if k == 1:
        return [float(cp[-1])]
    if cp.size <= k:
        return [float(v) for v in cp]
    qs = np.linspace(0.25, 1.0, k)
    vals = []
    for q in qs:
        v = float(np.quantile(cp, q))
        if not vals or abs(v - vals[-1]) > 1e-12 * max(1.0, abs(v)):
            vals.append(v)
    return vals


def build_persp_nolink(model, env, loc_plan=None, grp_plan=None):
    """Return a copy of `model` with ONLY the positive-cost linking constraints x_ij <= y_i removed
    (keeping links on zero-cost allocations and adding sum(y) >= 1 for whole-model so its
    continuous relaxation matches the projected model exactly by Cauchy-Schwarz).
    """
    m = model.copy(env=env)
    rows = m.getConstrs()
    vars_m = m.getVars()
    if loc_plan is not None:
        A = model.getA().tocsr()
        s = np.asarray(model.getAttr('Sense'))
        r = np.asarray(model.getAttr('RHS'))
        link_idx = np.flatnonzero((s == '<') & (r == 0) & (np.diff(A.indptr) == 2))
        x_pos_set = set(int(v) for v in loc_plan.x[loc_plan.cost > 0].ravel())
        y_set = set(int(v) for v in loc_plan.y.ravel())
        to_rm = []
        for i in link_idx:
            sl = slice(A.indptr[i], A.indptr[i + 1])
            c0, c1 = int(A.indices[sl][0]), int(A.indices[sl][1])
            d0, d1 = float(A.data[sl][0]), float(A.data[sl][1])
            if (d0 == 1.0 and d1 == -1.0 and c0 in x_pos_set and c1 in y_set) or (
                d1 == 1.0 and d0 == -1.0 and c1 in x_pos_set and c0 in y_set
            ):
                to_rm.append(rows[int(i)])
        assert len(to_rm) == int(np.sum(loc_plan.cost > 0)), f"Expected {int(np.sum(loc_plan.cost > 0))} pos links, got {len(to_rm)}"
        m.remove(to_rm)
        m.addConstr(gp.quicksum(vars_m[int(i)] for i in loc_plan.y) >= 1.0)
        m.update()
        return m
    if grp_plan is not None:
        ids = np.concatenate([g.ids for g in grp_plan.groups])
        pos_ids = ids[grp_plan.costs[ids] > 0]
        to_rm = [rows[int(grp_plan.links[int(i)])] for i in pos_ids]
        m.remove(to_rm)
        # Keep the explicit aggregate domain constraint sum_{i in G} x_i <= sum_{i in G} y_i
        # so the continuous relaxation matches the group-projected model exactly.
        for g in grp_plan.groups:
            x_idx = grp_plan.triples[g.ids, 0]
            y_idx = grp_plan.triples[g.ids, 1]
            m.addConstr(gp.quicksum(vars_m[int(i)] for i in x_idx) <= gp.quicksum(vars_m[int(i)] for i in y_idx))
        m.update()
        return m
    m.dispose()
    raise ValueError("Provide loc_plan or grp_plan")


def build_location_compact(plan, env, tangents_k=0):
    """Build compact projected model for whole-model Projection / Nonnegative, optionally with K static tangents."""
    n, m_cust = plan.cost.shape
    mdl = gp.Model(env=env)
    y = mdl.addVars(n, vtype=gp.GRB.BINARY, obj=plan.opening.tolist())
    mdl.ObjCon = float(plan.constant)
    mdl.addConstr(y.sum() >= 1)
    y_list = [y[i] for i in range(n)]
    n_tang = 0
    for j in range(m_cust):
        c = plan.cost[:, j]
        paid = np.flatnonzero(c > 0)
        if not len(paid):
            continue
        free = np.flatnonzero(c == 0)
        b = float(c[paid].min())
        a = b / c[paid]
        floor = 0.0 if len(free) else float(a.min())
        s = mdl.addVar(lb=floor, ub=float(a.sum()))
        t = mdl.addVar(lb=0.0 if len(free) else float(1.0 / a.sum()), ub=float(1.0 / a.min()), obj=b)
        mdl.addConstr(s == gp.LinExpr(a.tolist(), [y_list[int(i)] for i in paid]))
        if len(free):
            r = mdl.addVar(ub=1.0)
            mdl.addConstr(r + gp.quicksum(y_list[int(i)] for i in free) >= 1.0)
            mdl.addQConstr(r * r <= s * t)
        else:
            mdl.addQConstr(s * t >= 1.0)
        if tangents_k > 0:
            for lam in choose_lambdas(c[paid], k=tangents_k):
                h = tangent_h(c, lam)
                # b * t + sum_i h_i * y_i >= 2 * lam
                expr = gp.LinExpr(h.tolist(), y_list)
                expr.addTerms(b, t)
                mdl.addLConstr(expr, gp.GRB.GREATER_EQUAL, 2.0 * lam)
                n_tang += 1
    mdl.update()
    return mdl, n_tang


def build_groups_compact(plan, env, tangents_k=0):
    """Build compact projected model for groups.Plan, optionally with K static tangents per group."""
    m = plan.source.copy(env=env)
    n_tang = 0
    try:
        var, rows, qc = m.getVars(), m.getConstrs(), m.getQConstrs()
        ids = np.concatenate([g.ids for g in plan.groups])
        m.remove([qc[int(i)] for i in ids])
        m.remove([rows[int(plan.links[int(i)])] for i in ids])
        m.remove([var[int(i)] for i in plan.triples[ids][:, [0, 2]].ravel()])
        m.update()
        if any(var[int(j)].index != i for i, j in enumerate(plan.keep)):
            raise ValueError("invalid column order")
        totals = [
            m.addVar(
                ub=1.0,
                column=gp.Column([a for _, a in g.pattern], [rows[int(i)] for i, _ in g.pattern]),
            )
            for g in plan.groups
        ]
        for u, g in zip(totals, plan.groups):
            y_idx = plan.triples[g.ids, 1]
            c = plan.costs[g.ids]
            y_vars = [var[int(i)] for i in y_idx]
            m.addConstr(u <= gp.quicksum(y_vars))
            if not np.any(c > 0):
                continue
            paid = c > 0
            base = float(c[paid].min())
            w = base / c[paid]
            s = m.addVar(ub=float(w.sum()))
            t = m.addVar(ub=1.0 / float(w.min()), obj=base)
            m.addConstr(s == gp.LinExpr(w.tolist(), [var[int(i)] for i in y_idx[paid]]))
            r = u
            if np.any(c == 0):
                r = m.addVar(ub=1.0)
                m.addConstr(r + gp.quicksum(var[int(i)] for i in y_idx[c == 0]) >= u)
            m.addQConstr(r * r <= s * t)
            if tangents_k > 0:
                for lam in choose_lambdas(c[paid], k=tangents_k):
                    h = tangent_h(c, lam)
                    # base * t + sum_{i in G} h_i * y_i - 2 * lam * u >= 0
                    expr = gp.LinExpr(h.tolist(), y_vars)
                    expr.addTerms(base, t)
                    expr.addTerms(-2.0 * lam, u)
                    m.addLConstr(expr, gp.GRB.GREATER_EQUAL, 0.0)
                    n_tang += 1
        m.update()
        return m, n_tang
    except Exception:
        m.dispose()
        raise


@dataclass
class QuadObjProjection:
    """Recognized non-perspective separable quadratic FL:
    min sum_i f_i y_i + sum_{i,j} c_{ij} x_{ij}^2 + const
    s.t. sum_i x_{ij} = 1, 0 <= x_{ij} <= y_i, y_i in {0,1}.
    """
    y: np.ndarray
    x: np.ndarray
    opening: np.ndarray
    cost: np.ndarray
    constant: float
    n_orig_vars: int

    def compact(self, env, tangents_k=0):
        return build_location_compact(self, env, tangents_k=tangents_k)

    def lift(self, mask):
        y = np.asarray(mask, dtype=np.float64)
        if y.shape != self.y.shape or not np.isin(y, [0.0, 1.0]).all() or not y.any():
            raise ValueError("nonempty binary mask required")
        free = (self.cost == 0.0) & (y[:, None] == 1.0)
        use = free.any(axis=0)
        x = np.zeros_like(self.cost)
        if use.any():
            x[free.argmax(axis=0)[use], np.flatnonzero(use)] = 1.0
        if (~use).any():
            c = self.cost[:, ~use]
            w = y[:, None] / np.where(c > 0.0, c, np.inf)
            x[:, ~use] = w / w.sum(axis=0)
        sol = np.zeros(self.n_orig_vars, dtype=np.float64)
        sol[self.y] = y
        sol[self.x] = x
        return sol

    def recover(self, model, small):
        y = np.array([v.X for v in small.getVars()[: len(self.y)]], dtype=np.float64)
        if not np.isfinite(y).all() or abs(y - np.rint(y)).max() > model.Params.IntFeasTol:
            raise ValueError("nonintegral opening")
        return self.lift(np.rint(y))


def recognize_quad_obj(model):
    """Recognize non-perspective separable quadratic FL from an anonymous Gurobi MIQP model.
    Supports both explicit linking rows x_ij <= y_i (in either sign/sense orientation) and
    positive scaling of demand/link rows.
    """
    if (
        model.NumQConstrs
        or not model.NumQNZs
        or model.ModelSense != 1
        or model.NumObj != 1
        or model.NumSOS
        or model.NumGenConstrs
        or model.NumPWLObjVars
        or model.NumScenarios
        or model.IsMultiObj
        or any(model.getAttr("Lazy"))
    ):
        return None
    t, lb, ub, c_lin, s, r = [
        np.asarray(model.getAttr(k)) for k in ("VType", "LB", "UB", "Obj", "Sense", "RHS")
    ]
    if not np.isfinite(c_lin).all():
        return None
    Y = (t == "B") & (lb == 0) & (ub == 1)
    n = int(Y.sum())
    if n < 2:
        return None
    # Remaining vars must be continuous nonnegative assignments x_ij
    X = ~Y
    q = int(X.sum())
    if q < n or q % n != 0:
        return None
    m_cust = q // n
    if not np.all((t[X] == "C") & (lb[X] == 0) & (ub[X] >= 1) & (c_lin[X] == 0)):
        return None
    # Inspect quadratic objective: must be strictly diagonal on X with nonnegative coeffs.
    obj = model.getObjective()
    if not isinstance(obj, gp.QuadExpr):
        return None
    quad_c = np.zeros(len(t), dtype=np.float64)
    for k in range(obj.size()):
        v1 = obj.getVar1(k).index
        v2 = obj.getVar2(k).index
        coeff = float(obj.getCoeff(k))
        if v1 != v2 or not X[v1]:
            return None
        quad_c[v1] += coeff
    if np.any(quad_c < 0.0):
        return None
    # Linear constraints: m_cust demand rows (sum_i x_ij = 1, up to positive/negative scaling)
    # and q linking rows (x_ij <= y_i, up to positive scaling / sense flip).
    if model.NumConstrs != m_cust + q:
        return None
    A = model.getA().tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    y = np.flatnonzero(Y)
    xi = np.flatnonzero(X)
    demand_rows = []
    link_pairs = []  # (x_col, y_col)
    for i in range(model.NumConstrs):
        sl = slice(A.indptr[i], A.indptr[i + 1])
        cols = A.indices[sl]
        vals = A.data[sl]
        si, ri = str(s[i]), float(r[i])
        if si == "=" and len(cols) == n and ri != 0.0:
            ratios = vals / ri
            if np.all(X[cols]) and np.allclose(ratios, 1.0, rtol=1e-12, atol=1e-12):
                demand_rows.append(cols)
                continue
        if len(cols) == 2 and ri == 0.0 and si in ("<", ">"):
            # Normalize to <= 0
            v0, v1 = (float(vals[0]), float(vals[1])) if si == "<" else (-float(vals[0]), -float(vals[1]))
            c0, c1 = int(cols[0]), int(cols[1])
            if v0 > 0 and v1 < 0 and math.isclose(v0, -v1, rel_tol=1e-12, abs_tol=1e-12) and X[c0] and Y[c1]:
                link_pairs.append((c0, c1))
                continue
            if v1 > 0 and v0 < 0 and math.isclose(v1, -v0, rel_tol=1e-12, abs_tol=1e-12) and X[c1] and Y[c0]:
                link_pairs.append((c1, c0))
                continue
        return None
    if len(demand_rows) != m_cust or len(link_pairs) != q:
        return None
    # Verify exact bijection between (facility, customer) and x_col
    facility = np.full(len(t), -1, dtype=int)
    client = np.full(len(t), -1, dtype=int)
    for xc, yc in link_pairs:
        if facility[xc] != -1:
            return None
        facility[xc] = int(np.searchsorted(y, yc))
    for j, cols in enumerate(demand_rows):
        for xc in cols:
            if client[int(xc)] != -1:
                return None
            client[int(xc)] = j
    if np.any(facility[xi] < 0) or np.any(client[xi] < 0):
        return None
    if np.unique(facility[xi] * m_cust + client[xi]).size != q:
        return None
    x_mat = np.empty((n, m_cust), dtype=int)
    x_mat[facility[xi], client[xi]] = xi
    cost = quad_c[x_mat]
    pos = cost[cost > 0.0]
    if pos.size and (pos.min() < 1e-6 or pos.max() > 1e9):
        return None
    if pos.size:
        cmin = np.where(cost > 0.0, cost, np.inf).min(axis=0)
        cmax = cost.max(axis=0)
        mask_pos = cmax > 0.0
        if np.any(cmin[mask_pos] < 1e-6 * cmax[mask_pos]):
            return None
    return QuadObjProjection(y=y, x=x_mat, opening=c_lin[y], cost=cost, constant=float(model.ObjCon), n_orig_vars=len(t))


def verify_original_model(model, vec):
    """Independent verification of ALL linear constraints, quadratic constraints, bounds,
    integrality, and exact objective value on the original Gurobi model.
    Returns (ok, max_lin_vio, max_qc_vio, max_bnd_vio, max_int_vio, exact_obj).
    """
    v = np.asarray(vec, dtype=np.float64)
    if v.shape != (model.NumVars,) or not np.isfinite(v).all():
        return False, math.inf, math.inf, math.inf, math.inf, math.nan
    lb = np.asarray(model.getAttr("LB"), dtype=np.float64)
    ub = np.asarray(model.getAttr("UB"), dtype=np.float64)
    vt = np.asarray(model.getAttr("VType"))
    max_bnd = float(max(np.max(np.maximum(0.0, lb - v)), np.max(np.maximum(0.0, v - ub))))
    ints = vt != "C"
    max_int = float(np.max(np.abs(v[ints] - np.rint(v[ints])))) if ints.any() else 0.0
    # Linear constraints
    max_lin = 0.0
    if model.NumConstrs:
        A = model.getA().tocsr()
        lhs = A @ v
        rhs = np.asarray(model.getAttr("RHS"), dtype=np.float64)
        sense = np.asarray(model.getAttr("Sense"))
        d = lhs - rhs
        v_le = np.max(np.maximum(0.0, d[sense == "<"])) if np.any(sense == "<") else 0.0
        v_ge = np.max(np.maximum(0.0, -d[sense == ">"])) if np.any(sense == ">") else 0.0
        v_eq = np.max(np.abs(d[sense == "="])) if np.any(sense == "=") else 0.0
        max_lin = float(max(v_le, v_ge, v_eq))
    # Quadratic constraints
    max_qc = 0.0
    for qc in model.getQConstrs():
        expr = model.getQCRow(qc)
        val = 0.0
        for k in range(expr.size()):
            val += expr.getCoeff(k) * v[expr.getVar1(k).index] * v[expr.getVar2(k).index]
        lin = expr.getLinExpr()
        val += lin.getConstant()
        for k in range(lin.size()):
            val += lin.getCoeff(k) * v[lin.getVar(k).index]
        diff = val - qc.QCRHS
        if qc.QCSense == "<":
            vio = max(0.0, diff)
        elif qc.QCSense == ">":
            vio = max(0.0, -diff)
        else:
            vio = abs(diff)
        if vio > max_qc:
            max_qc = float(vio)
    # Objective (linear + quadratic)
    obj_val = float(np.dot(np.asarray(model.getAttr("Obj"), dtype=np.float64), v) + model.ObjCon)
    if model.NumQNZs:
        qobj = model.getObjective()
        for k in range(qobj.size()):
            obj_val += qobj.getCoeff(k) * v[qobj.getVar1(k).index] * v[qobj.getVar2(k).index]
    tol = 1e-5
    ok = (max_bnd <= tol) and (max_int <= tol) and (max_lin <= tol) and (max_qc <= tol)
    return ok, max_lin, max_qc, max_bnd, max_int, obj_val
