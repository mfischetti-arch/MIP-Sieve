"""Trim loss: six CBLIB inputs with Gurobi 14.0.0, Xpress 10.0.0, SCIP 10.0.2 and HiGHS 1.16.1, three seeds, one thread.

Conic_Native is the input, Bilinear_Direct exposes the products, PartialTransport and Compact_Lin are the linear models.
One process for each solver, on a core of its own. Returned solutions are checked in rational arithmetic.
"""
import argparse
import ctypes
import json
import math
import os
import socket
import tempfile
from fractions import Fraction as F
from time import perf_counter as clock

import numpy as np
import inputs
from mip_sieve import tls303

TLS_IDS = [2, 4, 5, 6, 7, 12]
SEEDS = [0, 1, 2]


def compact_linear_rows(plan):
    """Exact compact alternative from Section 6 of the paper (one z_i per option of shorter menu)."""
    m = plan.m
    rows = []
    # Keep all non-cone, non-demand-group rows
    for h, t in enumerate(m.dom):
        if t != "Q" and h not in plan.groups:
            rows.append((dict(m.A[h]), t, -m.b[h]))
    nxt = m.n
    new_vars = []  # (idx, lb, ub)
    for h, triples in plan.groups.items():
        D = plan.rhs[h]
        cov = {}
        for u, v, x in triples:
            I_m = plan.menus[u]  # dict col -> val
            J_m = plan.menus[v]
            if len(I_m) > len(J_m):
                I_m, J_m = J_m, I_m
            max_b = max(J_m.values())
            M_i = {i: min(F(max_b), F(D, a)) for i, a in I_m.items()}
            M = max(M_i.values())
            z_cols = {}
            for i, a in sorted(I_m.items()):
                zi = nxt
                nxt += 1
                z_cols[i] = zi
                new_vars.append((zi, 0.0, float(M_i[i])))
                # z_i <= M_i u_i  <=> z_i - M_i u_i <= 0
                rows.append(({zi: F(1), i: -M_i[i]}, "L-", F(0)))
                cov[zi] = F(a)
                if M_i[i] < M:
                    r_sub = {zi: F(1)}
                    for j, bv in J_m.items():
                        r_sub[j] = -min(M_i[i], F(bv))
                    rows.append((r_sub, "L-", F(0)))
            r_sum = {zi: F(1) for zi in z_cols.values()}
            for j, bv in J_m.items():
                r_sum[j] = -min(M, F(bv))
            rows.append((r_sum, "L-", F(0)))
        rows.append((cov, "L+", D))
    return rows, nxt, new_vars


def verify_tls_exact(m, plan, vals_by_col):
    """Verify solution in exact rational arithmetic via tls303.Plan.lift + Input.verify."""
    try:
        z = plan.lift(vals_by_col)
        obj_exact = float(m.verify(z))
        return True, obj_exact, None
    except Exception as exc:
        return False, None, str(exc)


def write_lp_from_spec(lp_path, var_specs, lin_rows, q_rows=None):
    """Write standard CPLEX LP file (supports linear + rotated SOCP cones [ x^2 - u * v <= 0 ])."""
    with open(lp_path, "w", encoding="ascii") as f:
        f.write("Minimize\n obj: ")
        obj_terms = []
        for idx, lb, ub, vt, c in var_specs:
            if abs(c) > 0:
                obj_terms.append(f"{c:+.17g} x{idx}")
        f.write(" ".join(obj_terms) if obj_terms else "0 x0")
        f.write("\nSubject To\n")
        for r_i, (row, sense, rhs) in enumerate(lin_rows):
            terms = [f"{float(a):+.17g} x{j}" for j, a in sorted(row.items()) if float(a) != 0.0]
            op = {"L+": ">=", "L-": "<=", "L=": "="}[sense]
            f.write(f" c{r_i}: " + (" ".join(terms) if terms else "0 x0") + f" {op} {float(rhs):.17g}\n")
        if q_rows:
            for q_i, (x_col, u_col, v_col) in enumerate(q_rows):
                # Standard LP quadratic constraint syntax accepted by Xpress (no / 2):
                f.write(f" q{q_i}: [ x{x_col} ^2 - x{u_col} * x{v_col} ] <= 0\n")
        f.write("Bounds\n")
        ints = []
        for idx, lb, ub, vt, c in var_specs:
            if lb == -math.inf and ub == math.inf:
                f.write(f" x{idx} free\n")
            elif lb == -math.inf:
                f.write(f" -inf <= x{idx} <= {ub:.17g}\n")
            elif ub == math.inf:
                f.write(f" {lb:.17g} <= x{idx}\n")
            else:
                f.write(f" {lb:.17g} <= x{idx} <= {ub:.17g}\n")
            if vt == "I":
                ints.append(f"x{idx}")
        if ints:
            f.write("General\n " + " ".join(ints) + "\n")
        f.write("End\n")


def build_conic_spec(m):
    lin_rows = []
    for i, t in enumerate(m.dom):
        if t != "Q":
            lin_rows.append((m.A[i], t, -m.b[i]))
    q_rows = []
    nonneg = set()
    for i in m.q:
        a, b, c = m.A[i : i + 3]
        u, v = a
        x = next(iter(c))
        nonneg.add(u)
        nonneg.add(v)
        q_rows.append((x, u, v))
    var_specs = []
    for j in range(m.n):
        lb = 0.0 if j in nonneg else -math.inf
        vt = "I" if j in m.I else "C"
        var_specs.append((j, lb, math.inf, vt, float(m.obj.get(j, 0))))
    return var_specs, lin_rows, q_rows


def build_pt_spec(m, plan):
    lin_rows = list(plan.linear())
    kept = [j for j in range(m.n) if j not in plan.drop]
    max_col = max((max(r.keys()) for r, _, _ in lin_rows if r), default=m.n - 1)
    var_specs = []
    for j in kept:
        lb = 0.0 if j in plan.menus else -math.inf
        vt = "I" if j in m.I else "C"
        var_specs.append((j, lb, math.inf, vt, float(m.obj.get(j, 0))))
    for j in range(m.n, max_col + 1):
        var_specs.append((j, 0.0, math.inf, "C", 0.0))
    return var_specs, lin_rows, kept


def build_compact_spec(m, plan):
    lin_rows, nxt, new_vars = compact_linear_rows(plan)
    kept = [j for j in range(m.n) if j not in plan.drop]
    var_specs = []
    for j in kept:
        lb = 0.0 if j in plan.menus else -math.inf
        vt = "I" if j in m.I else "C"
        var_specs.append((j, lb, math.inf, vt, float(m.obj.get(j, 0))))
    for idx, lb, ub in new_vars:
        var_specs.append((idx, lb, ub, "C", 0.0))
    return var_specs, lin_rows, kept


def run_gurobi(m, arm, seed, tl, compute_root=False):
    import gurobipy as gp
    t0 = clock()
    plan = tls303.Plan(m) if arm != "Conic_Native" else None
    t_recog = clock() - t0
    tb0 = clock()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        w = gp.Model(env=env)
        cols = {}
        if arm == "Conic_Native":
            var_specs, lin_rows, q_rows = build_conic_spec(m)
            for idx, lb, ub, vt, c in var_specs:
                cols[idx] = w.addVar(lb=lb, ub=ub, vtype=vt, obj=c)
            for row, sense, rhs in lin_rows:
                expr = gp.LinExpr([float(a) for a in row.values()], [cols[j] for j in row])
                w.addLConstr(expr, {"L+": ">", "L-": "<", "L=": "="}[sense], float(rhs))
            for x, u, v in q_rows:
                w.addQConstr(cols[x] * cols[x] <= cols[u] * cols[v])
            kept = list(range(m.n))
        elif arm == "Bilinear_Direct":
            kept = [j for j in range(m.n) if j not in plan.drop]
            for j in kept:
                lb = 0.0 if j in plan.menus else -gp.GRB.INFINITY
                cols[j] = w.addVar(lb=lb, vtype="I" if j in m.I else "C", obj=float(m.obj.get(j, 0)))
            for h, t in enumerate(m.dom):
                if t != "Q" and h not in plan.groups:
                    row = m.A[h]
                    expr = gp.LinExpr([float(a) for a in row.values()], [cols[j] for j in row])
                    w.addLConstr(expr, {"L+": ">", "L-": "<", "L=": "="}[t], float(-m.b[h]))
            for h, triples in plan.groups.items():
                qexpr = gp.QuadExpr()
                for u, v, _ in triples:
                    xv = w.addVar(lb=0.0)
                    yv = w.addVar(lb=0.0)
                    w.addLConstr(
                        xv - gp.LinExpr([float(a) for a in plan.menus[u].values()], [cols[j] for j in plan.menus[u]]),
                        "=",
                        0.0,
                    )
                    w.addLConstr(
                        yv - gp.LinExpr([float(a) for a in plan.menus[v].values()], [cols[j] for j in plan.menus[v]]),
                        "=",
                        0.0,
                    )
                    qexpr += xv * yv
                w.addQConstr(qexpr >= float(plan.rhs[h]))
            w.Params.NonConvex = 2
        elif arm in ("PartialTransport", "Compact_Lin"):
            var_specs, lin_rows, kept = (
                build_pt_spec(m, plan) if arm == "PartialTransport" else build_compact_spec(m, plan)
            )
            for idx, lb, ub, vt, c in var_specs:
                cols[idx] = w.addVar(lb=lb, ub=ub, vtype=vt, obj=c)
            for row, sense, rhs in lin_rows:
                expr = gp.LinExpr([float(a) for a in row.values()], [cols[j] for j in row])
                w.addLConstr(expr, {"L+": ">", "L-": "<", "L=": "="}[sense], float(rhs))
        else:
            raise ValueError(arm)
        w.update()
        t_build = clock() - tb0

        root_rel = None
        if compute_root and arm != "Bilinear_Direct":
            try:
                r = w.relax()
                r.Params.OutputFlag = 0
                r.Params.Threads = 1
                r.Params.TimeLimit = 30.0
                r.optimize()
                if r.Status == gp.GRB.OPTIMAL:
                    root_rel = float(r.ObjVal)
                r.dispose()
            except Exception:
                pass

        dims = [int(w.NumVars), int(w.NumConstrs), int(w.NumQConstrs)]
        w.Params.Seed = int(seed)
        rem = max(0.0, tl - (t_recog + t_build))
        w.Params.TimeLimit = rem
        ts0 = clock()
        if rem > 0.0:
            w.optimize()
        t_solve = clock() - ts0
        status = int(w.Status)
        nodes = float(w.NodeCount)
        bound = float(w.ObjBound) if math.isfinite(w.ObjBound) and abs(w.ObjBound) < 1e90 else None
        raw_obj = float(w.ObjVal) if w.SolCount > 0 else None
        tr0 = clock()
        ok_v, ex_obj, err = (None, None, None)
        if w.SolCount > 0:
            p_check = plan if plan is not None else tls303.Plan(m)
            vals = {j: float(cols[j].X) for j in kept}
            ok_v, ex_obj, err = verify_tls_exact(m, p_check, vals)
        t_rec = clock() - tr0
        w.dispose()
    tot = t_recog + t_build + t_solve + t_rec
    closed = (status == 2) and (ok_v is True) and (tot <= tl + 1e-6)
    return {
        "engine": "gurobi14",
        "arm": arm,
        "seed": seed,
        "dims": dims,
        "root_rel": root_rel,
        "status": status,
        "raw_obj": raw_obj,
        "exact_obj": ex_obj,
        "bound": bound,
        "nodes": nodes,
        "t_recog_s": round(t_recog, 6),
        "t_build_s": round(t_build, 6),
        "t_solve_s": round(t_solve, 6),
        "t_recover_s": round(t_rec, 6),
        "t_total_incl_s": round(tot, 6),
        "t_eval_tl_s": round(min(tl, tot) if closed else tl, 6),
        "closed_within_tl": closed,
        "orig_ok": ok_v,
        "err": err,
    }


def run_highs(m, arm, seed, tl):
    import highspy
    t0 = clock()
    plan = tls303.Plan(m)
    t_recog = clock() - t0
    tb0 = clock()
    var_specs, lin_rows, kept = (
        build_pt_spec(m, plan) if arm == "PartialTransport" else build_compact_spec(m, plan)
    )
    col_map = {idx: k for k, (idx, *_) in enumerate(var_specs)}
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", int(seed))
    nvar = len(var_specs)
    inf = highspy.kHighsInf
    for idx, lb, ub, vt, c in var_specs:
        h.addVar(-inf if lb == -math.inf else lb, inf if ub == math.inf else ub)
    for k, (idx, lb, ub, vt, c) in enumerate(var_specs):
        if c != 0.0:
            h.changeColCost(k, c)
        if vt == "I":
            h.changeColIntegrality(k, highspy.HighsVarType.kInteger)
    for row, sense, rhs in lin_rows:
        idxs = [col_map[j] for j in row]
        vals = [float(a) for a in row.values()]
        r_f = float(rhs)
        rl = r_f if sense in ("L+", "L=") else -inf
        ru = r_f if sense in ("L-", "L=") else inf
        h.addRow(rl, ru, len(idxs), idxs, vals)
    t_build = clock() - tb0
    rem = max(0.0, tl - (t_recog + t_build))
    h.setOptionValue("time_limit", rem)
    ts0 = clock()
    if rem > 0.0:
        h.run()
    t_solve = clock() - ts0
    st = str(h.getModelStatus())
    info = h.getInfo()
    nodes = float(info.mip_node_count)
    bound = float(info.mip_dual_bound) if math.isfinite(info.mip_dual_bound) and abs(info.mip_dual_bound) < 1e90 else None
    has_sol = info.primal_solution_status == 2
    raw_obj = float(info.objective_function_value) if has_sol else None
    tr0 = clock()
    ok_v, ex_obj, err = (None, None, None)
    if has_sol:
        sol_v = h.getSolution().col_value
        vals = {j: float(sol_v[col_map[j]]) for j in kept}
        ok_v, ex_obj, err = verify_tls_exact(m, plan, vals)
    t_rec = clock() - tr0
    tot = t_recog + t_build + t_solve + t_rec
    closed = ("kOptimal" in st) and (ok_v is True) and (tot <= tl + 1e-6)
    return {
        "engine": "highs116",
        "arm": arm,
        "seed": seed,
        "dims": [nvar, len(lin_rows), 0],
        "root_rel": None,
        "status": st,
        "raw_obj": raw_obj,
        "exact_obj": ex_obj,
        "bound": bound,
        "nodes": nodes,
        "t_recog_s": round(t_recog, 6),
        "t_build_s": round(t_build, 6),
        "t_solve_s": round(t_solve, 6),
        "t_recover_s": round(t_rec, 6),
        "t_total_incl_s": round(tot, 6),
        "t_eval_tl_s": round(min(tl, tot) if closed else tl, 6),
        "closed_within_tl": closed,
        "orig_ok": ok_v,
        "err": err,
    }


def run_xpress(lib, m, arm, seed, tl, tmpdir):
    t0 = clock()
    plan = tls303.Plan(m) if arm != "Conic_Native" else None
    t_recog = clock() - t0
    tb0 = clock()
    if arm == "Conic_Native":
        var_specs, lin_rows, q_rows = build_conic_spec(m)
        kept = list(range(m.n))
    elif arm == "PartialTransport":
        var_specs, lin_rows, kept = build_pt_spec(m, plan)
        q_rows = []
    elif arm == "Compact_Lin":
        var_specs, lin_rows, kept = build_compact_spec(m, plan)
        q_rows = []
    else:
        raise ValueError(arm)

    lp_path = os.path.join(tmpdir, f"xprs_{arm}_{seed}.lp")
    write_lp_from_spec(lp_path, var_specs, lin_rows, q_rows)
    prob = ctypes.c_void_p()
    assert lib.XPRScreateprob(ctypes.byref(prob)) == 0
    try:
        lib.XPRSsetintcontrol(prob, 8035, 0)  # OUTPUTLOG=0
        lib.XPRSsetintcontrol(prob, 8278, 1)  # THREADS=1
        lib.XPRSsetintcontrol(prob, 8328, int(seed))  # RANDOMSEED
        rc_r = lib.XPRSreadprob(prob, lp_path.encode(), b"")
        assert rc_r == 0, f"XPRSreadprob rc={rc_r}"
        # Read original column names right after XPRSreadprob (before presolve shrinks XPRS_COLS)!
        orig_ncols = ctypes.c_int()
        lib.XPRSgetintattrib(prob, 1018, ctypes.byref(orig_ncols))
        n_orig = int(orig_ncols.value)
        name_buf = ctypes.create_string_buffer(n_orig * 32 + 4096)
        rc_n = lib.XPRSgetnames(prob, 2, name_buf, 0, n_orig - 1)
        assert rc_n == 0, f"XPRSgetnames rc={rc_n}"
        names = name_buf.raw.split(b"\x00")[:n_orig]
        t_build = clock() - tb0
        rem = max(0.0, tl - (t_recog + t_build))
        lib.XPRSsetdblcontrol(prob, 7158, ctypes.c_double(rem))  # TIMELIMIT
        ts0 = clock()
        if rem > 0.0:
            lib.XPRSmipoptimize(prob, b"")
        t_solve = clock() - ts0
        mipst = ctypes.c_int()
        nodes = ctypes.c_int()
        nsols = ctypes.c_int()
        objv = ctypes.c_double()
        bdbv = ctypes.c_double()
        lib.XPRSgetintattrib(prob, 1011, ctypes.byref(mipst))
        lib.XPRSgetintattrib(prob, 1013, ctypes.byref(nodes))
        lib.XPRSgetintattrib(prob, 1017, ctypes.byref(nsols))
        lib.XPRSgetdblattrib(prob, 2003, ctypes.byref(objv))
        lib.XPRSgetdblattrib(prob, 2004, ctypes.byref(bdbv))
        bound = float(bdbv.value) if math.isfinite(bdbv.value) and abs(bdbv.value) < 1e30 else None
        raw_obj = float(objv.value) if nsols.value > 0 else None
        tr0 = clock()
        ok_v, ex_obj, err = (None, None, None)
        if nsols.value > 0:
            sol_arr = (ctypes.c_double * max(n_orig, len(var_specs)))()
            lib.XPRSgetmipsol(prob, sol_arr, None)
            vals = {}
            kept_set = set(kept)
            for k_c, nm in enumerate(names):
                s_nm = nm.decode("ascii")
                if s_nm.startswith("x"):
                    orig_j = int(s_nm[1:])
                    if orig_j in kept_set:
                        vals[orig_j] = float(sol_arr[k_c])
            p_check = plan if plan is not None else tls303.Plan(m)
            ok_v, ex_obj, err = verify_tls_exact(m, p_check, vals)
        t_rec = clock() - tr0
    finally:
        lib.XPRSdestroyprob(prob)
        if os.path.exists(lp_path):
            os.remove(lp_path)
    tot = t_recog + t_build + t_solve + t_rec
    closed = (mipst.value == 6) and (ok_v is True) and (tot <= tl + 1e-6)
    return {
        "engine": "xpress10",
        "arm": arm,
        "seed": seed,
        "dims": [len(var_specs), len(lin_rows), len(q_rows)],
        "root_rel": None,
        "status": int(mipst.value),
        "raw_obj": raw_obj,
        "exact_obj": ex_obj,
        "bound": bound,
        "nodes": float(nodes.value),
        "t_recog_s": round(t_recog, 6),
        "t_build_s": round(t_build, 6),
        "t_solve_s": round(t_solve, 6),
        "t_recover_s": round(t_rec, 6),
        "t_total_incl_s": round(tot, 6),
        "t_eval_tl_s": round(min(tl, tot) if closed else tl, 6),
        "closed_within_tl": closed,
        "orig_ok": ok_v,
        "err": err,
    }


def run_scip(m, arm, seed, tl):
    import pyscipopt as scip
    t0 = clock()
    plan = tls303.Plan(m) if arm != "Conic_Native" else None
    t_recog = clock() - t0
    tb0 = clock()
    sm = scip.Model()
    sm.hideOutput()
    sm.setIntParam("randomization/randomseedshift", int(seed))
    sm.setIntParam("parallel/maxnthreads", 1)
    cols = {}
    n_q = 0
    if arm == "Conic_Native":
        var_specs, lin_rows, q_rows = build_conic_spec(m)
        kept = list(range(m.n))
        for idx, lb, ub, vt, c in var_specs:
            cols[idx] = sm.addVar(
                name=f"x{idx}",
                vtype=vt,
                lb=None if lb == -math.inf else lb,
                ub=None if ub == math.inf else ub,
                obj=c,
            )
        for row, sense, rhs in lin_rows:
            expr = scip.quicksum(float(a) * cols[j] for j, a in row.items())
            rf = float(rhs)
            if sense == "L+":
                sm.addCons(expr >= rf)
            elif sense == "L-":
                sm.addCons(expr <= rf)
            else:
                sm.addCons(expr == rf)
        for x, u, v in q_rows:
            sm.addCons(cols[x] * cols[x] <= cols[u] * cols[v])
        n_q = len(q_rows)
    elif arm == "Bilinear_Direct":
        kept = [j for j in range(m.n) if j not in plan.drop]
        for j in kept:
            lb = 0.0 if j in plan.menus else None
            cols[j] = sm.addVar(name=f"x{j}", vtype="I" if j in m.I else "C", lb=lb, ub=None, obj=float(m.obj.get(j, 0)))
        for h, t in enumerate(m.dom):
            if t != "Q" and h not in plan.groups:
                expr = scip.quicksum(float(a) * cols[j] for j, a in m.A[h].items())
                rf = float(-m.b[h])
                if t == "L+":
                    sm.addCons(expr >= rf)
                elif t == "L-":
                    sm.addCons(expr <= rf)
                else:
                    sm.addCons(expr == rf)
        for h, triples in plan.groups.items():
            terms = []
            for u, v, _ in triples:
                xv = sm.addVar(lb=0.0)
                yv = sm.addVar(lb=0.0)
                sm.addCons(xv == scip.quicksum(float(a) * cols[j] for j, a in plan.menus[u].items()))
                sm.addCons(yv == scip.quicksum(float(a) * cols[j] for j, a in plan.menus[v].items()))
                terms.append(xv * yv)
            sm.addCons(scip.quicksum(terms) >= float(plan.rhs[h]))
            n_q += 1
    elif arm in ("PartialTransport", "Compact_Lin"):
        var_specs, lin_rows, kept = (
            build_pt_spec(m, plan) if arm == "PartialTransport" else build_compact_spec(m, plan)
        )
        for idx, lb, ub, vt, c in var_specs:
            cols[idx] = sm.addVar(
                name=f"x{idx}",
                vtype=vt,
                lb=None if lb == -math.inf else lb,
                ub=None if ub == math.inf else ub,
                obj=c,
            )
        for row, sense, rhs in lin_rows:
            expr = scip.quicksum(float(a) * cols[j] for j, a in row.items())
            rf = float(rhs)
            if sense == "L+":
                sm.addCons(expr >= rf)
            elif sense == "L-":
                sm.addCons(expr <= rf)
            else:
                sm.addCons(expr == rf)
    else:
        raise ValueError(arm)
    t_build = clock() - tb0
    rem = max(0.0, tl - (t_recog + t_build))
    sm.setRealParam("limits/time", rem)
    ts0 = clock()
    if rem > 0.0:
        sm.optimize()
    t_solve = clock() - ts0
    st = sm.getStatus()
    nodes = float(sm.getNNodes())
    bd = sm.getDualbound()
    bound = float(bd) if math.isfinite(bd) and abs(bd) < 1e18 else None
    has_sol = sm.getNSols() > 0
    raw_obj = float(sm.getObjVal()) if has_sol else None
    tr0 = clock()
    ok_v, ex_obj, err = (None, None, None)
    if has_sol:
        sol = sm.getBestSol()
        vals = {j: float(sm.getSolVal(sol, cols[j])) for j in kept}
        p_check = plan if plan is not None else tls303.Plan(m)
        ok_v, ex_obj, err = verify_tls_exact(m, p_check, vals)
    t_rec = clock() - tr0
    dims = [sm.getNVars(), sm.getNConss(), n_q]
    tot = t_recog + t_build + t_solve + t_rec
    closed = (st == "optimal") and (ok_v is True) and (tot <= tl + 1e-6)
    return {
        "engine": "scip10",
        "arm": arm,
        "seed": seed,
        "dims": dims,
        "root_rel": None,
        "status": st,
        "raw_obj": raw_obj,
        "exact_obj": ex_obj,
        "bound": bound,
        "nodes": nodes,
        "t_recog_s": round(t_recog, 6),
        "t_build_s": round(t_build, 6),
        "t_solve_s": round(t_solve, 6),
        "t_recover_s": round(t_rec, 6),
        "t_total_incl_s": round(tot, 6),
        "t_eval_tl_s": round(min(tl, tot) if closed else tl, 6),
        "closed_within_tl": closed,
        "orig_ok": ok_v,
        "err": err,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["gurobi", "xpress", "scip", "highs"])
    ap.add_argument("--core", type=int, required=True)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.sched_setaffinity(0, {args.core})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"exp3a_{args.engine}_affinity.json"), "w") as f:
        json.dump({"engine": args.engine, "pid": os.getpid(), "host": socket.gethostname(), "mask": aff, "ok": aff == [args.core]}, f)

    ids = [2, 4] if args.smoke else TLS_IDS
    tl = 10.0 if args.smoke else args.tl
    seeds = [0] if args.smoke else SEEDS

    raw_cbf = {}
    for i in ids:
        raw_cbf[i] = inputs.read(f"tls{i}.cbf.gz")

    xlib = None
    if args.engine == "xpress":
        xlib = ctypes.CDLL(os.path.join(os.environ["XPRESSDIR"], "lib", "libxprs.so"))
        assert xlib.XPRSinit(None) == 0

    arms_by_eng = {
        "gurobi": ["Conic_Native", "Bilinear_Direct", "PartialTransport", "Compact_Lin"],
        "xpress": ["Conic_Native", "PartialTransport", "Compact_Lin"],
        "scip": ["Conic_Native", "Bilinear_Direct", "PartialTransport", "Compact_Lin"],
        "highs": ["PartialTransport", "Compact_Lin"],
    }
    arms = arms_by_eng[args.engine]
    out_path = os.path.join(args.out_dir, f"exp3a_tls_{args.engine}.jsonl")

    try:
        with tempfile.TemporaryDirectory() as tmpdir, open(out_path, "w", encoding="utf-8") as fout:
            for i in ids:
                m = tls303.Input(raw_cbf[i])
                runs = []
                for s in seeds:
                    for arm in arms:
                        if args.engine == "gurobi":
                            r = run_gurobi(m, arm, s, tl, compute_root=(s == 0))
                        elif args.engine == "highs":
                            r = run_highs(m, arm, s, tl)
                        elif args.engine == "xpress":
                            r = run_xpress(xlib, m, arm, s, tl, tmpdir)
                        else:
                            r = run_scip(m, arm, s, tl)
                        runs.append(r)
                rec = {"tls_id": i, "engine": args.engine, "host": socket.gethostname(), "mask": aff, "tl": tl, "runs": runs}
                fout.write(json.dumps(rec, allow_nan=False) + "\n")
                fout.flush()
                print(f"[EXP3A {args.engine}] tls{i} done", flush=True)
    finally:
        if xlib is not None:
            xlib.XPRSfree()
    print(f"[EXP3A {args.engine}] COMPLETE", flush=True)


if __name__ == "__main__":
    main()
