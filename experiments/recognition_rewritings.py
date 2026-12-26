"""Recognition only: ten equivalent rewritings of small models, the 28 squfl models and, if CBLIB_DIR is set, the CBLIB files.

In the records v1.0 is the test of the library and v1.1 is an extended test that also accepts scaled and reversed rows.
The two labels refer to the tests, not to the releases of this software. The extended tests only answer yes or no.
"""
import argparse
import gzip
import io
import json
import math
import os
import tempfile
import zipfile
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter as clock

import gurobipy as gp
import numpy as np

import inputs
from mip_sieve import groups as grp_mod
from mip_sieve import location as loc_mod
from mip_sieve import packing as pack_mod
from mip_sieve import facility as flt
from mip_sieve import tls303
from mip_sieve import tls_s2

CBLIB_DIR = os.environ.get("CBLIB_DIR", "")                 # optional folder with the CBLIB files


def normalize_model_v11(model, env):
    """Copy of the model."""
    m = model.copy(env=env)
    return m


def tls_recognize_v11(model):
    """Extended TLS recognizer accepting BOTH general integer ('I') AND binary ('B') selectors,
    and rescaled rotated cones alpha*x^2 <= alpha*u*v (alpha > 0), without changing tls303.Plan math.
    """
    if (
        not model.NumQConstrs
        or (not model.NumIntVars and not model.NumBinVars)
        or model.NumQCNZs != 2 * model.NumQConstrs
        or model.NumQNZs
        or model.ModelSense != 1
        or model.NumObj != 1
        or model.NumSOS
        or model.NumGenConstrs
        or model.NumPWLObjVars
        or model.NumScenarios
        or model.IsMultiObj
        or model.NumQConstrs > 4096
        or model.NumVars + model.NumConstrs > 50000
        or model.DNumNZs > 250000
    ):
        return None
    try:
        m = tls303.Input.__new__(tls303.Input)
        m.n = model.NumVars
        typ = model.getAttr("VType")
        tls303.require(set(typ) <= {"C", "I", "B"})
        m.I = {j for j, t in enumerate(typ) if t in ("I", "B")}
        m.obj = {j: F(a) for j, a in enumerate(model.getAttr("Obj")) if a}
        lb, ub = model.getAttr("LB"), model.getAttr("UB")
        tls303.require(not any(model.getAttr("Lazy")))
        m.q, m.A, m.b, m.dom = [], [], [], []
        factors = set()
        for q in model.getQConstrs():
            tls303.require(q.QCRHS == 0 and q.QCSense in ("<", ">"))
            expr = model.getQCRow(q)
            lin = expr.getLinExpr()
            tls303.require(lin.size() == 0 and lin.getConstant() == 0 and expr.size() == 2)
            sgn = 1.0 if q.QCSense == "<" else -1.0
            c0, c1 = sgn * expr.getCoeff(0), sgn * expr.getCoeff(1)
            i = 0 if c0 > 0 else 1
            ca, cb = (c0, c1) if i == 0 else (c1, c0)
            tls303.require(ca > 0 and math.isclose(ca, -cb, rel_tol=1e-12, abs_tol=1e-12))
            x = expr.getVar1(i).index
            u, v = expr.getVar1(1 - i).index, expr.getVar2(1 - i).index
            tls303.require(x == expr.getVar2(i).index and len({u, v, x}) == 3)
            tls303.require(typ[x] == "C" and lb[x] == -math.inf and lb[u] == 0 and lb[v] == 0)
            factors.update((u, v))
            m.q.append(len(m.dom))
            m.dom.extend(("Q",) * 3)
            m.A.extend(({u: 1, v: 1}, {u: 1, v: -1}, {x: 2}))
            m.b.extend((F(0),) * 3)
        A = model.getA().tocsr()
        A.sum_duplicates()
        A.eliminate_zeros()
        for i, (s, rhs) in enumerate(zip(model.getAttr("Sense"), model.getAttr("RHS"))):
            tls303.require(abs(rhs) <= 10**9)
            m.b.append(F(-rhs))
            m.dom.append({"<": "L-", ">": "L+", "=": "L="}[s])
            m.A.append({int(A.indices[k]): F(float(A.data[k])) for k in range(A.indptr[i], A.indptr[i + 1])})
        # If selectors are binary (B, lb=0, ub=1), synthesize explicit u_k >= 0 rows so tls303.Plan checks pass
        for j in m.I:
            if lb[j] == 0.0:
                m.A.append({j: F(1)})
                m.b.append(F(0))
                m.dom.append("L+")
        return tls_s2.Transport(m)
    except (ValueError, ArithmeticError):
        return None


def bpp_recognize_v11(model, env):
    """Extended BPP recognizer supporting >= assignment rows (sum_j x_ij >= 1) and positive row scaling."""
    # First try native v1.0
    p = pack_mod.recognize(model)
    if p is not None:
        return p, "v1.0_direct"
    # Canonicalize copy: rescale rows so min|a| or rhs normalizes, and convert sum_j x_ij >= 1 to == 1
    # when x_ij are zero-cost binary vars appearing only with >=0 weights in capacity rows
    mc = model.copy(env=env)
    try:
        A = mc.getA().tocsr()
        s = list(mc.getAttr("Sense"))
        r = list(mc.getAttr("RHS"))
        obj = np.asarray(mc.getAttr("Obj"))
        vt = np.asarray(mc.getAttr("VType"))
        changed = False
        constrs = mc.getConstrs()
        for i in range(mc.NumConstrs):
            sl = slice(A.indptr[i], A.indptr[i + 1])
            cols = A.indices[sl]
            vals = A.data[sl]
            if len(cols) == 0:
                continue
            # Flip >= to <= if all values <= 0 (or if it looks like capacity row -sum w x + C y >= 0)
            if s[i] == ">" and r[i] == 0.0 and np.sum(vals > 0) == 1 and np.sum(vals < 0) >= 2:
                for c_idx, v in zip(cols, vals):
                    mc.chgCoeff(constrs[i], mc.getVars()[int(c_idx)], float(-v))
                constrs[i].Sense = "<"
                changed = True
                continue
            # Rescale assignment row alpha * sum x = alpha  (or >= alpha) -> sum x = 1
            if r[i] != 0.0 and np.allclose(vals / r[i], 1.0, rtol=1e-12, atol=1e-12):
                if s[i] == "=" and not math.isclose(r[i], 1.0, rel_tol=1e-12):
                    for c_idx in cols:
                        mc.chgCoeff(constrs[i], mc.getVars()[int(c_idx)], 1.0)
                    constrs[i].RHS = 1.0
                    changed = True
                elif s[i] == ">" and r[i] > 0 and np.all((vt[cols] == "B") & (obj[cols] == 0.0)):
                    # Valid when all items have zero assignment cost and positive weight in <= cap rows
                    for c_idx in cols:
                        mc.chgCoeff(constrs[i], mc.getVars()[int(c_idx)], 1.0)
                    constrs[i].RHS = 1.0
                    constrs[i].Sense = "="
                    changed = True
        if changed:
            mc.update()
            p2 = pack_mod.recognize(mc)
            if p2 is not None:
                return p2, "v1.1_canonicalized"
        return None, "refused"
    finally:
        mc.dispose()


def fl_recognize_v11(model, env):
    """Extended FL recognizer: v1.0 location/groups + quadratic objective + rescaled cones/rows."""
    p = loc_mod.recognize(model)
    if p is not None:
        return p, "v1.0_location"
    p = grp_mod.recognize(model)
    if p is not None:
        return p, "v1.0_groups"
    p = flt.recognize_quad_obj(model)
    if p is not None:
        return p, "v1.1_quad_obj"
    # Try cone/row rescaling canonicalization on a copy
    if model.NumQConstrs:
        mc = model.copy(env=env)
        try:
            changed = False
            # Rescale linear demand/link rows
            A = mc.getA().tocsr()
            s = mc.getAttr("Sense")
            r = mc.getAttr("RHS")
            constrs = mc.getConstrs()
            vs = mc.getVars()
            for i in range(mc.NumConstrs):
                sl = slice(A.indptr[i], A.indptr[i + 1])
                cols, vals = A.indices[sl], A.data[sl]
                if s[i] == "=" and r[i] != 0.0 and not math.isclose(r[i], 1.0) and np.allclose(vals / r[i], 1.0, rtol=1e-12):
                    for c_idx in cols:
                        mc.chgCoeff(constrs[i], vs[int(c_idx)], 1.0)
                    constrs[i].RHS = 1.0
                    changed = True
                elif len(cols) == 2 and r[i] == 0.0 and s[i] in ("<", ">"):
                    sgn = 1.0 if s[i] == "<" else -1.0
                    v0, v1 = sgn * vals[0], sgn * vals[1]
                    if math.isclose(abs(v0), abs(v1), rel_tol=1e-12) and v0 * v1 < 0 and (s[i] == ">" or not math.isclose(abs(v0), 1.0)):
                        scale = abs(v0)
                        mc.chgCoeff(constrs[i], vs[int(cols[0])], float(v0 / scale))
                        mc.chgCoeff(constrs[i], vs[int(cols[1])], float(v1 / scale))
                        constrs[i].Sense = "<"
                        changed = True
            # Rescale QCs alpha*x^2 - alpha*y*z <= 0 (or >= 0 flipped)
            qcs = mc.getQConstrs()
            new_qcs = []
            for qc in qcs:
                if qc.QCRHS == 0.0:
                    expr = mc.getQCRow(qc)
                    if expr.size() == 2 and expr.getLinExpr().size() == 0:
                        sgn = 1.0 if qc.QCSense == "<" else -1.0
                        c0, c1 = sgn * expr.getCoeff(0), sgn * expr.getCoeff(1)
                        if c0 * c1 < 0 and math.isclose(abs(c0), abs(c1), rel_tol=1e-12) and (qc.QCSense == ">" or not math.isclose(abs(c0), 1.0)):
                            scale = abs(c0)
                            v1a, v2a = expr.getVar1(0), expr.getVar2(0)
                            v1b, v2b = expr.getVar1(1), expr.getVar2(1)
                            new_qcs.append((qc, (c0 / scale) * v1a * v2a + (c1 / scale) * v1b * v2b))
            if new_qcs:
                for qc, _ in new_qcs:
                    mc.remove(qc)
                for _, ne in new_qcs:
                    mc.addQConstr(ne <= 0.0)
                changed = True
            if changed:
                mc.update()
                p2 = loc_mod.recognize(mc)
                if p2 is not None:
                    return p2, "v1.1_rescaled_location"
                p3 = grp_mod.recognize(mc)
                if p3 is not None:
                    return p3, "v1.1_rescaled_groups"
        finally:
            mc.dispose()
    return None, "refused"


def run_rewriting_matrix(env):
    """Test 10 equivalent rewritings on a clean instance of each of the 3 classes (BPP, FL, TLS)."""
    results = {}

    # --- 1. BPP ---
    def make_bpp(mode):
        w = [6, 6, 6, 4, 4, 4]
        C, n, k = 10, 6, 4
        m = gp.Model(env=env)
        y = m.addVars(k, vtype="B", obj=1.0)
        x = m.addVars(n, k, vtype="B")
        scale = 3.0 if mode == "scale_rows" else 1.0
        for i in range(n):
            if mode == "ge_assign":
                m.addConstr(x.sum(i, "*") >= 1.0)
            else:
                m.addConstr(scale * x.sum(i, "*") == scale)
        for j in range(k):
            if mode == "flip_cap":
                m.addConstr(C * y[j] - gp.quicksum(w[i] * x[i, j] for i in range(n)) >= 0.0)
            else:
                m.addConstr(gp.quicksum(w[i] * x[i, j] for i in range(n)) <= C * y[j])
        if mode == "sym_L":
            for j in range(k - 1):
                m.addConstr(y[j] >= y[j + 1])
            for i in range(n):
                for j in range(k):
                    m.addConstr(x[i, j] <= y[j])
        elif mode == "sym_T":
            for j in range(k - 1):
                m.addConstr(y[j] >= y[j + 1])
            for i in range(n):
                for j in range(i + 1, k):
                    x[i, j].UB = 0.0
        elif mode == "obj_con":
            m.ObjCon = 5.0
        elif mode == "extra_side":
            m.addConstr(y[0] + y[1] >= 1.0)
        m.update()
        return m

    bpp_modes = ["base", "sym_L", "sym_T", "scale_rows", "flip_cap", "ge_assign", "obj_con", "extra_side"]
    results["bpp"] = {}
    for md in bpp_modes:
        m = make_bpp(md)
        v10 = pack_mod.recognize(m) is not None
        p11, tag11 = bpp_recognize_v11(m, env)
        results["bpp"][md] = {"v1.0": v10, "v1.1": p11 is not None, "tag": tag11}
        m.dispose()

    # --- 2. FL ---
    def make_fl(mode):
        n, mc = 4, 5
        f = [10.0, 12.0, 15.0, 20.0]
        c = np.array([[2.0, 5.0, 3.0, 8.0, 1.0], [4.0, 2.0, 6.0, 3.0, 9.0], [7.0, 3.0, 2.0, 5.0, 4.0], [1.0, 8.0, 5.0, 2.0, 6.0]])
        if mode == "zero_cost":
            c[0, 0] = 0.0
        m = gp.Model(env=env)
        y = m.addVars(n, vtype="B", obj=f)
        x = m.addVars(n, mc, ub=1.0)
        if mode == "quad_obj":
            for j in range(mc):
                m.addConstr(x.sum("*", j) == 1.0)
            for i in range(n):
                for j in range(mc):
                    m.addConstr(x[i, j] <= y[i])
            m.setObjective(
                gp.quicksum(f[i] * y[i] for i in range(n))
                + gp.quicksum(float(c[i, j]) * x[i, j] * x[i, j] for i in range(n) for j in range(mc))
            )
            m.update()
            return m
        z = m.addVars(n, mc, obj=c.ravel().tolist())
        sc = 2.0 if mode == "scale_rows_cones" else 1.0
        for j in range(mc):
            m.addConstr(sc * x.sum("*", j) == sc)
        for i in range(n):
            for j in range(mc):
                if mode == "flip_links_cones":
                    m.addConstr(y[i] - x[i, j] >= 0.0)
                    m.addQConstr(y[i] * z[i, j] - x[i, j] * x[i, j] >= 0.0)
                else:
                    m.addConstr(sc * x[i, j] <= sc * y[i])
                    m.addQConstr(sc * x[i, j] * x[i, j] <= sc * y[i] * z[i, j])
        if mode == "side_quota":
            m.addConstr(x[0, 0] + x[1, 0] >= 0.5)
        elif mode == "side_cap_all":
            for i in range(n):
                m.addConstr(x.sum(i, "*") <= 2.5)
        elif mode == "obj_con":
            m.ObjCon = 10.0
        m.update()
        return m

    fl_modes = ["base", "zero_cost", "quad_obj", "scale_rows_cones", "flip_links_cones", "side_quota", "side_cap_all", "obj_con"]
    results["fl"] = {}
    for md in fl_modes:
        m = make_fl(md)
        v10 = (loc_mod.recognize(m) is not None) or (grp_mod.recognize(m) is not None)
        p11, tag11 = fl_recognize_v11(m, env)
        results["fl"][md] = {"v1.0": v10, "v1.1": p11 is not None, "tag": tag11}
        m.dispose()

    # --- 3. TLS (on real tls2.cbf.gz) ---
    m_tls2 = tls303.Input(inputs.read("tls2.cbf.gz"))

    def make_tls(mode):
        w = gp.Model(env=env)
        nonneg = set()
        q_list = []
        for i in m_tls2.q:
            a, b, c_d = m_tls2.A[i : i + 3]
            u, v = a
            x = next(iter(c_d))
            nonneg.add(u); nonneg.add(v)
            q_list.append((x, u, v))
        if mode == "binary_selectors":
            cols = {}
            for j in range(m_tls2.n):
                if j in m_tls2.I:
                    cols[j] = w.addVar(lb=0.0, ub=1.0, vtype="B", obj=float(m_tls2.obj.get(j, 0)))
                else:
                    lb = 0.0 if j in nonneg else -gp.GRB.INFINITY
                    cols[j] = w.addVar(lb=lb, vtype="C", obj=float(m_tls2.obj.get(j, 0)))
        else:
            cols = {}
            for j in range(m_tls2.n):
                lb = 0.0 if j in nonneg else -gp.GRB.INFINITY
                cols[j] = w.addVar(lb=lb, vtype="I" if j in m_tls2.I else "C", obj=float(m_tls2.obj.get(j, 0)))
        for i, t_d in enumerate(m_tls2.dom):
            if t_d != "Q":
                row = m_tls2.A[i]
                # If binary_selectors, drop redundant explicit u >= 0 single-var rows
                if mode == "binary_selectors" and t_d == "L+" and len(row) == 1 and m_tls2.b[i] == 0:
                    only_j = next(iter(row))
                    if only_j in m_tls2.I and row[only_j] == 1:
                        continue
                expr = gp.LinExpr([float(a) for a in row.values()], [cols[j] for j in row])
                w.addLConstr(expr, {"L+": ">", "L-": "<", "L=": "="}[t_d], float(-m_tls2.b[i]))
        sc = 2.0 if mode == "scale_cones" else 1.0
        for x, u, v in q_list:
            if mode == "flip_cones":
                w.addQConstr(cols[u] * cols[v] - cols[x] * cols[x] >= 0.0)
            else:
                w.addQConstr(sc * cols[x] * cols[x] <= sc * cols[u] * cols[v])
        w.update()
        return w

    tls_modes = ["base", "binary_selectors", "scale_cones", "flip_cones"]
    results["tls"] = {}
    for md in tls_modes:
        m = make_tls(md)
        v10 = tls_s2.recognize(m) is not None
        v11 = tls_recognize_v11(m) is not None
        results["tls"][md] = {"v1.0": v10, "v1.1": v11}
        m.dispose()

    return results


def scan_squfl(env):
    """Verify v1.0 vs v1.1 on all 28 MINLPLib squfl instances (14 persp + 14 quadratic)."""
    hits = {"persp": {"v1.0": 0, "v1.1": 0, "n": 0}, "quadratic": {"v1.0": 0, "v1.1": 0, "n": 0}}
    panel, pzip = inputs.panel(), inputs.read("panel.zip")
    with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(io.BytesIO(pzip)) as z:
        for entry in panel:
            if entry["kind"] not in ("persp", "quadratic"):
                continue
            k = entry["kind"]
            hits[k]["n"] += 1
            fp = os.path.join(td, Path(entry["file"]).name)
            with open(fp, "wb") as out:
                out.write(z.read(entry["file"]))
            m = gp.read(fp, env=env)
            m.update()
            if loc_mod.recognize(m) is not None or grp_mod.recognize(m) is not None:
                hits[k]["v1.0"] += 1
            p11, _ = fl_recognize_v11(m, env)
            if p11 is not None:
                hits[k]["v1.1"] += 1
            m.dispose()
    return hits


def scan_cblib(env):
    """Scan all .mps / .mps.gz / .cbf.gz files in CBLIB_DIR."""
    stats = Counter()
    accepted = []
    near_miss = []
    if not os.path.isdir(CBLIB_DIR):
        return {"present": False}
    for root, _, files in os.walk(CBLIB_DIR):
        for fn in sorted(files):
            if not (fn.endswith(".mps") or fn.endswith(".mps.gz") or fn.endswith(".cbf.gz") or fn.endswith(".cbf")):
                continue
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, CBLIB_DIR)
            stats["total_files"] += 1
            if fn.endswith(".cbf.gz") or fn.endswith(".cbf"):
                try:
                    raw = open(fp, "rb").read()
                    if fn.endswith(".cbf"):
                        raw = gzip.compress(raw)
                    m = tls303.Input(raw)
                    stats["parsed_cbf"] += 1
                    try:
                        tls303.Plan(m)
                        stats["accepted_tls"] += 1
                        accepted.append(("tls_cbf", rel))
                    except Exception as e:
                        stats["rejected_cbf_plan"] += 1
                except Exception:
                    stats["rejected_cbf_parse"] += 1
            else:
                try:
                    m = gp.read(fp, env=env)
                    m.update()
                    stats["parsed_mps"] += 1
                    if m.NumQConstrs:
                        stats["mps_with_qconstrs"] += 1
                    if tls_recognize_v11(m) is not None:
                        stats["accepted_tls_mps"] += 1
                        accepted.append(("tls_mps", rel))
                    p_fl, tag_fl = fl_recognize_v11(m, env)
                    if p_fl is not None:
                        stats["accepted_fl_mps"] += 1
                        accepted.append((tag_fl, rel))
                    m.dispose()
                except Exception:
                    stats["rejected_mps_read"] += 1
    return {
        "present": True,
        "stats": dict(stats),
        "accepted": accepted[:40],
        "n_accepted": len(accepted),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = clock()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        rewrites = run_rewriting_matrix(env)
        squfl_r305 = scan_squfl(env)
        cblib = scan_cblib(env)
    out = {
        "elapsed_s": round(clock() - t0, 3),
        "rewrites": rewrites,
        "squfl_r305_28": squfl_r305,
        "cblib_scan": cblib,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
