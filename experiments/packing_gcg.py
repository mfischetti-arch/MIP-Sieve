"""Bin packing, first panel: branch-and-price of GCG 3.6 against SCIP 9.1 on the assignment model and on the network.

All three methods run in one environment (PyGCGOpt 0.4.0 with GCG 3.6, PySCIPOpt 5.2.1 with SCIP 9.1), each case in a
process of its own. Recognition and recovery use numpy and scipy only. Every solution is checked in the original rows.
"""
import argparse
import hashlib
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from scipy import sparse

import inputs

ARMS = ["SCIP_Native", "GCG_Default", "SCIP_ArcFlow"]


def build_instance_list():
    items = []
    panel = inputs.panel()
    for idx, entry in enumerate(panel):
        if entry["kind"] in ("plain", "L", "T"):
            items.append({
                "id": f"r305_{entry['kind']}:{Path(entry['source']).name}",
                "split": "dev_panel",
                "form": entry["kind"],
                "file": entry["file"],
                "sha": entry["sha"],
                "panel_idx": idx,
            })
    inp346 = inputs.packing20()
    for row in inp346:
        for form in ("L", "T"):
            items.append({
                "id": f"r346_{form}:{row['key']}",
                "split": "test_r346",
                "form": form,
                "key": row["key"],
                "text": row["text"],
                "sha": row["sha"],
            })
    assert len(items) == 84, f"Expected 84 BPP models, got {len(items)}"
    return items


def write_ordered_bpp_lp(lp_path, text, form):
    """Exact L and T BPP model writer (identical to packing_first.build_ordered_bpp_model)."""
    n, C, *w = map(int, text.split())
    assert len(w) == n and 0 < min(w) <= max(w) <= C
    free = []
    for a in sorted(w, reverse=True):
        _, j = min(((v - a, j) for j, v in enumerate(free) if v >= a), default=(0, len(free)))
        if j == len(free):
            free.append(C)
        free[j] -= a
    k = len(free)
    lines = ["Minimize\n obj: " + " + ".join(f"y_{j}" for j in range(k)) + "\nSubject To\n"]
    for i in range(n):
        lines.append(f" it_{i}: " + " + ".join(f"x_{i}_{j}" for j in range(k)) + " = 1\n")
    for j in range(k):
        terms = " + ".join(f"{w[i]} x_{i}_{j}" for i in range(n))
        lines.append(f" cap_{j}: {terms} - {C} y_{j} <= 0\n")
    for j in range(k - 1):
        lines.append(f" ord_{j}: y_{j} - y_{j+1} >= 0\n")
    if form == "L":
        for i in range(n):
            for j in range(k):
                lines.append(f" lnk_{i}_{j}: x_{i}_{j} - y_{j} <= 0\n")
    elif form != "T":
        raise ValueError(form)
    lines.append("Bounds\n")
    if form == "T":
        for i in range(n):
            for j in range(i + 1, k):
                lines.append(f" x_{i}_{j} = 0\n")
    lines.append("Binaries\n")
    vnames = [f"y_{j}" for j in range(k)] + [f"x_{i}_{j}" for i in range(n) for j in range(k)]
    for p in range(0, len(vnames), 16):
        lines.append(" " + " ".join(vnames[p:p + 16]) + "\n")
    lines.append("End\n")
    with open(lp_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def materialize_problem(item, panel_zip_bytes, tmpdir):
    if item["split"] == "dev_panel":
        with zipfile.ZipFile(io.BytesIO(panel_zip_bytes)) as z:
            raw = z.read(item["file"])
        assert hashlib.sha256(raw).hexdigest() == item["sha"]
        fp = os.path.join(tmpdir, f"p_{item['panel_idx']}.mps")
        with open(fp, "wb") as f:
            f.write(raw)
        return fp
    fp = os.path.join(tmpdir, f"p_{hashlib.sha1(item['id'].encode()).hexdigest()[:12]}.lp")
    write_ordered_bpp_lp(fp, item["text"], item["form"])
    return fp


def extract_matrix_from_scip(scip_model):
    """Extract canonical (A_csr, sense, rhs, obj, lb, ub, vtype, var_names) from a SCIP model."""
    vlist = scip_model.getVars()
    nvars = len(vlist)
    vname_to_idx = {v.name: i for i, v in enumerate(vlist)}
    c_vec = np.array([float(v.getObj()) for v in vlist], dtype=np.float64)
    lb_vec = np.array([float(v.getLbOriginal()) for v in vlist], dtype=np.float64)
    ub_vec = np.array([float(v.getUbOriginal()) for v in vlist], dtype=np.float64)
    vmap = {"BINARY": "B", "INTEGER": "I", "IMPLINT": "I", "CONTINUOUS": "C"}
    t_vec = np.array([vmap[v.vtype()] for v in vlist])

    rows_idx = []
    cols_idx = []
    vals_data = []
    senses = []
    rhss = []
    r_i = 0
    for cons in scip_model.getConss():
        vals = scip_model.getValsLinear(cons)
        lhs = float(scip_model.getLhs(cons))
        rhs = float(scip_model.getRhs(cons))
        has_lhs = lhs > -1e19
        has_rhs = rhs < 1e19
        if has_lhs and has_rhs and abs(lhs - rhs) <= 1e-12:
            for vn, coef in vals.items():
                if coef != 0.0:
                    rows_idx.append(r_i)
                    cols_idx.append(vname_to_idx[vn])
                    vals_data.append(float(coef))
            senses.append("=")
            rhss.append(rhs)
            r_i += 1
        else:
            if has_rhs:
                for vn, coef in vals.items():
                    if coef != 0.0:
                        rows_idx.append(r_i)
                        cols_idx.append(vname_to_idx[vn])
                        vals_data.append(float(coef))
                senses.append("<")
                rhss.append(rhs)
                r_i += 1
            if has_lhs:
                for vn, coef in vals.items():
                    if coef != 0.0:
                        rows_idx.append(r_i)
                        cols_idx.append(vname_to_idx[vn])
                        vals_data.append(float(coef))
                senses.append(">")
                rhss.append(lhs)
                r_i += 1

    A = sparse.csr_matrix((vals_data, (rows_idx, cols_idx)), shape=(r_i, nvars), dtype=np.float64)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    return A, np.array(senses), np.array(rhss, dtype=np.float64), c_vec, lb_vec, ub_vec, t_vec, [v.name for v in vlist]


def verify_original_numpy(A, s, b, c, l, u, t, x_vec, tol_lin=1e-5, tol_int=1e-5):
    if x_vec is None or x_vec.shape != c.shape or not np.isfinite(x_vec).all():
        return False, None, None, None, None
    max_bnd = float(max(np.max(np.maximum(0.0, l - x_vec)), np.max(np.maximum(0.0, x_vec - u))))
    int_mask = np.isin(t, ["B", "I"])
    max_int = float(np.max(np.abs(x_vec[int_mask] - np.rint(x_vec[int_mask])))) if np.any(int_mask) else 0.0
    resid = A @ x_vec - b
    vio_le = np.maximum(0.0, resid[s == "<"]) if np.any(s == "<") else np.array([0.0])
    vio_ge = np.maximum(0.0, -resid[s == ">"]) if np.any(s == ">") else np.array([0.0])
    vio_eq = np.abs(resid[s == "="]) if np.any(s == "=") else np.array([0.0])
    max_lin = float(max(np.max(vio_le), np.max(vio_ge), np.max(vio_eq)))
    ex_obj = float(c @ x_vec)
    ok = (max_lin <= tol_lin) and (max_bnd <= tol_lin) and (max_int <= tol_int)
    return ok, max_lin, max_bnd, max_int, ex_obj


def recognize_bpp_numpy(A, s, b, c, l, u, t):
    """Pure numpy/scipy invocation of packing.plain and packing.ordered (identical to packing.recognize)."""
    # Only the pieces of packing.py that use numpy, with no Gurobi installation
    import types
    if "gurobipy" not in sys.modules:
        sys.modules["gurobipy"] = types.ModuleType("gurobipy")
    from mip_sieve import packing as pack_mod

    # Direct plain check first
    flow = pack_mod.plain(A, s, b, c, l, u, t)
    if flow is not None:
        return "plain", flow, None
    # Ordered check (L / T)
    plan = pack_mod.ordered(A, s, b, c, l, u, t)
    if plan is None:
        return "refused", None, None
    # Strip extra rows & unfix columns, then build arc-flow via plain()
    keep_mask = np.ones(A.shape[0], dtype=bool)
    keep_mask[list(plan.drop)] = False
    u_core = u.copy()
    u_core[list(plan.unfix)] = 1.0
    A_core = A[keep_mask].tocsr()
    A_core.sum_duplicates()
    A_core.eliminate_zeros()
    A_core.sort_indices()
    flow = pack_mod.plain(A_core, s[keep_mask], b[keep_mask], c, l, u_core, t)
    if flow is None:
        return "arc_overflow", None, plan
    return "ordered", flow, plan


def set_common_scip_params(m, tl, seed):
    m.hideOutput()
    m.setRealParam("limits/time", max(0.0, float(tl)))
    m.setRealParam("limits/gap", 0.0)
    m.setRealParam("limits/absgap", 0.0)
    m.setIntParam("randomization/randomseedshift", int(seed))
    for pname, pval in [("parallel/maxnthreads", 1), ("lp/threads", 1)]:
        try:
            m.setIntParam(pname, pval)
        except Exception:
            pass


def run_child_arm(prob_path, arm, seed, tl, out_json, pin_core):
    os.sched_setaffinity(0, {int(pin_core)})
    t0 = clock()
    rec = {
        "arm": arm,
        "route": arm,
        "seed": int(seed),
        "status": "ERROR",
        "sol_count": 0,
        "exact_obj": None,
        "bound": None,
        "nodes": 0,
        "n_decomps": None,
        "t_recog_s": 0.0,
        "t_build_s": 0.0,
        "t_solve_s": 0.0,
        "t_recover_s": 0.0,
        "t_total_incl_s": 0.0,
        "orig_ok": None,
        "max_lin_vio": None,
        "max_bnd_vio": None,
        "max_int_vio": None,
        "rec_err": None,
        "solver_ver": None,
    }
    try:
        if arm == "GCG_Default":
            import pygcgopt as gcg
            gm = gcg.Model()
            rec["solver_ver"] = f"GCG_pygcgopt_{gcg.__version__}_SCIP_{gm.version()}"
            tb0 = clock()
            gm.hideOutput()
            gm.readProblem(prob_path)
            rec["t_build_s"] = round(clock() - tb0, 6)
            set_common_scip_params(gm, max(0.0, tl - rec["t_build_s"]), seed)
            ts0 = clock()
            gm.optimize()
            rec["t_solve_s"] = round(clock() - ts0, 6)
            rec["status"] = str(gm.getStatus())
            rec["nodes"] = int(gm.getNNodes())
            try:
                rec["n_decomps"] = int(len(gm.listDecompositions()))
            except Exception:
                rec["n_decomps"] = None
            try:
                b = float(gm.getDualbound())
                if math.isfinite(b) and abs(b) < 1e19:
                    rec["bound"] = b
            except Exception:
                pass
            sols = gm.getSols()
            rec["sol_count"] = len(sols)
            if sols:
                trc0 = clock()
                sol = gm.getBestSol()
                # Extract original variable values by name
                vmap = {v.name: float(gm.getSolVal(sol, v)) for v in gm.getVars()}
                rec["sol_by_name"] = vmap
                rec["t_recover_s"] = round(clock() - trc0, 6)
            rec["t_total_incl_s"] = round(clock() - t0, 6)

        elif arm == "SCIP_Native":
            import pyscipopt as scip
            sm = scip.Model()
            rec["solver_ver"] = f"SCIP_{sm.version()}_pyscipopt_{scip.__version__}"
            tb0 = clock()
            sm.hideOutput()
            sm.readProblem(prob_path)
            rec["t_build_s"] = round(clock() - tb0, 6)
            set_common_scip_params(sm, max(0.0, tl - rec["t_build_s"]), seed)
            ts0 = clock()
            sm.optimize()
            rec["t_solve_s"] = round(clock() - ts0, 6)
            rec["status"] = str(sm.getStatus())
            rec["nodes"] = int(sm.getNNodes())
            try:
                b = float(sm.getDualbound())
                if math.isfinite(b) and abs(b) < 1e19:
                    rec["bound"] = b
            except Exception:
                pass
            sols = sm.getSols()
            rec["sol_count"] = len(sols)
            if sols:
                trc0 = clock()
                sol = sm.getBestSol()
                rec["sol_by_name"] = {v.name: float(sm.getSolVal(sol, v)) for v in sm.getVars()}
                rec["t_recover_s"] = round(clock() - trc0, 6)
            rec["t_total_incl_s"] = round(clock() - t0, 6)

        elif arm == "SCIP_ArcFlow":
            import pyscipopt as scip
            # 1) Read original problem & extract canonical matrix
            sm_orig = scip.Model()
            rec["solver_ver"] = f"SCIP_{sm_orig.version()}_pyscipopt_{scip.__version__}"
            sm_orig.hideOutput()
            sm_orig.readProblem(prob_path)
            tr0 = clock()
            A, s, b, c, l, u, t, vnames = extract_matrix_from_scip(sm_orig)
            tag, flow, plan = recognize_bpp_numpy(A, s, b, c, l, u, t)
            rec["t_recog_s"] = round(clock() - tr0, 6)

            if flow is not None:
                rec["route"] = f"arc_flow:{tag}"
                tb0 = clock()
                af = scip.Model()
                af.hideOutput()
                # Build exact ArcModel in SCIP (matching packing.ArcModel.apply)
                n_dem = len(flow.items)
                n_bal = flow.source - 1  # nodes 1..source-1
                n_act = len(flow.minactive)
                dem_terms = [[] for _ in range(n_dem)]
                bal_terms = [[] for _ in range(flow.source)]  # index 1..source-1 used
                act_terms = [[] for _ in range(n_act)]
                bin_terms = []
                arc_vars = []
                k_bins = len(flow.z)
                for idx_a, (start, end, h, num, g) in enumerate(flow.arcs):
                    obj_a = 0.0
                    ub_a = k_bins
                    if start == flow.source:
                        obj_a += float(flow.price)
                    if num:
                        ub_a = min(ub_a, len(flow.items[h]) // num)
                    if g >= 0:
                        obj_a += float(flow.fees[g])
                    v = af.addVar(name=f"a{idx_a}", vtype="I", lb=0.0, ub=float(ub_a), obj=obj_a)
                    arc_vars.append(v)
                    if start == flow.source:
                        bin_terms.append(v)
                    else:
                        bal_terms[start].append((1.0, v))
                    if end:
                        bal_terms[end].append((-1.0, v))
                    if num:
                        dem_terms[h].append((float(num), v))
                    if g >= 0:
                        act_terms[g].append(v)
                for h in range(n_dem):
                    af.addCons(scip.quicksum(coef * v for coef, v in dem_terms[h]) == float(len(flow.items[h])))
                for node in range(1, flow.source):
                    if bal_terms[node]:
                        af.addCons(scip.quicksum(coef * v for coef, v in bal_terms[node]) == 0.0)
                for g in range(n_act):
                    af.addCons(scip.quicksum(act_terms[g]) >= float(flow.minactive[g]))
                af.addCons(scip.quicksum(bin_terms) >= float(flow.minbins))
                af.addCons(scip.quicksum(bin_terms) <= float(k_bins))
                rec["t_build_s"] = round(clock() - tb0, 6)
                rec["n_arcs"] = len(flow.arcs)
                rem_tl = max(0.0, tl - (clock() - t0))
                set_common_scip_params(af, rem_tl, seed)
                ts0 = clock()
                if rem_tl > 0.0:
                    af.optimize()
                rec["t_solve_s"] = round(clock() - ts0, 6)
                rec["status"] = str(af.getStatus())
                rec["nodes"] = int(af.getNNodes())
                try:
                    bd = float(af.getDualbound())
                    if math.isfinite(bd) and abs(bd) < 1e19:
                        rec["bound"] = bd
                except Exception:
                    pass
                sols = af.getSols()
                rec["sol_count"] = len(sols)
                if sols:
                    trc0 = clock()
                    from mip_sieve import packing as pack_mod
                    sol = af.getBestSol()
                    x_arc = np.array([float(af.getSolVal(sol, v)) for v in arc_vars], dtype=np.float64)
                    vec = pack_mod.ArcModel.restore(x_arc, flow, None, len(vnames))
                    if vec is not None and plan is not None:
                        vec = plan.lift(vec)
                    if vec is not None:
                        rec["sol_by_name"] = {vn: float(val) for vn, val in zip(vnames, vec)}
                    else:
                        rec["rec_err"] = "restore_or_lift_returned_None"
                    rec["t_recover_s"] = round(clock() - trc0, 6)
            else:
                # Fallback to SCIP Native on arc overflow / refusal
                rec["route"] = f"arc_fallback_scip_native:{tag}"
                rem_tl = max(0.0, tl - (clock() - t0))
                set_common_scip_params(sm_orig, rem_tl, seed)
                ts0 = clock()
                if rem_tl > 0.0:
                    sm_orig.optimize()
                rec["t_solve_s"] = round(clock() - ts0, 6)
                rec["status"] = str(sm_orig.getStatus())
                rec["nodes"] = int(sm_orig.getNNodes())
                try:
                    bd = float(sm_orig.getDualbound())
                    if math.isfinite(bd) and abs(bd) < 1e19:
                        rec["bound"] = bd
                except Exception:
                    pass
                sols = sm_orig.getSols()
                rec["sol_count"] = len(sols)
                if sols:
                    trc0 = clock()
                    sol = sm_orig.getBestSol()
                    rec["sol_by_name"] = {v.name: float(sm_orig.getSolVal(sol, v)) for v in sm_orig.getVars()}
                    rec["t_recover_s"] = round(clock() - trc0, 6)
            rec["t_total_incl_s"] = round(clock() - t0, 6)
        else:
            raise ValueError(arm)
    except Exception as exc:
        rec["status"] = "EXCEPTION"
        rec["rec_err"] = f"{type(exc).__name__}: {exc}"
        rec["t_total_incl_s"] = round(clock() - t0, 6)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rec, f, allow_nan=False)
    sys.stdout.flush()
    os._exit(0)


def check_all84_recognition():
    """Verify pure-SCIP/numpy recognizer gives the same recognition and network counts as packing_first.py on all 84 models."""
    import pyscipopt as scip
    items = build_instance_list()
    panel_zip_bytes = inputs.read("panel.zip")
    counts = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for it in items:
            fp = materialize_problem(it, panel_zip_bytes, tmpdir)
            sm = scip.Model()
            sm.hideOutput()
            sm.readProblem(fp)
            A, s, b, c, l, u, tv, _ = extract_matrix_from_scip(sm)
            tag, flow, _ = recognize_bpp_numpy(A, s, b, c, l, u, tv)
            key = f"{it['form']}:{tag}:{'arc' if flow is not None else 'fb'}"
            counts[key] = counts.get(key, 0) + 1
            os.remove(fp)
    print("CHECK_84_RECOG:", json.dumps(counts, sort_keys=True), flush=True)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--prob-path")
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json")
    ap.add_argument("--pin-core", type=int, default=0)

    ap.add_argument("--check84", action="store_true")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.child:
        run_child_arm(args.prob_path, args.arm, args.seed, args.tl, args.out_json, args.pin_core)
        return
    if args.check84:
        check_all84_recognition()
        return

    import pyscipopt as scip

    avail = sorted(os.sched_getaffinity(0))
    pin = avail[args.core % len(avail)]
    os.sched_setaffinity(0, {pin})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"fup4_s{args.slot:02d}_affinity.json"), "w", encoding="utf-8") as f:
        json.dump({"slot": args.slot, "pid": os.getpid(), "host": socket.gethostname(), "avail": avail, "mask": aff, "ok": aff == [pin]}, f)

    items = build_instance_list()
    if args.smoke:
        # 3 representative models: 1 plain, 1 L, 1 T
        my_items = [(0, items[0]), (20, items[20]), (32, items[32])]
        tl = 15.0
    else:
        my_items = [(i, it) for i, it in enumerate(items) if i % args.n_slots == args.slot]
        tl = args.tl

    panel_zip_bytes = inputs.read("panel.zip")

    out_path = os.path.join(args.out_dir, f"fup4_s{args.slot:02d}.jsonl")
    with tempfile.TemporaryDirectory() as tmpdir, open(out_path, "w", encoding="utf-8") as fout:
        for inst_idx, it in my_items:
            fp = materialize_problem(it, panel_zip_bytes, tmpdir)
            # Extract original matrix ONCE in parent to verify every arm's recovered solution identically
            sm_ref = scip.Model()
            sm_ref.hideOutput()
            sm_ref.readProblem(fp)
            A, s, b, c, l, u, tv, vnames = extract_matrix_from_scip(sm_ref)
            orig_dims = [int(A.shape[1]), int(A.shape[0]), int(A.nnz)]

            shift = inst_idx % len(ARMS)
            arm_order = ARMS[shift:] + ARMS[:shift]
            runs = []
            for arm in arm_order:
                cjson = os.path.join(tmpdir, f"res_{inst_idx}_{arm}.json")
                if os.path.exists(cjson):
                    os.remove(cjson)
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--child",
                    "--prob-path", fp,
                    "--arm", arm,
                    "--seed", "0",
                    "--tl", str(tl),
                    "--out-json", cjson,
                    "--pin-core", str(pin),
                ]
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                tw0 = clock()
                try:
                    proc = subprocess.run(cmd, env=env, timeout=tl + 60.0, capture_output=True)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    rc = -999
                wall_sub = clock() - tw0
                if os.path.exists(cjson):
                    r = json.load(open(cjson, encoding="utf-8"))
                    os.remove(cjson)
                else:
                    r = {
                        "arm": arm,
                        "route": arm,
                        "seed": 0,
                        "status": f"CRASH_rc{rc}" if rc != -999 else "SUBPROC_TIMEOUT",
                        "sol_count": 0,
                        "exact_obj": None,
                        "bound": None,
                        "nodes": 0,
                        "n_decomps": None,
                        "t_recog_s": 0.0,
                        "t_build_s": 0.0,
                        "t_solve_s": round(wall_sub, 6),
                        "t_recover_s": 0.0,
                        "t_total_incl_s": round(wall_sub, 6),
                        "orig_ok": False,
                        "rec_err": f"child_rc={rc}",
                    }
                # Verify solution in pure numpy against exact original matrix
                sol_map = r.pop("sol_by_name", None)
                if sol_map is not None:
                    x_vec = np.array([sol_map.get(vn, 0.0) for vn in vnames], dtype=np.float64)
                    ok, ml, mb, mi, ex_obj = verify_original_numpy(A, s, b, c, l, u, tv, x_vec)
                    r["orig_ok"] = ok
                    r["max_lin_vio"] = ml
                    r["max_bnd_vio"] = mb
                    r["max_int_vio"] = mi
                    r["exact_obj"] = ex_obj
                elif r.get("sol_count", 0) > 0 and r.get("orig_ok") is None:
                    r["orig_ok"] = False

                bd = r.get("bound")
                ex = r.get("exact_obj")
                st_opt = (r.get("status") == "optimal")
                rel_gap = None
                if ex is not None and bd is not None:
                    rel_gap = (ex - bd) / max(1e-10, abs(ex))
                r["rel_gap_rec"] = rel_gap
                r["closed_strict"] = bool(
                    st_opt
                    and r.get("orig_ok") is True
                    and ex is not None
                    and bd is not None
                    and bd <= ex + 1e-4 * max(1.0, abs(ex))
                    and (rel_gap is not None and rel_gap <= 1e-4)
                    and r["t_total_incl_s"] <= tl + 1e-3
                )
                r["t_eval_tl_s"] = round(min(tl, r["t_total_incl_s"]) if r["closed_strict"] else tl, 6)
                runs.append(r)

            os.remove(fp)
            rec = {
                "inst_idx": inst_idx,
                "id": it["id"],
                "split": it["split"],
                "form": it["form"],
                "orig_dims": orig_dims,
                "host": socket.gethostname(),
                "slot": args.slot,
                "mask": aff,
                "tl": tl,
                "runs": runs,
            }
            fout.write(json.dumps(rec, allow_nan=False) + "\n")
            fout.flush()
            if args.smoke:
                print(
                    f"[SMOKE GCG] {it['id']}: "
                    + " | ".join(
                        f"{r['arm']}({r['route']}):st={r['status']},ok={r['orig_ok']},cl={r['closed_strict']},obj={r['exact_obj']},dec={r.get('n_decomps')},t={r['t_total_incl_s']:.2f}s"
                        for r in runs
                    ),
                    flush=True,
                )
            else:
                print(f"[FUP4 s{args.slot:02d}] {it['id']} done", flush=True)
    print(f"[FUP4 s{args.slot:02d}] COMPLETE ({len(my_items)} models)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
