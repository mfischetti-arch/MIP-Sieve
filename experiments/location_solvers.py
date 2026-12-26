"""The 30 KG inputs with Xpress 10.0.0 and SCIP 10.0.2, three seeds, one thread. No Gurobi here.

Every opening vector is completed in closed form and checked against all the original constraints.
SCIP sometimes crashed in long processes: location_scip.py runs each case in a process of its own, and the paper uses that.
"""
import argparse
import ctypes
import io
import json
import math
import os
import socket
import tempfile
import zipfile
from time import perf_counter as clock

import numpy as np
import inputs
from mip_sieve.facility import choose_lambdas, tangent_h

SEEDS = [0, 1, 2]


def read_kg_raw(raw):
    header, shape, *lines = raw.decode("ascii").strip().splitlines()
    assert header.startswith("FILE:") and list(map(int, shape.split())) == [250, 250, 0]
    a = np.asarray([list(map(int, l.split())) for l in lines], dtype=np.float64)
    assert a.shape == (250, 252) and np.array_equal(a[:, 0], np.arange(1, 251)) and a.min() >= 0
    return a[:, 1], a[:, 2:]


def lift_and_verify_kg(f, c, y_raw):
    """Exact closed-form lifting + full verification against original perspective model."""
    y = np.rint(np.asarray(y_raw, dtype=np.float64))
    if y.shape != (len(f),) or not np.isin(y, [0.0, 1.0]).all() or not y.any():
        return False, None, "invalid binary y"
    if np.max(np.abs(y - y_raw)) > 1e-4:
        return False, None, "nonintegral y"
    free = (c == 0.0) & (y[:, None] == 1.0)
    use = free.any(axis=0)
    x = np.zeros_like(c)
    if use.any():
        x[free.argmax(axis=0)[use], np.flatnonzero(use)] = 1.0
    if (~use).any():
        cp = c[:, ~use]
        w = y[:, None] / np.where(cp > 0.0, cp, np.inf)
        x[:, ~use] = w / w.sum(axis=0)
    z = x * x
    vio = float(max(
        np.max(np.abs(x.sum(axis=0) - 1.0)),
        np.max(x - y[:, None]),
        np.max(x * x - z * y[:, None]),
        float(-x.min()),
        float(-z.min()),
    ))
    exact_obj = float(np.dot(f, y) + np.sum(c * z))
    return (vio <= 1e-5), exact_obj, (None if vio <= 1e-5 else f"vio={vio}")


def write_kg_perspective_lp(lp_path, f, c):
    n, m = c.shape
    with open(lp_path, "w", encoding="ascii") as out:
        out.write("Minimize\n obj:\n")
        terms = [f" {f[i]:+.17g} y{i}" for i in range(n) if f[i] != 0.0]
        for i in range(n):
            for j in range(m):
                if c[i, j] != 0.0:
                    terms.append(f" {c[i,j]:+.17g} z{i}_{j}")
        for k in range(0, len(terms), 8):
            out.write("".join(terms[k : k + 8]) + "\n")
        out.write("Subject To\n")
        for j in range(m):
            out.write(f" d{j}: " + " + ".join(f"x{i}_{j}" for i in range(n)) + " = 1\n")
        for i in range(n):
            for j in range(m):
                out.write(f" l{i}_{j}: x{i}_{j} - y{i} <= 0\n")
        for i in range(n):
            for j in range(m):
                out.write(f" q{i}_{j}: [ x{i}_{j} ^2 - y{i} * z{i}_{j} ] <= 0\n")
        out.write("Bounds\n")
        for i in range(n):
            for j in range(m):
                out.write(f" 0 <= x{i}_{j} <= 1\n")
                out.write(f" 0 <= z{i}_{j}\n")
        out.write("Binary\n " + " ".join(f"y{i}" for i in range(n)) + "\nEnd\n")


def write_kg_projected_lp(lp_path, f, c, tangents_k=0):
    n, m = c.shape
    with open(lp_path, "w", encoding="ascii") as out:
        out.write("Minimize\n obj:\n")
        terms = [f" {f[i]:+.17g} y{i}" for i in range(n) if f[i] != 0.0]
        cust_info = []
        for j in range(m):
            col = c[:, j]
            paid = np.flatnonzero(col > 0)
            free = np.flatnonzero(col == 0)
            if not len(paid):
                continue
            b = float(col[paid].min())
            a = b / col[paid]
            terms.append(f" {b:+.17g} t{j}")
            cust_info.append((j, col, paid, free, b, a))
        for k in range(0, len(terms), 8):
            out.write("".join(terms[k : k + 8]) + "\n")
        out.write("Subject To\n")
        out.write(" one: " + " + ".join(f"y{i}" for i in range(n)) + " >= 1\n")
        t_cnt = 0
        for j, col, paid, free, b, a in cust_info:
            out.write(f" s{j}: s{j} " + " ".join(f"{-float(av):+.17g} y{int(i)}" for av, i in zip(a, paid)) + " = 0\n")
            if len(free):
                out.write(f" rf{j}: r{j} + " + " + ".join(f"y{int(i)}" for i in free) + " >= 1\n")
                out.write(f" q{j}: [ r{j} ^2 - s{j} * t{j} ] <= 0\n")
            else:
                out.write(f" q{j}: [ - s{j} * t{j} ] <= -1\n")
            if tangents_k > 0:
                for lam in choose_lambdas(col[paid], k=tangents_k):
                    h = tangent_h(col, lam)
                    out.write(
                        f" tg{t_cnt}: {b:.17g} t{j} "
                        + " ".join(f"{float(h[i]):+.17g} y{i}" for i in range(n) if h[i] != 0.0)
                        + f" >= {2.0 * lam:.17g}\n"
                    )
                    t_cnt += 1
        out.write("Bounds\n")
        for j, col, paid, free, b, a in cust_info:
            if len(free):
                out.write(f" 0 <= s{j} <= {float(a.sum()):.17g}\n")
                out.write(f" 0 <= t{j} <= {float(1.0 / a.min()):.17g}\n")
                out.write(f" 0 <= r{j} <= 1\n")
            else:
                out.write(f" {float(a.min()):.17g} <= s{j} <= {float(a.sum()):.17g}\n")
                out.write(f" {float(1.0 / a.sum()):.17g} <= t{j} <= {float(1.0 / a.min()):.17g}\n")
        out.write("Binary\n " + " ".join(f"y{i}" for i in range(n)) + "\nEnd\n")
    return t_cnt


def run_xpress_kg(lib, f, c, arm, seed, tl, tmpdir):
    t0 = clock()
    lp_path = os.path.join(tmpdir, f"kg_{arm}_{seed}.lp")
    n_tang = 0
    if arm == "Perspective":
        write_kg_perspective_lp(lp_path, f, c)
    elif arm == "Projected":
        write_kg_projected_lp(lp_path, f, c, tangents_k=0)
    elif arm == "Projected_Tang1":
        n_tang = write_kg_projected_lp(lp_path, f, c, tangents_k=1)
    else:
        raise ValueError(arm)
    t_write = clock() - t0
    prob = ctypes.c_void_p()
    assert lib.XPRScreateprob(ctypes.byref(prob)) == 0
    try:
        tb0 = clock()
        lib.XPRSsetintcontrol(prob, 8035, 0)  # OUTPUTLOG
        lib.XPRSsetintcontrol(prob, 8278, 1)  # THREADS
        lib.XPRSsetintcontrol(prob, 8328, int(seed))  # RANDOMSEED
        rc = lib.XPRSreadprob(prob, lp_path.encode(), b"")
        assert rc == 0, f"XPRSreadprob rc={rc}"
        t_load = clock() - tb0
        rem = max(0.0, tl - (t_write + t_load) if arm != "Perspective" else tl)
        lib.XPRSsetdblcontrol(prob, 7158, ctypes.c_double(rem))
        ts0 = clock()
        if rem > 0.0:
            lib.XPRSmipoptimize(prob, b"")
        t_solve = clock() - ts0
        mipst = ctypes.c_int()
        nodes = ctypes.c_int()
        nsols = ctypes.c_int()
        ncols = ctypes.c_int()
        objv = ctypes.c_double()
        bdbv = ctypes.c_double()
        lib.XPRSgetintattrib(prob, 1011, ctypes.byref(mipst))
        lib.XPRSgetintattrib(prob, 1013, ctypes.byref(nodes))
        lib.XPRSgetintattrib(prob, 1017, ctypes.byref(nsols))
        lib.XPRSgetintattrib(prob, 1018, ctypes.byref(ncols))
        lib.XPRSgetdblattrib(prob, 2003, ctypes.byref(objv))
        lib.XPRSgetdblattrib(prob, 2004, ctypes.byref(bdbv))
        bound = float(bdbv.value) if math.isfinite(bdbv.value) and abs(bdbv.value) < 1e30 else None
        raw_obj = float(objv.value) if nsols.value > 0 else None
        tr0 = clock()
        ok_v, ex_obj, err = (None, None, None)
        if nsols.value > 0:
            n_c = ncols.value
            sol_arr = (ctypes.c_double * n_c)()
            lib.XPRSgetmipsol(prob, sol_arr, None)
            name_buf = ctypes.create_string_buffer(n_c * 24 + 8192)
            assert lib.XPRSgetnames(prob, 2, name_buf, 0, n_c - 1) == 0
            names = name_buf.raw.split(b"\x00")[:n_c]
            y_vec = np.zeros(len(f), dtype=np.float64)
            for k_c, nm in enumerate(names):
                s_nm = nm.decode("ascii")
                if s_nm.startswith("y") and "_" not in s_nm:
                    y_vec[int(s_nm[1:])] = float(sol_arr[k_c])
            ok_v, ex_obj, err = lift_and_verify_kg(f, c, y_vec)
        t_rec = clock() - tr0
    finally:
        lib.XPRSdestroyprob(prob)
        if os.path.exists(lp_path):
            os.remove(lp_path)
    tot = (t_solve + t_rec) if arm == "Perspective" else (t_write + t_load + t_solve + t_rec)
    closed = (mipst.value == 6) and (ok_v is True) and (tot <= tl + 1e-6)
    return {
        "engine": "xpress10",
        "arm": arm,
        "seed": seed,
        "n_tang": n_tang,
        "status": int(mipst.value),
        "raw_obj": raw_obj,
        "exact_obj": ex_obj,
        "bound": bound,
        "nodes": float(nodes.value),
        "t_build_s": round(t_write + t_load, 6),
        "t_solve_s": round(t_solve, 6),
        "t_recover_s": round(t_rec, 6),
        "t_total_incl_s": round(tot, 6),
        "t_eval_tl_s": round(min(tl, tot) if closed else tl, 6),
        "closed_within_tl": closed,
        "orig_ok": ok_v,
        "err": err,
    }


def run_scip_kg(f, c, arm, seed, tl):
    import pyscipopt as scip
    n, m = c.shape
    t0 = clock()
    sm = scip.Model()
    sm.hideOutput()
    sm.setIntParam("randomization/randomseedshift", int(seed))
    sm.setIntParam("parallel/maxnthreads", 1)
    y = [sm.addVar(name=f"y{i}", vtype="B", obj=float(f[i])) for i in range(n)]
    if arm == "Perspective":
        x = [[sm.addVar(lb=0.0, ub=1.0) for j in range(m)] for i in range(n)]
        z = [[sm.addVar(lb=0.0, obj=float(c[i, j])) for j in range(m)] for i in range(n)]
        for j in range(m):
            sm.addCons(scip.quicksum(x[i][j] for i in range(n)) == 1.0)
        for i in range(n):
            yi = y[i]
            for j in range(m):
                sm.addCons(x[i][j] <= yi)
                sm.addCons(x[i][j] * x[i][j] <= yi * z[i][j])
    elif arm == "Projected":
        sm.addCons(scip.quicksum(y) >= 1.0)
        for j in range(m):
            col = c[:, j]
            paid = np.flatnonzero(col > 0)
            free = np.flatnonzero(col == 0)
            if not len(paid):
                continue
            b = float(col[paid].min())
            a = b / col[paid]
            s_v = sm.addVar(lb=0.0 if len(free) else float(a.min()), ub=float(a.sum()))
            t_v = sm.addVar(lb=0.0 if len(free) else float(1.0 / a.sum()), ub=float(1.0 / a.min()), obj=b)
            sm.addCons(s_v == scip.quicksum(float(av) * y[int(i)] for av, i in zip(a, paid)))
            if len(free):
                r_v = sm.addVar(lb=0.0, ub=1.0)
                sm.addCons(r_v + scip.quicksum(y[int(i)] for i in free) >= 1.0)
                sm.addCons(r_v * r_v <= s_v * t_v)
            else:
                sm.addCons(s_v * t_v >= 1.0)
    else:
        raise ValueError(arm)
    t_build = clock() - t0
    rem = max(0.0, tl - t_build if arm != "Perspective" else tl)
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
        y_vec = np.array([sm.getSolVal(sol, y[i]) for i in range(n)], dtype=np.float64)
        ok_v, ex_obj, err = lift_and_verify_kg(f, c, y_vec)
    t_rec = clock() - tr0
    sm.freeProb()
    tot = (t_solve + t_rec) if arm == "Perspective" else (t_build + t_solve + t_rec)
    closed = (st == "optimal") and (ok_v is True) and (tot <= tl + 1e-6)
    return {
        "engine": "scip10",
        "arm": arm,
        "seed": seed,
        "n_tang": 0,
        "status": st,
        "raw_obj": raw_obj,
        "exact_obj": ex_obj,
        "bound": bound,
        "nodes": nodes,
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
    ap.add_argument("--engine", required=True, choices=["xpress", "scip"])
    ap.add_argument("--core", type=int, required=True)
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--n-slots", type=int, default=4)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.sched_setaffinity(0, {args.core})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"exp3b_{args.engine}_s{args.slot}_affinity.json"), "w") as f:
        json.dump({"engine": args.engine, "slot": args.slot, "pid": os.getpid(), "host": socket.gethostname(), "mask": aff, "ok": aff == [args.core]}, f)

    kg_bytes = inputs.read("kg.zip")
    with zipfile.ZipFile(io.BytesIO(kg_bytes)) as z:
        keys = sorted(z.namelist())
        data = {k: read_kg_raw(z.read(k)) for k in keys}

    if args.smoke:
        my_keys = [keys[0]]
        tl = 15.0
        seeds = [0]
    else:
        my_keys = [k for i, k in enumerate(keys) if i % args.n_slots == args.slot]
        tl = args.tl
        seeds = SEEDS

    xlib = None
    if args.engine == "xpress":
        xlib = ctypes.CDLL(os.path.join(os.environ["XPRESSDIR"], "lib", "libxprs.so"))
        assert xlib.XPRSinit(None) == 0

    arms = ["Perspective", "Projected", "Projected_Tang1"] if args.engine == "xpress" else ["Perspective", "Projected"]
    out_path = os.path.join(args.out_dir, f"exp3b_kg_{args.engine}_s{args.slot}.jsonl")

    try:
        with tempfile.TemporaryDirectory() as tmpdir, open(out_path, "w", encoding="utf-8") as fout:
            for k in my_keys:
                f_cost, c_mat = data[k]
                runs = []
                for s in seeds:
                    for arm in arms:
                        if args.engine == "xpress":
                            r = run_xpress_kg(xlib, f_cost, c_mat, arm, s, tl, tmpdir)
                        else:
                            r = run_scip_kg(f_cost, c_mat, arm, s, tl)
                        runs.append(r)
                rec = {"key": k, "engine": args.engine, "slot": args.slot, "host": socket.gethostname(), "mask": aff, "tl": tl, "runs": runs}
                fout.write(json.dumps(rec, allow_nan=False) + "\n")
                fout.flush()
                print(f"[EXP3B {args.engine} s{args.slot}] {k} done", flush=True)
    finally:
        if xlib is not None:
            xlib.XPRSfree()
    print(f"[EXP3B {args.engine} s{args.slot}] COMPLETE ({len(my_keys)} inst)", flush=True)


if __name__ == "__main__":
    main()
