"""The 30 KG inputs with SCIP 10.0.2, each case in a process of its own, so that a crash of the solver is recorded and goes no further."""
import argparse
import glob
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import zipfile
from time import perf_counter as clock

import numpy as np
import inputs
from location_solvers import SEEDS, lift_and_verify_kg, read_kg_raw

ARMS = ["Perspective", "Projected"]


def run_scip_kg_no_freeprob(f, c, arm, seed, tl):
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
            t_v = sm.addVar(
                lb=0.0 if len(free) else float(1.0 / a.sum()),
                ub=float(1.0 / a.min()),
                obj=b,
            )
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


def cmd_single(args):
    avail = sorted(os.sched_getaffinity(0))
    if args.core in avail:
        os.sched_setaffinity(0, {args.core})
    kg_bytes = inputs.read("kg.zip")
    with zipfile.ZipFile(io.BytesIO(kg_bytes)) as z:
        f_cost, c_mat = read_kg_raw(z.read(args.key))
    res = run_scip_kg_no_freeprob(f_cost, c_mat, args.arm, args.seed, args.tl)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os._exit(0)


def cmd_worker(args):
    avail = sorted(os.sched_getaffinity(0))
    pin = avail[args.core % len(avail)]
    os.sched_setaffinity(0, {pin})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"exp3b_scip_rem_s{args.slot}_affinity.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "engine": "scip",
                "slot": args.slot,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "avail": avail,
                "mask": aff,
                "ok": aff == [pin],
            },
            f,
        )

    kg_bytes = inputs.read("kg.zip")
    with zipfile.ZipFile(io.BytesIO(kg_bytes)) as z:
        all_keys = sorted(z.namelist())

    done_keys = set()
    if args.prev_dir:
        for fp in glob.glob(os.path.join(args.prev_dir, "exp3b_kg_scip_s*.jsonl")):
            with open(fp, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        done_keys.add(json.loads(line)["key"])

    if args.smoke:
        rem_keys = ["ga250c-3"]
        seeds = [0]
        tl = 12.0
    else:
        rem_keys = [k for k in all_keys if k not in done_keys]
        seeds = SEEDS
        tl = args.tl

    pairs = [(k, s) for k in rem_keys for s in seeds]
    my_pairs = [p for idx, p in enumerate(pairs) if idx % args.n_slots == args.slot]
    my_tasks = [(k, s, arm) for (k, s) in my_pairs for arm in (ARMS if s % 2 == 0 else list(reversed(ARMS)))]

    out_path = os.path.join(args.out_dir, f"exp3b_scip_rem_slot{args.slot}.jsonl")
    script_path = os.path.abspath(__file__)

    with tempfile.TemporaryDirectory() as tmpdir, open(out_path, "w", encoding="utf-8") as fout:
        for k, s, arm in my_tasks:
            jpath = os.path.join(tmpdir, f"{k}_{arm}_s{s}.json")
            if os.path.exists(jpath):
                os.remove(jpath)
            t0 = clock()
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    script_path,
                    "--single",
                    "--key",
                    k,
                    "--arm",
                    arm,
                    "--seed",
                    str(s),
                    "--tl",
                    str(tl),
                    "--core",
                    str(pin),
                    "--out-json",
                    jpath,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=tl + 120.0,
            )
            dt = clock() - t0
            if os.path.exists(jpath):
                with open(jpath, "r", encoding="utf-8") as jf:
                    r = json.load(jf)
                if proc.returncode != 0:
                    r["teardown_rc"] = proc.returncode
            else:
                r = {
                    "engine": "scip10",
                    "arm": arm,
                    "seed": s,
                    "n_tang": 0,
                    "status": f"crash_rc_{proc.returncode}",
                    "raw_obj": None,
                    "exact_obj": None,
                    "bound": None,
                    "nodes": None,
                    "t_build_s": 0.0,
                    "t_solve_s": round(dt, 6),
                    "t_recover_s": 0.0,
                    "t_total_incl_s": round(dt, 6),
                    "t_eval_tl_s": round(tl, 6),
                    "closed_within_tl": False,
                    "orig_ok": None,
                    "err": (proc.stderr or "").strip()[:300] or f"rc={proc.returncode}",
                }
            rec = {
                "key": k,
                "engine": "scip",
                "slot": args.slot,
                "host": socket.gethostname(),
                "mask": aff,
                "tl": tl,
                "run": r,
            }
            fout.write(json.dumps(rec, allow_nan=False) + "\n")
            fout.flush()
            print(
                f"[EXP3B_SCIP_REM s{args.slot}] {k} {arm} seed={s} st={r['status']} cl={r['closed_within_tl']} t={r['t_total_incl_s']:.2f}s rc={proc.returncode}",
                flush=True,
            )


def cmd_merge(args):
    files = sorted(glob.glob(os.path.join(args.out_dir, "exp3b_scip_rem_slot*.jsonl")))
    by_key = {}
    meta = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                k = d["key"]
                by_key.setdefault(k, []).append(d["run"])
                meta[k] = (d["host"], d["tl"])
    out_merged = os.path.join(args.out_dir, "exp3b_kg_scip_rem.jsonl")
    arm_rank = {a: idx for idx, a in enumerate(ARMS)}
    with open(out_merged, "w", encoding="utf-8") as fout:
        for k in sorted(by_key.keys()):
            runs = sorted(by_key[k], key=lambda r: (r["seed"], arm_rank.get(r["arm"], 99)))
            host, tl = meta[k]
            fout.write(
                json.dumps(
                    {
                        "key": k,
                        "engine": "scip",
                        "slot": -1,
                        "host": host,
                        "mask": [0, 1, 2, 3],
                        "tl": tl,
                        "runs": runs,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
    print(f"[EXP3B_SCIP_REM MERGE] wrote {len(by_key)} instances to {out_merged}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--key", type=str)
    ap.add_argument("--arm", type=str)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out-json", type=str)
    ap.add_argument("--prev-dir", type=str, default="")
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--n-slots", type=int, default=4)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--out-dir", type=str)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.single:
        cmd_single(args)
    elif args.merge:
        cmd_merge(args)
    else:
        cmd_worker(args)


if __name__ == "__main__":
    main()
