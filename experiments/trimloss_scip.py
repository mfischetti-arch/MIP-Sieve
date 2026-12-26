"""Trim loss with SCIP 10.0.2, each case in a process of its own, so that a crash of the solver is recorded and goes no further."""
import argparse
import glob
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
from time import perf_counter as clock

import inputs
from mip_sieve import tls303
from trimloss_solvers import (
    SEEDS,
    TLS_IDS,
    build_compact_spec,
    build_conic_spec,
    build_pt_spec,
    verify_tls_exact,
)

ARMS = ["Conic_Native", "Bilinear_Direct", "PartialTransport", "Compact_Lin"]


def run_scip_single_no_freeprob(m, arm, seed, tl):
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
            cols[j] = sm.addVar(
                name=f"x{j}",
                vtype="I" if j in m.I else "C",
                lb=lb,
                ub=None,
                obj=float(m.obj.get(j, 0)),
            )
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
    # Intentionally omit manual sm.freeProb(): child exits immediately (os._exit(0) after flush)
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


def cmd_single(args):
    avail = sorted(os.sched_getaffinity(0))
    if args.core in avail:
        os.sched_setaffinity(0, {args.core})
    raw = inputs.read(f"tls{args.tls_id}.cbf.gz")
    m = tls303.Input(raw)
    res = run_scip_single_no_freeprob(m, args.arm, args.seed, args.tl)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    # Bypass PySCIPOpt __del__ teardown in short-lived child to prevent glibc invalid pointer on exit
    os._exit(0)


def cmd_worker(args):
    avail = sorted(os.sched_getaffinity(0))
    pin = avail[args.core % len(avail)]
    os.sched_setaffinity(0, {pin})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"exp3a_scip_s{args.slot}_affinity.json"), "w", encoding="utf-8") as f:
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

    ids = [2, 4] if args.smoke else TLS_IDS
    seeds = [0] if args.smoke else SEEDS
    tl = 8.0 if args.smoke else args.tl

    pairs = [(i, s) for i in ids for s in seeds]
    my_pairs = [p for idx, p in enumerate(pairs) if idx % args.n_slots == args.slot]
    my_tasks = [(i, s, arm) for (i, s) in my_pairs for arm in (ARMS if s % 2 == 0 else list(reversed(ARMS)))]

    out_path = os.path.join(args.out_dir, f"exp3a_scip_slot{args.slot}.jsonl")
    script_path = os.path.abspath(__file__)

    with tempfile.TemporaryDirectory() as tmpdir, open(out_path, "w", encoding="utf-8") as fout:
        for i, s, arm in my_tasks:
            jpath = os.path.join(tmpdir, f"t{i}_{arm}_s{s}.json")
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
                    "--tls-id",
                    str(i),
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
                    "dims": None,
                    "root_rel": None,
                    "status": f"crash_rc_{proc.returncode}",
                    "raw_obj": None,
                    "exact_obj": None,
                    "bound": None,
                    "nodes": None,
                    "t_recog_s": 0.0,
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
                "tls_id": i,
                "engine": "scip",
                "host": socket.gethostname(),
                "mask": aff,
                "tl": tl,
                "run": r,
            }
            fout.write(json.dumps(rec, allow_nan=False) + "\n")
            fout.flush()
            print(
                f"[EXP3A_SCIP s{args.slot}] tls{i} {arm} seed={s} st={r['status']} cl={r['closed_within_tl']} t={r['t_total_incl_s']:.2f}s rc={proc.returncode}",
                flush=True,
            )


def cmd_merge(args):
    files = sorted(glob.glob(os.path.join(args.out_dir, "exp3a_scip_slot*.jsonl")))
    by_id = {}
    meta = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                tid = d["tls_id"]
                by_id.setdefault(tid, []).append(d["run"])
                meta[tid] = (d["host"], d["tl"])
    out_merged = os.path.join(args.out_dir, "exp3a_tls_scip.jsonl")
    arm_rank = {a: k for k, a in enumerate(ARMS)}
    with open(out_merged, "w", encoding="utf-8") as fout:
        for tid in sorted(by_id.keys()):
            runs = sorted(by_id[tid], key=lambda r: (r["seed"], arm_rank.get(r["arm"], 99)))
            host, tl = meta[tid]
            fout.write(
                json.dumps(
                    {
                        "tls_id": tid,
                        "engine": "scip",
                        "host": host,
                        "mask": [0, 1, 2, 3],
                        "tl": tl,
                        "runs": runs,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
    print(f"[EXP3A_SCIP MERGE] wrote {len(by_id)} instances to {out_merged}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--tls-id", type=int)
    ap.add_argument("--arm", type=str)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out-json", type=str)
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
