"""Bin packing, first panel: 52 weight vectors in 84 assignment models (20 plain, 32 L, 32 T), three seeds, one thread.

Native_Def is the assignment model, Native_Aggr adds Presolve=2 and Symmetry=2, Native_WarmStart gives it the packing
found during preprocessing, ArcFlow_Only is the network without the direct certificate and Sieve_v11 is the full
procedure. In the records the prefixes r305 and r346 mark the two parts of the panel.
"""
import argparse
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import socket
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter as clock

import gurobipy as gp
import numpy as np

import inputs
from mip_sieve import counts as cnt_mod
from mip_sieve import packing as pack_mod
from mip_sieve import facility as flt

SEEDS = [0, 1, 2]


def build_ordered_bpp_model(env, text, form):
    """Exact L and T model generator."""
    n, C, *w = map(int, text.split())
    assert len(w) == n and 0 < min(w) <= max(w) <= C
    free = []
    for a in sorted(w, reverse=True):
        _, j = min(((v - a, j) for j, v in enumerate(free) if v >= a), default=(0, len(free)))
        if j == len(free):
            free.append(C)
        free[j] -= a
    k = len(free)
    m = gp.Model(env=env)
    y = m.addVars(k, vtype="B", obj=1.0)
    x = m.addVars(n, k, vtype="B")
    for i in range(n):
        m.addConstr(x.sum(i, "*") == 1.0)
    for j in range(k):
        m.addConstr(gp.quicksum(w[i] * x[i, j] for i in range(n)) <= C * y[j])
    for j in range(k - 1):
        m.addConstr(y[j] >= y[j + 1])
    if form == "L":
        for i in range(n):
            for j in range(k):
                m.addConstr(x[i, j] <= y[j])
    elif form == "T":
        for i in range(n):
            for j in range(i + 1, k):
                x[i, j].UB = 0.0
    else:
        raise ValueError(form)
    m.update()
    return m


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
    for k_idx, row in enumerate(inp346):
        for form in ("L", "T"):
            items.append({
                "id": f"r346_{form}:{row['key']}",
                "split": "test_r346",
                "form": form,
                "key": row["key"],
                "text": row["text"],
                "sha": row["sha"],
            })
    assert len(items) == 84, f"Expected 84 BPP instances, got {len(items)}"
    return items


def load_bpp_model(item, env, panel_zip_bytes, tmpdir):
    if item["split"] == "dev_panel":
        with zipfile.ZipFile(io.BytesIO(panel_zip_bytes)) as z:
            raw = z.read(item["file"])
        assert hashlib.sha256(raw).hexdigest() == item["sha"]
        fp = os.path.join(tmpdir, f"bpp_{os.getpid()}_{item['panel_idx']}.mps")
        with open(fp, "wb") as out:
            out.write(raw)
        try:
            m = gp.read(fp, env=env)
            m.update()
            return m
        finally:
            if os.path.exists(fp):
                os.remove(fp)
    return build_ordered_bpp_model(env, item["text"], item["form"])


def extract_heuristic_start(orig_model):
    """Run MIP-Sieve's packing recognizer + heuristic (FFD/BFD/Subset-Sum) and return
    (x_start_vec, heur_bins, vol_lb, floor_lb, saturated, elapsed_s).
    """
    t0 = clock()
    plan = pack_mod.recognize(orig_model)
    if plan is None:
        return None, None, None, None, False, clock() - t0
    # Run prove() with a short budget; whether or not it matches floor_lb, plan stores best reserve!
    proof = None
    try:
        proof = plan.prove(orig_model, 10.0)
    except Exception:
        proof = None
    vec = None
    heur_val = None
    if proof is not None:
        vec, heur_val = proof
    elif hasattr(plan, "timeout_reserve"):
        res = plan.timeout_reserve(None, None)
        if res is not None:
            heur_val, vec, _, _ = res
    vol_lb = int(plan.volume) if hasattr(plan, "volume") else None
    floor_lb = int(plan.floor) if hasattr(plan, "floor") else None
    sat = bool(getattr(plan, "saturated", False))
    return vec, heur_val, vol_lb, floor_lb, sat, clock() - t0


def run_gurobi_with_check(orig_model, work_model, seed, rem_tl, aggr=False, start_vec=None, plan=None, recover_fn=None):
    work_model.Params.OutputFlag = 0
    work_model.Params.Threads = 1
    work_model.Params.Seed = int(seed)
    work_model.Params.MIPGap = 0.0
    work_model.Params.MIPGapAbs = 0.0
    if aggr:
        work_model.Params.Presolve = 2
        work_model.Params.Symmetry = 2
    if start_vec is not None:
        for v, val in zip(work_model.getVars(), start_vec):
            v.Start = float(val)
        work_model.update()
    work_model.Params.TimeLimit = max(0.0, rem_tl)
    ts0 = clock()
    if rem_tl > 0.0:
        work_model.optimize()
    solve_s = clock() - ts0
    status = int(work_model.Status)
    nodes = float(work_model.NodeCount)
    work_u = float(work_model.Work)
    sol_count = int(work_model.SolCount)
    bound = None
    try:
        b = float(work_model.ObjBound)
        if math.isfinite(b) and abs(b) < gp.GRB.INFINITY:
            bound = b
    except Exception:
        pass
    trc0 = clock()
    orig_ok = None
    exact_obj = None
    max_lin_vio = None
    rec_err = None
    if sol_count > 0:
        try:
            if recover_fn is not None:
                vec = recover_fn(orig_model, work_model)
            elif plan is not None:
                vec = plan.recover(orig_model, work_model)
            else:
                vec = np.asarray(work_model.getAttr("X"), dtype=np.float64)
            orig_ok, max_lin_vio, _, _, _, exact_obj = flt.verify_original_model(orig_model, vec)
        except Exception as exc:
            orig_ok = False
            rec_err = str(exc)
    rec_s = clock() - trc0
    return status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s


def solve_bpp_arm(orig_model, env, arm, seed, tl):
    t0 = clock()
    route = arm
    recog_s = 0.0
    build_s = 0.0
    solve_s = 0.0
    rec_s = 0.0
    status = gp.GRB.TIME_LIMIT
    nodes = 0.0
    work_u = 0.0
    sol_count = 0
    bound = None
    exact_obj = None
    orig_ok = None
    max_lin_vio = None
    rec_err = None
    fallback_reason = ""

    if arm in ("Native_Def", "Native_Aggr"):
        wm = orig_model.copy(env=env)
        build_s = clock() - t0
        status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
            orig_model, wm, seed, tl - build_s, aggr=(arm == "Native_Aggr")
        )
        wm.dispose()

    elif arm == "Native_WarmStart":
        vec, hval, vol_lb, floor_lb, sat, t_h = extract_heuristic_start(orig_model)
        recog_s = t_h
        wm = orig_model.copy(env=env)
        build_s = clock() - t0 - recog_s
        status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
            orig_model, wm, seed, tl - (recog_s + build_s), start_vec=vec
        )
        wm.dispose()

    elif arm == "ArcFlow_Only":
        tr0 = clock()
        plan = pack_mod.recognize(orig_model)
        recog_s = clock() - tr0
        if plan is not None:
            try:
                tb0 = clock()
                wm = plan.compact(env)
                build_s = clock() - tb0
                route = "arc_flow"
                status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
                    orig_model, wm, seed, tl - (recog_s + build_s), plan=plan
                )
                wm.dispose()
            except Exception as exc:
                fallback_reason = str(exc)
                route = "arc_fallback_native"
                wm = orig_model.copy(env=env)
                status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
                    orig_model, wm, seed, tl - (clock() - t0)
                )
                wm.dispose()
        else:
            route = "arc_refused_native"
            wm = orig_model.copy(env=env)
            status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
                orig_model, wm, seed, tl - (clock() - t0)
            )
            wm.dispose()

    elif arm == "Sieve_v11":
        # Full procedure: direct certificate, arc-flow, aggregation if the network is too large
        tr0 = clock()
        plan = pack_mod.recognize(orig_model)
        recog_s = clock() - tr0
        solved_by_pack = False
        if plan is not None:
            # 1) Direct certificate shortcut
            if hasattr(plan, "prove"):
                tp0 = clock()
                proof = plan.prove(orig_model, max(0.0, tl - (clock() - t0)))
                if proof is not None:
                    vec, val = proof
                    ok_v, vl, _, _, _, ex_obj = flt.verify_original_model(orig_model, vec)
                    if ok_v and abs(ex_obj - val) <= 1e-6:
                        try:
                            plan.verify_optimum(val)
                            route = f"cert:{plan.proof_kind}"
                            status = gp.GRB.OPTIMAL
                            exact_obj = ex_obj
                            bound = float(val)
                            orig_ok = True
                            max_lin_vio = vl
                            sol_count = 1
                            solve_s = clock() - tp0
                            solved_by_pack = True
                        except Exception:
                            pass
            # 2) Arc-flow
            if not solved_by_pack:
                try:
                    tb0 = clock()
                    wm = plan.compact(env)
                    build_s = clock() - tb0
                    route = "arc_flow"
                    status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
                        orig_model, wm, seed, tl - (clock() - t0), plan=plan
                    )
                    wm.dispose()
                    solved_by_pack = True
                except Exception as exc:
                    fallback_reason = str(exc)
        # 3) Aggregation of the repeated choices
        if not solved_by_pack:
            tc0 = clock()
            cplan = cnt_mod.recognize(orig_model)
            recog_s += clock() - tc0
            if cplan is not None:
                try:
                    tb0 = clock()
                    wm = cplan.compact(env)
                    build_s += clock() - tb0
                    route = "fallback_counts"
                    status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
                        orig_model, wm, seed, tl - (clock() - t0), plan=cplan
                    )
                    wm.dispose()
                    solved_by_pack = True
                except Exception as exc2:
                    fallback_reason += f" | counts:{exc2}"
        if not solved_by_pack:
            route = "fallback_native"
            wm = orig_model.copy(env=env)
            status, nodes, work_u, sol_count, bound, exact_obj, orig_ok, max_lin_vio, rec_err, solve_s, rec_s = run_gurobi_with_check(
                orig_model, wm, seed, tl - (clock() - t0)
            )
            wm.dispose()
    else:
        raise ValueError(arm)

    total_incl = clock() - t0
    # Strict closure check: optimal status + verified original feasibility + bound <= obj + 1e-5 + gap <= 1e-5
    closed_raw = (
        status == gp.GRB.OPTIMAL
        and orig_ok is True
        and exact_obj is not None
        and bound is not None
        and bound <= exact_obj + 1e-5
        and exact_obj - bound <= 1e-4
    )
    closed_within_tl = closed_raw and (total_incl <= tl + 1e-6)
    t_eval = min(tl, total_incl) if closed_within_tl else tl

    return {
        "arm": arm,
        "route": route,
        "seed": seed,
        "status": status,
        "sol_count": sol_count,
        "exact_obj": exact_obj,
        "bound": bound,
        "nodes": nodes,
        "work": work_u,
        "t_recog_s": round(recog_s, 6),
        "t_build_s": round(build_s, 6),
        "t_solve_s": round(solve_s, 6),
        "t_recover_s": round(rec_s, 6),
        "t_total_incl_s": round(total_incl, 6),
        "t_eval_tl_s": round(t_eval, 6),
        "closed_raw": closed_raw,
        "closed_within_tl": closed_within_tl,
        "orig_ok": orig_ok,
        "max_lin_vio": max_lin_vio,
        "rec_err": rec_err,
        "fallback_reason": fallback_reason,
    }


def worker_fn(lane, core_id, tasks, tl, init_q, out_q):
    os.sched_setaffinity(0, {core_id})
    aff = sorted(os.sched_getaffinity(0))
    init_q.put({"lane": lane, "pid": os.getpid(), "mask": aff, "gurobi": list(gp.gurobi.version())})
    panel_zip_bytes = inputs.read("panel.zip")
    arms = ["Native_Def", "Native_Aggr", "Native_WarmStart", "ArcFlow_Only", "Sieve_v11"]
    with tempfile.TemporaryDirectory() as tmpdir, gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for inst_idx, item in tasks:
            mdl = load_bpp_model(item, env, panel_zip_bytes, tmpdir)
            orig_dims = [int(mdl.NumVars), int(mdl.NumConstrs), int(mdl.DNumNZs)]
            runs = []
            for s in SEEDS:
                shift = (inst_idx + s) % len(arms)
                order = arms[shift:] + arms[:shift]
                for arm in order:
                    runs.append(solve_bpp_arm(mdl, env, arm, s, tl))
            mdl.dispose()
            out_q.put({
                "inst_idx": inst_idx,
                "id": item["id"],
                "split": item["split"],
                "form": item["form"],
                "orig_dims": orig_dims,
                "host": socket.gethostname(),
                "lane": lane,
                "worker_pid": os.getpid(),
                "worker_affinity_mask": aff,
                "tl": tl,
                "runs": runs,
            })
    out_q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blade", type=int, required=True)
    ap.add_argument("--n-blades", type=int, default=4)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    all_items = build_instance_list()
    if args.smoke:
        my_items = [(0, all_items[0]), (44, all_items[44])]
        tl = 10.0
    else:
        my_items = [(i, it) for i, it in enumerate(all_items) if i % args.n_blades == args.blade]
        tl = args.tl

    os.makedirs(args.out_dir, exist_ok=True)
    cpuset = sorted(os.sched_getaffinity(0))
    n_lanes = min(4, len(cpuset))
    lanes = [[] for _ in range(n_lanes)]
    for k, pair in enumerate(my_items):
        lanes[k % n_lanes].append(pair)

    ctx = mp.get_context("spawn")
    init_q = ctx.Queue()
    out_q = ctx.Queue()
    procs = []
    for l in range(n_lanes):
        p = ctx.Process(target=worker_fn, args=(l, cpuset[l], lanes[l], tl, init_q, out_q))
        p.start()
        procs.append(p)

    workers = [init_q.get() for _ in range(n_lanes)]
    aff_info = {
        "exp": "exp2_bpp_baselines",
        "blade": args.blade,
        "host": socket.gethostname(),
        "cpuset": cpuset,
        "workers": sorted(workers, key=lambda w: w["lane"]),
        "n_instances": len(my_items),
        "tl": tl,
        "ok": (len({w["pid"] for w in workers}) == n_lanes and [w["mask"] for w in sorted(workers, key=lambda w: w["lane"])] == [[c] for c in cpuset[:n_lanes]]),
    }
    with open(os.path.join(args.out_dir, f"exp2_b{args.blade}_affinity.json"), "w", encoding="utf-8") as f:
        json.dump(aff_info, f, indent=2)
    assert aff_info["ok"], f"Affinity fail: {aff_info}"

    out_path = os.path.join(args.out_dir, f"exp2_b{args.blade}.jsonl")
    done_workers = 0
    written = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        while done_workers < n_lanes:
            rec = out_q.get()
            if rec is None:
                done_workers += 1
                continue
            fout.write(json.dumps(rec, allow_nan=False) + "\n")
            fout.flush()
            written += 1
            print(f"[EXP2 b{args.blade}] {written}/{len(my_items)} {rec['id']} done", flush=True)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker failed exitcode={p.exitcode}"
    assert written == len(my_items)
    print(f"[EXP2 b{args.blade}] COMPLETE {written}/{len(my_items)}", flush=True)


if __name__ == "__main__":
    main()
