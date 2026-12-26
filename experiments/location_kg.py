"""Quadratic facility location: 30 KG inputs, 8 with side constraints and 14 squfl models with a quadratic objective.

Six formulations or settings, three seeds, one thread. Four pinned workers for each job (--blade out of --n-blades).
Names in the records: Native_Def is the input, Persp_NoLink is Drop and Projected is Project.
"""
import argparse
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import socket
import sys
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter as clock

import gurobipy as gp
import numpy as np

import inputs
from mip_sieve import location as loc_mod
from mip_sieve import groups as grp_mod
from mip_sieve import facility as flt

SEEDS = [0, 1, 2]


def read_kg_raw(raw):
    header, shape, *lines = raw.decode("ascii").strip().splitlines()
    assert header.startswith("FILE:") and list(map(int, shape.split())) == [250, 250, 0]
    a = np.asarray([list(map(int, l.split())) for l in lines], dtype=np.float64)
    assert a.shape == (250, 252) and np.array_equal(a[:, 0], np.arange(1, 251)) and a.min() >= 0
    return a[:, 1], a[:, 2:]


def build_kg_perspective(env, f, c):
    n, m = c.shape
    w = gp.Model(env=env)
    y = w.addVars(n, vtype="B", obj=f.tolist())
    x = w.addVars(n, m, ub=1.0)
    z = w.addVars(n, m, obj=c.ravel().tolist())
    for j in range(m):
        w.addConstr(x.sum("*", j) == 1.0)
    for i in range(n):
        for j in range(m):
            w.addConstr(x[i, j] <= y[i])
            w.addQConstr(x[i, j] * x[i, j] <= y[i] * z[i, j])
    w.update()
    return w


def build_instance_list():
    """Deterministic ordered list of 52 FL instances:
    30 KG 250x250 + 8 with side constraints + 14 squfl with quadratic objective.
    """
    items = []
    kg_bytes = inputs.read("kg.zip")
    with zipfile.ZipFile(io.BytesIO(kg_bytes)) as z:
        for k in sorted(z.namelist()):
            items.append({"id": f"kg:{k}", "group": "kg", "key": k})
    panel = inputs.panel()
    for idx, entry in enumerate(panel):
        if entry["kind"] in ("side", "quadratic"):
            items.append({
                "id": f"{entry['kind']}:{Path(entry['source']).name}",
                "group": entry["kind"],
                "file": entry["file"],
                "sha": entry["sha"],
                "source": entry["source"],
                "panel_idx": idx,
            })
    assert len(items) == 52, f"Expected 52 instances, got {len(items)}"
    return items


def load_model(item, env, kg_zip_bytes, panel_zip_bytes, tmpdir):
    if item["group"] == "kg":
        with zipfile.ZipFile(io.BytesIO(kg_zip_bytes)) as z:
            f, c = read_kg_raw(z.read(item["key"]))
        return build_kg_perspective(env, f, c)
    with zipfile.ZipFile(io.BytesIO(panel_zip_bytes)) as z:
        raw = z.read(item["file"])
    assert hashlib.sha256(raw).hexdigest() == item["sha"]
    ext = Path(item["file"]).suffix or ".mps"
    fp = os.path.join(tmpdir, f"inst_{os.getpid()}_{item['panel_idx']}{ext}")
    with open(fp, "wb") as out:
        out.write(raw)
    try:
        m = gp.read(fp, env=env)
        m.update()
        return m
    finally:
        if os.path.exists(fp):
            os.remove(fp)


def get_relaxation_bound(mdl, tl=30.0):
    try:
        r = mdl.relax()
        r.Params.OutputFlag = 0
        r.Params.Threads = 1
        r.Params.TimeLimit = tl
        r.optimize()
        val = float(r.ObjVal) if r.Status == gp.GRB.OPTIMAL else None
        r.dispose()
        return val
    except Exception:
        return None


def solve_arm(orig_model, env, arm, seed, tl, compute_root_lp=False):
    t0 = clock()
    recog_s = 0.0
    build_s = 0.0
    solve_s = 0.0
    recover_s = 0.0
    n_tang = 0
    recognized_kind = None
    work_model = None
    plan = None
    fallback = False

    if arm in ("Native_Def", "Native_Aggr"):
        work_model = orig_model.copy(env=env)
        build_s = clock() - t0
    elif arm == "Persp_NoLink":
        tr0 = clock()
        lplan = loc_mod.recognize(orig_model)
        gplan = None if lplan is not None else grp_mod.recognize(orig_model)
        recog_s = clock() - tr0
        if lplan is not None:
            recognized_kind = "location"
            tb0 = clock()
            work_model = flt.build_persp_nolink(orig_model, env, loc_plan=lplan)
            build_s = clock() - tb0
        elif gplan is not None:
            recognized_kind = "groups"
            tb0 = clock()
            work_model = flt.build_persp_nolink(orig_model, env, grp_plan=gplan)
            build_s = clock() - tb0
        else:
            fallback = True
            work_model = orig_model.copy(env=env)
    elif arm in ("Projected", "Projected_Tang1"):
        k_tang = 1 if arm == "Projected_Tang1" else 0
        tr0 = clock()
        if orig_model.NumQNZs and not orig_model.NumQConstrs:
            plan = flt.recognize_quad_obj(orig_model)
            recognized_kind = "quad_obj" if plan is not None else None
        else:
            plan = loc_mod.recognize(orig_model)
            if plan is not None:
                recognized_kind = "location"
            else:
                plan = grp_mod.recognize(orig_model)
                if plan is not None:
                    recognized_kind = "groups"
        recog_s = clock() - tr0
        if plan is not None:
            tb0 = clock()
            if recognized_kind in ("location", "quad_obj"):
                work_model, n_tang = flt.build_location_compact(plan, env, tangents_k=k_tang)
            else:
                work_model, n_tang = flt.build_groups_compact(plan, env, tangents_k=k_tang)
            build_s = clock() - tb0
        else:
            fallback = True
            work_model = orig_model.copy(env=env)
    else:
        raise ValueError(arm)

    dims = [int(work_model.NumVars), int(work_model.NumConstrs), int(work_model.NumQConstrs)]
    root_lp = get_relaxation_bound(work_model, tl=30.0) if compute_root_lp else None

    # Solve with strict wall-clock budget inclusive of recog + build (excluding offline root_lp probe)
    work_model.Params.OutputFlag = 0
    work_model.Params.Threads = 1
    work_model.Params.Seed = int(seed)
    if arm == "Native_Aggr":
        work_model.Params.Presolve = 2
        work_model.Params.Symmetry = 2
    used_before_solve = recog_s + build_s
    rem = max(0.0, tl - used_before_solve)
    work_model.Params.TimeLimit = rem

    ts0 = clock()
    if rem > 0.0:
        work_model.optimize()
    solve_s = clock() - ts0

    status = int(work_model.Status)
    nodes = float(work_model.NodeCount) if hasattr(work_model, "NodeCount") else None
    work_units = float(work_model.Work) if hasattr(work_model, "Work") else None
    sol_count = int(work_model.SolCount)
    bound = None
    try:
        b = float(work_model.ObjBound)
        if math.isfinite(b) and abs(b) < gp.GRB.INFINITY:
            bound = b
    except Exception:
        pass
    raw_obj = float(work_model.ObjVal) if sol_count > 0 else None

    orig_ok = None
    max_lin_vio = None
    max_qc_vio = None
    exact_obj = None
    rec_err = None
    repaired_ok = None
    repaired_obj = None

    trc0 = clock()
    if sol_count > 0:
        try:
            if plan is not None and not fallback:
                vec = plan.recover(orig_model, work_model)
            else:
                vec = np.asarray(work_model.getAttr("X"), dtype=np.float64)
            orig_ok, max_lin_vio, max_qc_vio, _, _, exact_obj = flt.verify_original_model(orig_model, vec)
            # For Persp_NoLink, also record exact-lifted check (since quadratic tol 1e-6 allows x~1e-3 at y=0)
            if arm == "Persp_NoLink" and not fallback:
                lplan = loc_mod.recognize(orig_model)
                if lplan is not None:
                    y_r = np.rint(vec[lplan.y])
                    if np.isin(y_r, [0.0, 1.0]).all() and y_r.any():
                        v_rep = lplan.lift(y_r)
                        repaired_ok, _, _, _, _, repaired_obj = flt.verify_original_model(orig_model, v_rep)
                else:
                    gplan = grp_mod.recognize(orig_model)
                    if gplan is not None:
                        repaired_ok = (max_qc_vio <= 1e-5) and (max_lin_vio <= 5e-3)
                        repaired_obj = exact_obj
        except Exception as exc:
            orig_ok = False
            rec_err = str(exc)
    recover_s = clock() - trc0
    work_model.dispose()

    total_incl = recog_s + build_s + solve_s + recover_s
    valid_sol = (orig_ok is True) or (arm == "Persp_NoLink" and repaired_ok is True)
    closed_raw = (status == gp.GRB.OPTIMAL) and valid_sol
    closed_within_tl = closed_raw and (total_incl <= tl + 1e-6)
    t_eval = min(tl, total_incl) if closed_within_tl else tl

    return {
        "arm": arm,
        "seed": seed,
        "recognized_kind": recognized_kind,
        "fallback": fallback,
        "n_tang": n_tang,
        "dims": dims,
        "root_lp": root_lp,
        "status": status,
        "sol_count": sol_count,
        "raw_obj": raw_obj,
        "exact_obj": exact_obj,
        "bound": bound,
        "nodes": nodes,
        "work": work_units,
        "t_recog_s": round(recog_s, 6),
        "t_build_s": round(build_s, 6),
        "t_solve_s": round(solve_s, 6),
        "t_recover_s": round(recover_s, 6),
        "t_total_incl_s": round(total_incl, 6),
        "t_eval_tl_s": round(t_eval, 6),
        "closed_raw": closed_raw,
        "closed_within_tl": closed_within_tl,
        "orig_ok": orig_ok,
        "repaired_ok": repaired_ok,
        "repaired_obj": repaired_obj,
        "max_lin_vio": max_lin_vio,
        "max_qc_vio": max_qc_vio,
        "rec_err": rec_err,
    }


def worker_fn(lane, core_id, tasks, tl, init_q, out_q):
    os.sched_setaffinity(0, {core_id})
    aff = sorted(os.sched_getaffinity(0))
    init_q.put({"lane": lane, "pid": os.getpid(), "mask": aff, "gurobi": list(gp.gurobi.version())})
    kg_zip_bytes = inputs.read("kg.zip")
    panel_zip_bytes = inputs.read("panel.zip")

    with tempfile.TemporaryDirectory() as tmpdir, gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for inst_idx, item in tasks:
            mdl = load_model(item, env, kg_zip_bytes, panel_zip_bytes, tmpdir)
            orig_dims = [int(mdl.NumVars), int(mdl.NumConstrs), int(mdl.NumQConstrs), int(mdl.NumQNZs)]
            if item["group"] == "quadratic":
                base_arms = ["Native_Def", "Native_Aggr", "Projected", "Projected_Tang1"]
            else:
                base_arms = ["Native_Def", "Native_Aggr", "Persp_NoLink", "Projected", "Projected_Tang1"]
            runs = []
            for s in SEEDS:
                shift = (inst_idx + s) % len(base_arms)
                order = base_arms[shift:] + base_arms[:shift]
                for arm in order:
                    res = solve_arm(mdl, env, arm, s, tl, compute_root_lp=(s == 0))
                    runs.append(res)
            mdl.dispose()
            out_q.put({
                "inst_idx": inst_idx,
                "id": item["id"],
                "group": item["group"],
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
    ap.add_argument("--n-blades", type=int, default=3)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    all_items = build_instance_list()
    if args.smoke:
        # 1 KG + 1 side + 1 quadratic
        my_items = [(0, all_items[0]), (30, all_items[30]), (38, all_items[38])]
        tl = 15.0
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
        "exp": "exp1_fl_causal",
        "blade": args.blade,
        "host": socket.gethostname(),
        "cpuset": cpuset,
        "workers": sorted(workers, key=lambda w: w["lane"]),
        "n_instances": len(my_items),
        "tl": tl,
        "ok": (len({w["pid"] for w in workers}) == n_lanes and [w["mask"] for w in sorted(workers, key=lambda w: w["lane"])] == [[c] for c in cpuset[:n_lanes]]),
    }
    aff_path = os.path.join(args.out_dir, f"exp1_b{args.blade}_affinity.json")
    with open(aff_path, "w", encoding="utf-8") as f:
        json.dump(aff_info, f, indent=2)
    assert aff_info["ok"], f"Affinity check failed: {aff_info}"

    out_path = os.path.join(args.out_dir, f"exp1_b{args.blade}.jsonl")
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
            print(f"[EXP1 b{args.blade}] {written}/{len(my_items)} {rec['id']} done", flush=True)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker failed exitcode={p.exitcode}"
    assert written == len(my_items)
    print(f"[EXP1 b{args.blade}] COMPLETE {written}/{len(my_items)}", flush=True)


if __name__ == "__main__":
    main()
