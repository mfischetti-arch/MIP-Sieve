"""Quadratic facility location: 40 UflLib inputs outside KG and the 14 perspective squfl models of MINLPLib.

Three formulations (Native_Def is the input, Persp_NoLink is Drop, Projected is Project), three seeds, one thread.
The order of the formulations rotates with the seed. Root relaxations are solved at seed 0 with a limit of 30 seconds.
"""
import argparse
import hashlib
import io
import json
import math
import os
import socket
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter as clock

import gurobipy as gp
import numpy as np

import inputs
from mip_sieve import location
from mip_sieve.facility import build_location_compact, build_persp_nolink, verify_original_model

SEEDS = [0, 1, 2]
ARMS = ["Native_Def", "Persp_NoLink", "Projected"]


def parse_simple(raw_bytes):
    lines = [l.strip() for l in raw_bytes.decode("latin1").splitlines() if l.strip()]
    assert lines[0].lower().startswith("file:")
    n, m = map(int, lines[1].split()[:2])
    nums = []
    for l in lines[2:]:
        nums.extend(l.split())
    assert len(nums) == n * (m + 2)
    arr = np.array([float(x) for x in nums], dtype=np.float64).reshape(n, m + 2)
    return arr[:, 1].copy(), arr[:, 2:].copy()


def parse_orlib_m(raw_bytes):
    lines = [l.strip() for l in raw_bytes.decode("latin1").splitlines() if l.strip()]
    n, m = map(int, lines[0].split()[:2])
    f = np.array([float(lines[1 + i].split()[1]) for i in range(n)], dtype=np.float64)
    rest = []
    for l in lines[1 + n :]:
        rest.extend(l.split())
    assert len(rest) == m * (n + 1)
    arr = np.array([float(x) for x in rest], dtype=np.float64).reshape(m, n + 1)
    return f, arr[:, 1:].T.copy()


def build_perspective_model(env, f, c):
    """Standard perspective formulation (identical to KG in Exp 1)."""
    n, m = c.shape
    w = gp.Model(env=env)
    y = w.addVars(n, vtype=gp.GRB.BINARY, obj=f.tolist(), name="y")
    x = w.addVars(n, m, lb=0.0, ub=1.0, name="x")
    z = w.addVars(n, m, lb=0.0, obj=c.ravel().tolist(), name="z")
    for j in range(m):
        w.addConstr(x.sum("*", j) == 1.0)
    for i in range(n):
        for j in range(m):
            w.addConstr(x[i, j] <= y[i])
            w.addQConstr(x[i, j] * x[i, j] <= y[i] * z[i, j])
    w.update()
    return w


def build_item_list():
    prereg_ufl = inputs.listing("ufllib40.json")
    zip_path = inputs.members(prereg_ufl["zip_file"], prereg_ufl["instances"], "raw_member_in_zip", "raw_sha256")

    items = []
    for e in prereg_ufl["instances"]:
        items.append({
            "id": e["id"],
            "tier": "Tier2_UflLib_nonKG",
            "family": e["family"],
            "format": e["format"],
            "raw_member": e["raw_member_in_zip"],
            "raw_sha": e["raw_sha256"],
            "n": e["n"],
            "m": e["m"],
            "n_zeros": e["n_zeros"],
            "med_cust_ratio": e["med_cust_ratio"],
        })

    prereg_sq = inputs.listing("squfl14.json")
    panel = inputs.panel()
    persp_by_key = {}
    for idx, entry in enumerate(panel):
        if entry["kind"] == "persp":
            key = Path(entry["source"]).name.replace("persp.lp", "").replace("persp.mps", "").replace(".lp", "").replace(".mps", "")
            persp_by_key[key] = (idx, entry)
    for key in prereg_sq["instances"]:
        assert key in persp_by_key, f"Missing squfl persp {key}"
        idx, entry = persp_by_key[key]
        items.append({
            "id": f"squfl_persp:{key}",
            "tier": "Tier1_MINLPLib_orig",
            "family": "MINLPLib_squfl_persp",
            "file": entry["file"],
            "sha": entry["sha"],
            "source": entry["source"],
            "panel_idx": idx,
        })
    assert len(items) == 54, f"Expected 54 items (40 UflLib + 14 squfl persp), got {len(items)}"
    return items, zip_path


def load_orig_model(item, env, ufl_zip, panel_zip, tmpdir):
    if item["tier"] == "Tier2_UflLib_nonKG":
        raw = ufl_zip.read(item["raw_member"])
        assert hashlib.sha256(raw).hexdigest() == item["raw_sha"]
        f, c = parse_simple(raw) if item["format"] == "simple" else parse_orlib_m(raw)
        return build_perspective_model(env, f, c)
    raw = panel_zip.read(item["file"])
    assert hashlib.sha256(raw).hexdigest() == item["sha"]
    ext = Path(item["file"]).suffix or ".lp"
    fp = os.path.join(tmpdir, f"sq_{os.getpid()}_{item['panel_idx']}{ext}")
    with open(fp, "wb") as fh:
        fh.write(raw)
    try:
        m = gp.read(fp, env=env)
        m.update()
        return m
    finally:
        if os.path.exists(fp):
            os.remove(fp)


def compute_root_lp(model, tl_lp=30.0):
    t0 = clock()
    r = model.relax()
    r.Params.OutputFlag = 0
    r.Params.Threads = 1
    r.Params.TimeLimit = tl_lp
    try:
        r.optimize()
        val = float(r.ObjVal) if r.Status == gp.GRB.OPTIMAL else None
        st = int(r.Status)
    except Exception:
        val, st = None, -1
    finally:
        r.dispose()
    return val, st, round(clock() - t0, 4)


def run_arm(orig_model, env, arm, seed, tl, do_root=False):
    t_recog = 0.0
    t_build = 0.0
    t_solve = 0.0
    t_rec = 0.0
    fallback = False
    plan = None
    work_model = None
    owns_work = False

    if arm == "Native_Def":
        work_model = orig_model.copy()
        owns_work = True
    else:
        tr0 = clock()
        plan = location.recognize(orig_model)
        t_recog = clock() - tr0
        if plan is None:
            fallback = True
            work_model = orig_model.copy()
            owns_work = True
        else:
            tb0 = clock()
            if arm == "Persp_NoLink":
                work_model = build_persp_nolink(orig_model, env, loc_plan=plan, grp_plan=None)
            elif arm == "Projected":
                work_model, _ = build_location_compact(plan, env, tangents_k=0)
            else:
                raise ValueError(arm)
            owns_work = True
            t_build = clock() - tb0

    root_lp, root_lp_st, root_lp_t = (None, None, None)
    if do_root:
        root_lp, root_lp_st, root_lp_t = compute_root_lp(work_model, tl_lp=30.0)

    dims = [int(work_model.NumVars), int(work_model.NumConstrs), int(work_model.NumQConstrs)]
    work_model.Params.OutputFlag = 0
    work_model.Params.Threads = 1
    work_model.Params.Seed = int(seed)
    rem = max(0.0, tl - (t_recog + t_build))
    work_model.Params.TimeLimit = rem

    ts0 = clock()
    if rem > 0.0:
        work_model.optimize()
    t_solve = clock() - ts0

    status = int(work_model.Status)
    nodes = float(work_model.NodeCount)
    bound = float(work_model.ObjBound) if math.isfinite(work_model.ObjBound) and abs(work_model.ObjBound) < 1e90 else None
    raw_obj = float(work_model.ObjVal) if work_model.SolCount > 0 else None

    orig_ok = None
    repaired_ok = None
    exact_obj = None
    repaired_obj = None
    max_lin = max_qc = max_bnd = max_int = None
    err = None

    tr0 = clock()
    if work_model.SolCount > 0:
        try:
            if arm == "Native_Def" or fallback:
                sol_vec = np.asarray(work_model.getAttr("X"), dtype=np.float64)
                orig_ok, max_lin, max_qc, max_bnd, max_int, exact_obj = verify_original_model(orig_model, sol_vec)
            elif arm == "Persp_NoLink":
                sol_vec = np.asarray(work_model.getAttr("X"), dtype=np.float64)
                orig_ok, max_lin, max_qc, max_bnd, max_int, exact_obj = verify_original_model(orig_model, sol_vec)
                # Always also compute closed-form repaired solution from rounded binary y
                try:
                    y_sub = sol_vec[plan.y]
                    y_rnd = np.rint(y_sub)
                    if np.max(np.abs(y_sub - y_rnd)) <= 1e-4 and np.isin(y_rnd, [0.0, 1.0]).all() and y_rnd.any():
                        vec_rep = plan.lift(y_rnd)
                        repaired_ok, _, _, _, _, repaired_obj = verify_original_model(orig_model, vec_rep)
                    else:
                        repaired_ok = False
                except Exception as exc_rep:
                    repaired_ok = False
                    err = f"repair:{exc_rep}"
            elif arm == "Projected":
                sol_vec = plan.recover(orig_model, work_model)
                orig_ok, max_lin, max_qc, max_bnd, max_int, exact_obj = verify_original_model(orig_model, sol_vec)
        except Exception as exc:
            orig_ok = False
            err = str(exc)
    t_rec = clock() - tr0

    if owns_work and work_model is not None:
        work_model.dispose()

    tot_incl = t_recog + t_build + t_solve + t_rec
    tot_direct = t_build + t_solve + t_rec
    feas_any = (orig_ok is True) or (arm == "Persp_NoLink" and repaired_ok is True)
    obj_rec = exact_obj if (orig_ok is True) else (repaired_obj if (arm == "Persp_NoLink" and repaired_ok is True) else None)
    rg_post = ((obj_rec - bound) / max(1e-10, abs(obj_rec))) if (obj_rec is not None and bound is not None) else None

    closed_critA = (status == 2) and feas_any and (tot_incl <= tl + 1e-6)
    closed_critB = closed_critA and (rg_post is not None) and (abs(rg_post) <= 1e-4 + 1e-12)
    closed_critBo = closed_critB and (orig_ok is True)

    return {
        "arm": arm,
        "seed": seed,
        "fallback": fallback,
        "dims": dims,
        "root_lp": root_lp,
        "root_lp_status": root_lp_st,
        "root_lp_s": root_lp_t,
        "status": status,
        "raw_obj": raw_obj,
        "exact_obj": exact_obj,
        "repaired_obj": repaired_obj,
        "bound": bound,
        "rel_gap_postrec": rg_post,
        "nodes": nodes,
        "t_recog_s": round(t_recog, 6),
        "t_build_s": round(t_build, 6),
        "t_solve_s": round(t_solve, 6),
        "t_recover_s": round(t_rec, 6),
        "t_total_incl_s": round(tot_incl, 6),
        "t_direct_s": round(tot_direct, 6),
        "orig_ok": orig_ok,
        "repaired_ok": repaired_ok,
        "max_lin_vio": max_lin,
        "max_qc_vio": max_qc,
        "max_bnd_vio": max_bnd,
        "max_int_vio": max_int,
        "closed_critA": closed_critA,
        "closed_critB": closed_critB,
        "closed_critBo": closed_critBo,
        "err": err,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--core", type=int, required=True)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    avail = sorted(os.sched_getaffinity(0))
    pin = avail[args.core % len(avail)]
    os.sched_setaffinity(0, {pin})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"fup1_s{args.slot:02d}_affinity.json"), "w", encoding="utf-8") as f:
        json.dump({"slot": args.slot, "pid": os.getpid(), "host": socket.gethostname(), "avail": avail, "mask": aff, "ok": aff == [pin]}, f)

    items, zip_path = build_item_list()
    if args.smoke:
        # 1 BildeKrarup_B, 1 Kratica_MP, 1 CLSA_GapA (zeros + 30000x ratio), 1 squfl010-025persp
        smoke_ids = {"ufl:BildeKrarup_B/B1.1", "ufl:Kratica_MP/MP1", "ufl:CLSA_GapA/332GapAS.txt", "squfl_persp:squfl010-025"}
        my_items = [x for x in items if x["id"] in smoke_ids]
        seeds = [0]
        tl = 15.0
    else:
        my_items = [x for i, x in enumerate(items) if i % args.n_slots == args.slot]
        seeds = SEEDS
        tl = args.tl

    panel_zip_bytes = inputs.read("panel.zip")

    out_path = os.path.join(args.out_dir, f"fup1_s{args.slot:02d}.jsonl")
    with gp.Env(empty=True) as env, zipfile.ZipFile(zip_path) as ufl_zip, zipfile.ZipFile(io.BytesIO(panel_zip_bytes)) as panel_zip, tempfile.TemporaryDirectory() as tmpdir, open(out_path, "w", encoding="utf-8") as fout:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for it in my_items:
            t_load0 = clock()
            orig_m = load_orig_model(it, env, ufl_zip, panel_zip, tmpdir)
            t_load = clock() - t_load0
            runs = []
            for s in seeds:
                arm_order = ARMS if (s % 2 == 0) else list(reversed(ARMS))
                for arm in arm_order:
                    r = run_arm(orig_m, env, arm, s, tl, do_root=(s == 0))
                    runs.append(r)
            orig_m.dispose()
            rec = {
                "id": it["id"],
                "tier": it["tier"],
                "family": it["family"],
                "host": socket.gethostname(),
                "slot": args.slot,
                "mask": aff,
                "tl": tl,
                "t_load_s": round(t_load, 4),
                "runs": runs,
            }
            fout.write(json.dumps(rec, allow_nan=False) + "\n")
            fout.flush()
            if args.smoke:
                lps = {r["arm"]: r["root_lp"] for r in runs if r["seed"] == 0}
                print(
                    f"[SMOKE] {it['id']:28s} | LPs={ {k: round(v,2) if v else None for k,v in lps.items()} } | "
                    + " ".join(f"{r['arm']}:st={r['status']},ok={r['orig_ok']},rep={r['repaired_ok']},t={r['t_total_incl_s']:.2f}s" for r in runs),
                    flush=True,
                )
            else:
                print(f"[FUP1 s{args.slot:02d}] {it['id']} done", flush=True)
    print(f"[FUP1 s{args.slot:02d}] COMPLETE ({len(my_items)} inst)", flush=True)


if __name__ == "__main__":
    main()
