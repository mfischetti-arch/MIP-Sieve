"""Benders decomposition against Project. One process, one core, one subset (slot) of the inputs.

Blocks: synth (synthetic inputs), smoke (gs250a-1), kg (30 inputs), ufl (the 40 UflLib inputs).
Methods: Project, Benders (benders.py), Benders-base (no in-out loop and no heuristic, KG only) and FLS, the original
code of Fischetti, Ljubic and Sinnl (2017), which runs only if its executable is given with --fls.
"""
import argparse
import io
import json
import math
import os
import re
import socket
import subprocess
import tempfile
import zipfile
from time import perf_counter as clock
import numpy as np
import gurobipy as gp

import inputs
from mip_sieve import location
from mip_sieve import facility as flt
import location_kg as e1
import location_ufllib as f1
import benders as qb
import synthetic as synth


def items(block, per_class):
    """List of (id, class, f, c, methods) in a fixed order."""
    if block == "synth":
        return [(f"synth:{k}-{i}", k, *synth.instance(k, i), ["Project", "Benders", "FLS"])
                for i in range(per_class) for k in synth.CLASSES]
    if block == "ufl":
        prereg = inputs.listing("ufllib40.json")
        listed, path = ufl_items(prereg)
        with zipfile.ZipFile(path) as z:
            return [(it["id"], it["family"], *(f1.parse_simple if it["format"] == "simple" else f1.parse_orlib_m)(
                z.read(it["raw_member_in_zip"])), ["Project", "Benders"]) for it in listed]
    out = []
    raw = inputs.read("kg.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for key in sorted(z.namelist()):
            name = re.search(r"g[as]250[abc]-\d", key).group()
            arms = ["Project", "Benders", "FLS"] + (["Benders-base"] if block == "kg" else [])
            if block == "kg" or name == "gs250a-1":
                out.append((f"kg:{name}", name[:6], *e1.read_kg_raw(z.read(key)), arms))
    assert len(out) == (30 if block == "kg" else 1)
    return out


def ufl_items(prereg):
    path = inputs.members(prereg["zip_file"], prereg["instances"], "raw_member_in_zip", "raw_sha256")
    assert len(prereg["instances"]) == 40
    return prereg["instances"], path


def run_fls(exe, f, c, seed, tl, tmp):
    """Original code on a file in UflLib format. The time is the one it declares, without reading the file."""
    path = os.path.join(tmp, f"i{os.getpid()}")
    with open(path, "w", newline="\n") as fh:
        fh.write(f"FILE: i\n{len(f)} {c.shape[1]} 0\n")
        for i in range(len(f)):
            fh.write(f"{i + 1} {f[i]:.17g} " + " ".join(f"{v:.17g}" for v in c[i]) + "\n")
    cmd = [exe, "-input", path, "-q", "-threads", "1", "-time_limit", str(tl), "-seed", str(seed), "-memory", "2500"]
    p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, errors="replace", timeout=tl + 120)
    os.remove(path)
    stat = [l for l in p.stdout.splitlines() if l.strip().startswith("STAT;")]
    if p.returncode or not stat:
        raise RuntimeError(f"FLS exit {p.returncode}: {p.stdout[-300:]}")
    v = [s.strip() for s in stat[-1].split(";")]
    tail = p.stdout.split("LOCATIONS OUT of", 1)[1].split(":\n", 1)[1]
    opened = [int(s) - 1 for s in tail.split("\n\n")[0].split()]
    mask = np.zeros(len(f), dtype=int)
    mask[opened] = 1
    return mask, {"status": 2 if v[11] == "1" else 9, "bound": float(v[6]), "t_build_solve_s": float(v[9]),
                  "t_root_s": float(v[10]), "nodes": float(v[13])}


def run_arm(orig, plan_cost, env, arm, seed, tl, exe, tmp):
    f, c = plan_cost
    r = {"arm": arm, "seed": seed, "status": None, "bound": None, "exact_obj": None, "orig_ok": None, "err": None,
         "t_recog_s": 0.0, "t_recover_s": 0.0}
    t0 = clock()
    plan = location.recognize(orig)
    r["t_recog_s"] = clock() - t0
    assert plan is not None
    vec, mip = None, None
    try:
        if arm == "FLS":
            mask, info = run_fls(exe, f, c, seed, tl - r["t_recog_s"], tmp)
            r.update(info)
        else:
            t1 = clock()
            if arm == "Project":
                mip, _ = flt.build_location_compact(plan, env)
                info = {"t_build_s": clock() - t1}
                mip.Params.Threads, mip.Params.Seed = 1, seed
                mip.Params.TimeLimit = max(0.0, tl - r["t_recog_s"] - info["t_build_s"])
                mip.optimize()
            else:
                mip, info = qb.solve(plan, env, seed, tl - r["t_recog_s"], base=arm == "Benders-base")
            r.update(info)
            r["t_build_solve_s"] = clock() - t1
            r.update(status=int(mip.Status), nodes=float(mip.NodeCount))
            if math.isfinite(mip.ObjBound) and abs(mip.ObjBound) < 1e90:
                r["bound"] = float(mip.ObjBound)
        t2 = clock()
        if arm == "FLS":
            vec = plan.lift(mask)
        elif mip.SolCount:
            vec = plan.recover(orig, mip)
        if vec is not None:
            ok, *_, p = flt.verify_original_model(orig, vec)
            r.update(orig_ok=bool(ok), exact_obj=float(p))
        r["t_recover_s"] = clock() - t2
    except Exception as exc:
        r["err"] = repr(exc)[:400]
        r["orig_ok"] = False
        r.setdefault("t_build_solve_s", tl)
    finally:
        if mip is not None:
            mip.dispose()
    r["t_total_s"] = r["t_recog_s"] + r["t_build_solve_s"] + r["t_recover_s"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["synth", "smoke", "kg", "ufl"], required=True)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--n-slots", type=int, default=1)
    ap.add_argument("--core", type=int)
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", help="replaces the methods of the block")
    ap.add_argument("--fls", help="executable of the original code, not distributed here")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    mask = None
    if a.core is not None:
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[a.core]})
        mask = sorted(os.sched_getaffinity(0))
    os.makedirs(a.out_dir, exist_ok=True)
    todo = [(k, it) for k, it in enumerate(items(a.block, a.per_class)) if k % a.n_slots == a.slot]
    with gp.Env(empty=True) as env, tempfile.TemporaryDirectory() as tmp, \
            open(os.path.join(a.out_dir, f"{a.block}_s{a.slot:02d}.jsonl"), "w", encoding="utf-8") as out:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        f, c = synth.instance("gs250a", 99)                 # warm-up outside the measures
        warm = e1.build_kg_perspective(env, f, c)
        for arm in ("Project", "Benders", *(["FLS"] if a.fls else [])):
            run_arm(warm, (f, c), env, arm, 0, 60.0, a.fls, tmp)
        warm.dispose()
        for k, (iid, cls, f, c, arms) in todo:
            arms = [x for x in (a.arms or arms) if x != "FLS" or a.fls]
            orig = e1.build_kg_perspective(env, f, c)
            runs = []
            for s in a.seeds:
                shift = (k + s) % len(arms)
                for arm in arms[shift:] + arms[:shift]:
                    runs.append(run_arm(orig, (f, c), env, arm, s, a.tl, a.fls, tmp))
            orig.dispose()
            out.write(json.dumps({"id": iid, "cls": cls, "block": a.block, "tl": a.tl, "host": socket.gethostname(),
                                  "slot": a.slot, "mask": mask, "gurobi": list(gp.gurobi.version()), "runs": runs},
                                 allow_nan=False) + "\n")
            out.flush()
            print(iid, " ".join(f"{r['arm']}/{r['seed']}:{r['t_build_solve_s']:.2f}s" + (" ERR" if r["err"] else "")
                                for r in runs), flush=True)
    print("COMPLETE", a.block, a.slot, len(todo), flush=True)


if __name__ == "__main__":
    main()
