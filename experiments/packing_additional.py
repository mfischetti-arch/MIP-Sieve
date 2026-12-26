"""Bin packing, second panel: 40 more BPPLIB vectors, each in the plain and T formulations, three seeds, one thread.

Same methods as packing_first.py, without the aggressive presolve.
"""
import argparse
import hashlib
import json
import math
import os
import socket
import zipfile
from time import perf_counter as clock

import gurobipy as gp

import inputs
from packing_first import solve_bpp_arm

SEEDS = [0, 1, 2]
ARMS = ["Native_Def", "Native_WarmStart", "ArcFlow_Only", "Sieve_v11"]


def build_bpp_model(env, text, form):
    """Exact textbook ('plain') and triangular ('T') assignment model builder with k = BFD bins."""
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
    if form == "T":
        for j in range(k - 1):
            m.addConstr(y[j] >= y[j + 1])
        for i in range(n):
            for j in range(i + 1, k):
                x[i, j].UB = 0.0
    elif form != "plain":
        raise ValueError(form)
    m.update()
    return m, k


def build_item_list():
    prereg = inputs.listing("bpplib40.json")
    zip_path = inputs.members(prereg["zip_file"], prereg["vectors"], "zip_member", "raw_sha256")
    items = []
    for v in prereg["vectors"]:
        for form in prereg["formulations"]:
            items.append({
                "id": f"bpp40_{form}:{v['family']}/{v['filename']}",
                "vector_id": v["id"],
                "family": v["family"],
                "filename": v["filename"],
                "form": form,
                "zip_member": v["zip_member"],
                "raw_sha": v["raw_sha256"],
                "n": v["n"],
                "C": v["C"],
            })
    assert len(items) == 80, f"Expected 80 models (40 vectors x 2 forms), got {len(items)}"
    return items, zip_path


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
    with open(os.path.join(args.out_dir, f"fup2_s{args.slot:02d}_affinity.json"), "w", encoding="utf-8") as f:
        json.dump({"slot": args.slot, "pid": os.getpid(), "host": socket.gethostname(), "avail": avail, "mask": aff, "ok": aff == [pin]}, f)

    items, zip_path = build_item_list()
    if args.smoke:
        # 2 models: one plain, one T
        my_items = [items[0], items[1]]
        seeds = [0]
        tl = 15.0
    else:
        my_items = [x for i, x in enumerate(items) if i % args.n_slots == args.slot]
        seeds = SEEDS
        tl = args.tl

    out_path = os.path.join(args.out_dir, f"fup2_s{args.slot:02d}.jsonl")
    with gp.Env(empty=True) as env, zipfile.ZipFile(zip_path) as bzip, open(out_path, "w", encoding="utf-8") as fout:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for it in my_items:
            raw = bzip.read(it["zip_member"])
            assert hashlib.sha256(raw).hexdigest() == it["raw_sha"]
            t_b0 = clock()
            orig_m, k_bfd = build_bpp_model(env, raw.decode("latin1"), it["form"])
            t_mod = clock() - t_b0
            runs = []
            for s in seeds:
                arm_order = ARMS if (s % 2 == 0) else list(reversed(ARMS))
                for arm in arm_order:
                    r = solve_bpp_arm(orig_m, env, arm, s, tl)
                    runs.append(r)
            orig_m.dispose()
            rec = {
                "id": it["id"],
                "vector_id": it["vector_id"],
                "family": it["family"],
                "filename": it["filename"],
                "form": it["form"],
                "n": it["n"],
                "C": it["C"],
                "k_bfd": k_bfd,
                "host": socket.gethostname(),
                "slot": args.slot,
                "mask": aff,
                "tl": tl,
                "t_model_build_s": round(t_mod, 4),
                "runs": runs,
            }
            fout.write(json.dumps(rec, allow_nan=False) + "\n")
            fout.flush()
            if args.smoke:
                print(
                    f"[SMOKE BPP40] {it['id']} (k={k_bfd}): "
                    + " | ".join(f"{r['arm']}:{r['route']}:cl={r['closed_within_tl']},ok={r['orig_ok']},t={r['t_total_incl_s']:.2f}s" for r in runs),
                    flush=True,
                )
            else:
                print(f"[FUP2 s{args.slot:02d}] {it['id']} done", flush=True)
    print(f"[FUP2 s{args.slot:02d}] COMPLETE ({len(my_items)} models)", flush=True)


if __name__ == "__main__":
    main()
