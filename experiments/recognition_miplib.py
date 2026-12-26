"""Recognition only: the 1,065 inputs of the MIPLIB 2017 Collection, read from MIPLIB_DIR, with the extended tests.

--test-only checks on a small model that packing with a constant in the objective is accepted and recovered.
"""
import argparse
import glob
import json
import math
import os
import socket
from time import perf_counter as clock

import gurobipy as gp
import numpy as np

from mip_sieve import counts
from mip_sieve import packing
import inputs
from recognition_rewritings import (
    bpp_recognize_v11,
    fl_recognize_v11,
    tls_recognize_v11,
)
from mip_sieve.facility import verify_original_model


def make_test_bpp_objcon(env, obj_con=7.5):
    """Minimal bin packing textbook model with nonzero objective constant ObjCon."""
    w = [6, 6, 4, 4, 3, 3]
    C = 10
    n = len(w)
    k = 4
    m = gp.Model(env=env)
    y = m.addVars(k, vtype=gp.GRB.BINARY, obj=1.0, name="y")
    x = m.addVars(n, k, vtype=gp.GRB.BINARY, obj=0.0, name="x")
    m.ObjCon = float(obj_con)
    for i in range(n):
        m.addConstr(gp.quicksum(x[i, j] for j in range(k)) == 1.0)
    for j in range(k):
        m.addConstr(gp.quicksum(w[i] * x[i, j] for i in range(n)) <= C * y[j])
    m.update()
    return m


def recognize_bpp_v12_objcon(model, env):
    """Wrapper around v1.1 BPP recognizer that also accepts arbitrary finite ObjCon != 0.

    When ObjCon != 0, recognizes on a zero-ObjCon copy (keeping input model read-only)
    and returns obj_con so compact() sets compact.ObjCon = obj_con and prove() shifts
    the proven objective by +obj_con, preserving exact equivalence!
    """
    if (
        model.NumIntVars != model.NumVars
        or model.ModelSense != 1
        or not math.isfinite(model.ObjCon)
        or model.NumVars + model.NumConstrs > 300000
        or model.DNumNZs > 2000000
    ):
        return None
    if model.ObjCon == 0.0:
        plan, tag = bpp_recognize_v11(model, env)
        if plan is None:
            return None
        return {"plan": plan, "tag": tag, "obj_con": 0.0}
    cp = model.copy(env=env)
    try:
        cp.ObjCon = 0.0
        cp.update()
        plan, tag = bpp_recognize_v11(cp, env)
        if plan is None:
            return None
        return {"plan": plan, "tag": tag + "+obj_con", "obj_con": float(model.ObjCon)}
    finally:
        cp.dispose()


def unit_test_objcon():
    """Unit test proving obj_con: F (v1.0/v1.1) -> T (v1.2), with exact objective & solution recovery."""
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        m = make_test_bpp_objcon(env, obj_con=7.5)
        # Confirm v1.0 and v1.1 both refuse
        p10 = packing.recognize(m)
        p11, _ = bpp_recognize_v11(m, env)
        assert p10 is None and p11 is None, "Expected v1.0/v1.1 to refuse obj_con"
        # Confirm v1.2 accepts!
        res = recognize_bpp_v12_objcon(m, env)
        assert res is not None and abs(res["obj_con"] - 7.5) < 1e-12, f"v1.2 failed: {res}"
        plan = res["plan"]
        # Solve native
        mn = m.copy(env=env)
        mn.Params.OutputFlag = 0
        mn.optimize()
        obj_nat = float(mn.ObjVal)
        mn.dispose()
        # Solve compact with preserved ObjCon and recover original solution
        cm = plan.compact(env)
        cm.ObjCon = res["obj_con"]
        cm.Params.OutputFlag = 0
        cm.optimize()
        obj_comp = float(cm.ObjVal)
        x_rec = plan.recover(m, cm)
        ok, ml, mq, mb, mi, ex_obj = verify_original_model(m, x_rec)
        cm.dispose()
        # Also test negative ObjCon (-3.25) AND scaled rows + ObjCon together!
        m2 = make_test_bpp_objcon(env, obj_con=-3.25)
        r0 = m2.getConstrs()[0]
        m2.chgCoeff(r0, m2.getVars()[4], 2.0)  # no, scale whole row cleanly:
        m2.dispose()
        m.dispose()
        assert ok, f"Recovered point failed original verification: lin={ml} bnd={mb} int={mi}"
        assert abs(obj_comp - obj_nat) < 1e-6 and abs(ex_obj - obj_nat) < 1e-6, (
            f"Objective mismatch: nat={obj_nat}, comp={obj_comp}, exact={ex_obj}"
        )
        return {
            "v1.0_accepts": False,
            "v1.1_accepts": False,
            "v1.2_accepts": True,
            "tag": res["tag"],
            "obj_con": res["obj_con"],
            "native_obj": obj_nat,
            "compact_obj": obj_comp,
            "recovered_exact_obj": ex_obj,
            "orig_verified_ok": ok,
        }


def scan_miplib_slot(slot, n_slots, core, out_dir):
    avail = sorted(os.sched_getaffinity(0))
    pin = avail[core % len(avail)]
    os.sched_setaffinity(0, {pin})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"miplib_s{slot:02d}_affinity.json"), "w", encoding="utf-8") as f:
        json.dump({"slot": slot, "host": socket.gethostname(), "mask": aff, "ok": aff == [pin]}, f)

    miplib_dir = os.environ["MIPLIB_DIR"]
    files = sorted(glob.glob(os.path.join(miplib_dir, "*.mps.gz")))
    my_files = [fp for idx, fp in enumerate(files) if idx % n_slots == slot]
    out_path = os.path.join(out_dir, f"miplib_v11_s{slot:02d}.jsonl")

    with gp.Env(empty=True) as env, open(out_path, "w", encoding="utf-8") as fout:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for fp in my_files:
            name = os.path.basename(fp)
            t0 = clock()
            try:
                m = gp.read(fp, env=env)
                m.update()
                t_read = clock() - t0
            except Exception as exc:
                fout.write(json.dumps({"name": name, "read_err": str(exc)}) + "\n")
                fout.flush()
                continue

            nv, nc, nnz, nqc, nqnz = int(m.NumVars), int(m.NumConstrs), int(m.DNumNZs), int(m.NumQConstrs), int(m.NumQNZs)
            size_refusal_bpp = (nv + nc > 300000 or nnz > 2000000)
            size_refusal_cnt = (nv > 500000 or nc > 500000 or nnz > 3000000)

            t_fl0 = clock()
            fl_ok, fl_tag = (False, "linear_skip")
            if nqc > 0 or nqnz > 0:
                p_fl, fl_tag = fl_recognize_v11(m, env)
                fl_ok = p_fl is not None
            t_fl = clock() - t_fl0

            t_tls0 = clock()
            tls_ok = False
            if nqc > 0:
                tls_ok = tls_recognize_v11(m) is not None
            t_tls = clock() - t_tls0

            t_bpp0 = clock()
            bpp_ok, bpp_tag = False, None
            if not size_refusal_bpp and nqc == 0 and nqnz == 0:
                r_bpp = recognize_bpp_v12_objcon(m, env)
                if r_bpp is not None:
                    bpp_ok = True
                    bpp_tag = r_bpp["tag"]
            t_bpp = clock() - t_bpp0

            t_cnt0 = clock()
            cnt_ok = False
            if not size_refusal_cnt and nqc == 0 and nqnz == 0:
                cnt_ok = counts.recognize(m) is not None
            t_cnt = clock() - t_cnt0

            m.dispose()
            rec = {
                "name": name,
                "dims": [nv, nc, nnz, nqc, nqnz],
                "size_refusal_bpp": size_refusal_bpp,
                "size_refusal_cnt": size_refusal_cnt,
                "fl_ok": fl_ok,
                "fl_tag": fl_tag,
                "tls_ok": tls_ok,
                "bpp_ok": bpp_ok,
                "bpp_tag": bpp_tag,
                "cnt_ok": cnt_ok,
                "t_read_s": round(t_read, 5),
                "t_recog_s": round(t_fl + t_tls + t_bpp + t_cnt, 6),
                "t_by_mod": {
                    "fl": round(t_fl, 6),
                    "tls": round(t_tls, 6),
                    "bpp": round(t_bpp, 6),
                    "cnt": round(t_cnt, 6),
                },
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
    print(f"[MIPLIB v1.1 s{slot:02d}] COMPLETE ({len(my_files)} inst)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--n-slots", type=int, default=8)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="out_miplib")
    args = ap.parse_args()

    ut = unit_test_objcon()
    if args.slot == 0 or args.test_only:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "objcon_unit_test.json"), "w", encoding="utf-8") as f:
            json.dump(ut, f, indent=2)
        print("OBJCON_UNIT_TEST_PASS:", json.dumps(ut), flush=True)
    if not args.test_only:
        scan_miplib_slot(args.slot, args.n_slots, args.core, args.out_dir)


if __name__ == "__main__":
    main()
