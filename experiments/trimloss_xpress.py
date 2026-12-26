"""Trim loss with Xpress 10.0.0, each case in a process of its own."""
import argparse
import ctypes
import glob
import json
import os
import socket
import subprocess
import sys
import tempfile
from time import perf_counter as clock

import inputs
from mip_sieve import tls303
from trimloss_solvers import SEEDS, TLS_IDS, run_xpress

ARMS = ["Conic_Native", "PartialTransport", "Compact_Lin"]


def cmd_single(args):
    avail = sorted(os.sched_getaffinity(0))
    if args.core in avail:
        os.sched_setaffinity(0, {args.core})
    raw = inputs.read(f"tls{args.tls_id}.cbf.gz")
    m = tls303.Input(raw)
    xlib = ctypes.CDLL(os.path.join(os.environ["XPRESSDIR"], "lib", "libxprs.so"))
    assert xlib.XPRSinit(None) == 0
    with tempfile.TemporaryDirectory() as tmpdir:
        res = run_xpress(xlib, m, args.arm, args.seed, args.tl, tmpdir)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        xlib.XPRSfree()
    except Exception:
        pass
    os._exit(0)


def cmd_worker(args):
    avail = sorted(os.sched_getaffinity(0))
    pin = avail[args.core % len(avail)]
    os.sched_setaffinity(0, {pin})
    aff = sorted(os.sched_getaffinity(0))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"exp3a_xpress_s{args.slot}_affinity.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "engine": "xpress",
                "slot": args.slot,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "avail": avail,
                "mask": aff,
                "ok": aff == [pin],
            },
            f,
        )

    ids = [5] if args.smoke else TLS_IDS
    seeds = [0] if args.smoke else SEEDS
    tl = 10.0 if args.smoke else args.tl

    pairs = [(i, s) for i in ids for s in seeds]
    my_pairs = [p for idx, p in enumerate(pairs) if idx % args.n_slots == args.slot]
    my_tasks = [(i, s, arm) for (i, s) in my_pairs for arm in (ARMS if s % 2 == 0 else list(reversed(ARMS)))]

    out_path = os.path.join(args.out_dir, f"exp3a_xpress_slot{args.slot}.jsonl")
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
                    "engine": "xpress10",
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
                "engine": "xpress",
                "host": socket.gethostname(),
                "mask": aff,
                "tl": tl,
                "run": r,
            }
            fout.write(json.dumps(rec, allow_nan=False) + "\n")
            fout.flush()
            print(
                f"[EXP3A_XPRESS s{args.slot}] tls{i} {arm} seed={s} st={r['status']} cl={r['closed_within_tl']} t={r['t_total_incl_s']:.2f}s rc={proc.returncode}",
                flush=True,
            )


def cmd_merge(args):
    files = sorted(glob.glob(os.path.join(args.out_dir, "exp3a_xpress_slot*.jsonl")))
    by_id = {}
    meta = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                tid = d["tls_id"]
                by_id.setdefault(tid, []).append(d["run"])
                meta[tid] = (d["host"], d["tl"])
    out_merged = os.path.join(args.out_dir, "exp3a_tls_xpress.jsonl")
    arm_rank = {a: k for k, a in enumerate(ARMS)}
    with open(out_merged, "w", encoding="utf-8") as fout:
        for tid in sorted(by_id.keys()):
            runs = sorted(by_id[tid], key=lambda r: (r["seed"], arm_rank.get(r["arm"], 99)))
            host, tl = meta[tid]
            fout.write(
                json.dumps(
                    {
                        "tls_id": tid,
                        "engine": "xpress",
                        "host": host,
                        "mask": [0, 1, 2, 3],
                        "tl": tl,
                        "runs": runs,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
    print(f"[EXP3A_XPRESS MERGE] wrote {len(by_id)} instances to {out_merged}", flush=True)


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
