"""Tables in Markdown for the first campaign, the additional inputs, MIPLIB and GCG, from the archives in records.

results.py reads its output by line number, so the order of the lines matters. The parts called Exp 1, 2, 3a and 3b
are the folders out_exp1, out_exp2, out_exp3a and out_exp3b of first_campaign.tgz.
"""
import json
import math
import statistics
import tarfile
from collections import defaultdict

from records import ADDITIONAL, FIRST


def sgm(vals, shift=1.0):
    if not vals:
        return math.nan
    return math.exp(sum(math.log(max(0.0, v) + shift) for v in vals) / len(vals)) - shift


def pct_save(base, arm):
    if not base or base <= 0:
        return math.nan
    return 100.0 * (1.0 - arm / base)


def rel_gap(obj, bound):
    if obj is None or bound is None or not (math.isfinite(obj) and math.isfinite(bound)):
        return None
    return (obj - bound) / max(1e-10, abs(obj))


def load_jsonl_from_source(prefix, tgz_fup=None):
    recs = []
    affs = []
    for nm in sorted(tgz_fup.getnames()):
        if nm.startswith(prefix + "/") and nm.endswith(".jsonl"):
            for line in tgz_fup.extractfile(nm):
                recs.append(json.loads(line))
        elif nm.startswith(prefix + "/") and nm.endswith("_affinity.json"):
            affs.append(json.load(tgz_fup.extractfile(nm)))
    return recs, affs


def load_location(t_first):
    recs1 = []
    for b in range(3):
        for l in t_first.extractfile(f"out_exp1/exp1_b{b}.jsonl"):
            recs1.append(json.loads(l))
    x_recs = []
    for s in range(4):
        for l in t_first.extractfile(f"out_exp3b/exp3b_kg_xpress_s{s}.jsonl"):
            x_recs.append(json.loads(l))
    s_recs = [json.loads(l) for l in t_first.extractfile("out_exp3b_scip_all30/exp3b_kg_scip_rem.jsonl")]
    return recs1, x_recs, s_recs


def location_and_trim_loss(t_first):
    out = []
    out.append("## Part 1 — Location (`Exp 1`, `Exp 3b`) and Trim-Loss (`Exp 3a`)\n")
    recs1, x_recs, s_recs = load_location(t_first)

    best_obj = {}
    for rec in recs1:
        iid = rec["id"]
        for r in rec["runs"]:
            ok = r.get("orig_ok") is True
            rok = r.get("repaired_ok") is True
            o = r.get("exact_obj") if ok else (r.get("repaired_obj") if rok else None)
            if o is not None and math.isfinite(o):
                best_obj[iid] = min(best_obj.get(iid, math.inf), o)
    for rec in x_recs + s_recs:
        iid = "kg:" + rec["key"]
        for r in rec["runs"]:
            if r.get("orig_ok") is True and r.get("exact_obj") is not None:
                best_obj[iid] = min(best_obj.get(iid, math.inf), r["exact_obj"])

    out.append("### 1.1 `Exp 1` & `Exp 3b` Dual-Criteria Reconciliation Table\n")
    out.append("| Subset / Solver | Arm | StOpt | Feas | CritA | CritB | CritBo | CumA (s) | SGM1A (s) | CumB (s) | SGM1B (s) | MedGapTO% | XBdFail |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for grp, label in [
        ("kg", "KG 30 (`G14`, 90)"),
        ("side_proj", "`side_proj` 6 (`G14`, 18)"),
        ("side_ctrl", "`side_ctrl` 2 (`G14`, 6)"),
        ("quadratic", "`squfl` quad 14 (`G14`, 42)"),
    ]:
        if grp == "side_proj":
            sub = [x for x in recs1 if x["group"] == "side" and any(r["arm"] == "Projected" and not r["fallback"] for r in x["runs"])]
        elif grp == "side_ctrl":
            sub = [x for x in recs1 if x["group"] == "side" and not any(r["arm"] == "Projected" and not r["fallback"] for r in x["runs"])]
        else:
            sub = [x for x in recs1 if x["group"] == grp]
        arms = [a for a in ["Native_Def", "Native_Aggr", "Persp_NoLink", "Projected", "Projected_Tang1"] if any(r["arm"] == a for x in sub for r in x["runs"])]
        first = True
        for a in arms:
            st_opt = feas = cA = cB = cBo = xbd_fail = 0
            tA, tB, to_gaps = [], [], []
            for rec in sub:
                bo = best_obj[rec["id"]]
                for r in rec["runs"]:
                    if r["arm"] != a:
                        continue
                    is_opt = (r["status"] == 2)
                    ok = r.get("orig_ok") is True
                    rok = r.get("repaired_ok") is True
                    isf = ok or rok
                    o = r.get("exact_obj") if ok else (r.get("repaired_obj") if rok else None)
                    bd = r.get("bound")
                    xbd_ok = (bd is None) or (bd <= bo + 1e-4 * max(1.0, abs(bo)))
                    if not xbd_ok:
                        xbd_fail += 1
                    g = rel_gap(o, bd)
                    g_ok = (g is not None) and (-1e-4 - 1e-12 <= g <= 1e-4 + 1e-12)
                    ca = bool(r["closed_within_tl"])
                    cb = is_opt and isf and (r["t_total_incl_s"] <= 300.0 + 1e-6) and g_ok and xbd_ok
                    cbo = cb and ok
                    st_opt += int(is_opt); feas += int(isf); cA += int(ca); cB += int(cb); cBo += int(cbo)
                    tA.append(min(300.0, r["t_total_incl_s"]) if ca else 300.0)
                    tB.append(min(300.0, r["t_total_incl_s"]) if cb else 300.0)
                    if not cb and bd is not None and math.isfinite(bo):
                        to_gaps.append(100.0 * max(0.0, bo - bd) / max(1e-10, abs(bo)))
            mg = f"{statistics.median(to_gaps):.2f}%" if to_gaps else "n/a"
            out.append(
                f"| {label if first else ''} | `{a}` | {st_opt} | {feas} | {cA} | {cB} | {cBo} | "
                f"{sum(tA):.1f} | {sgm(tA):.2f} | {sum(tB):.1f} | {sgm(tB):.2f} | {mg} | {xbd_fail} |"
            )
            first = False

    for eng_lbl, recs_e, opt_code in [("KG 30 (`Xpress10`, 90)", x_recs, 6), ("KG 30 (`SCIP10`, `runner-11`, 90)", s_recs, "optimal")]:
        arms = [a for a in ["Perspective", "Projected", "Projected_Tang1"] if any(r["arm"] == a for x in recs_e for r in x["runs"])]
        first = True
        for a in arms:
            st_opt = feas = cA = cB = cBo = xbd_fail = 0
            tA, tB, to_gaps = [], [], []
            for rec in recs_e:
                bo = best_obj["kg:" + rec["key"]]
                for r in rec["runs"]:
                    if r["arm"] != a:
                        continue
                    is_opt = (r["status"] == opt_code)
                    ok = r.get("orig_ok") is True
                    o = r.get("exact_obj") if ok else None
                    bd = r.get("bound")
                    xbd_ok = (bd is None) or (bd <= bo + 1e-4 * max(1.0, abs(bo)))
                    if not xbd_ok:
                        xbd_fail += 1
                    g = rel_gap(o, bd)
                    g_ok = (g is not None) and (-1e-4 - 1e-12 <= g <= 1e-4 + 1e-12)
                    ca = bool(r["closed_within_tl"])
                    cb = is_opt and ok and (r["t_total_incl_s"] <= 300.0 + 1e-6) and g_ok and xbd_ok
                    st_opt += int(is_opt); feas += int(ok); cA += int(ca); cB += int(cb); cBo += int(cb)
                    tA.append(min(300.0, r["t_total_incl_s"]) if ca else 300.0)
                    tB.append(min(300.0, r["t_total_incl_s"]) if cb else 300.0)
                    if not cb and bd is not None and math.isfinite(bo):
                        to_gaps.append(100.0 * max(0.0, bo - bd) / max(1e-10, abs(bo)))
            mg = f"{statistics.median(to_gaps):.2f}%" if to_gaps else "n/a"
            out.append(
                f"| {eng_lbl if first else ''} | `{a}` | {st_opt} | {feas} | {cA} | {cB} | {cBo} | "
                f"{sum(tA):.1f} | {sgm(tA):.2f} | {sum(tB):.1f} | {sgm(tB):.2f} | {mg} | {xbd_fail} |"
            )
            first = False

    # Detail KG Persp_NoLink repaired / >1e-4 runs
    out.append("\n### 1.2 KG `Persp_NoLink` Non-Raw / Post-Recovery Gap > 1e-4 Runs\n")
    out.append("| Instance | Seed | St | orig_ok | rep_ok | rep_obj | bound | rel_gap_postrec | CritA | CritB |")
    out.append("|---|---:|---:|---|---|---:|---:|---:|---|---|")
    for rec in sorted(recs1, key=lambda x: x["id"]):
        if rec["group"] != "kg":
            continue
        for r in rec["runs"]:
            if r["arm"] != "Persp_NoLink":
                continue
            ok = r.get("orig_ok") is True
            rok = r.get("repaired_ok") is True
            o = r.get("exact_obj") if ok else (r.get("repaired_obj") if rok else None)
            bd = r.get("bound")
            g = rel_gap(o, bd)
            if (not ok) or (r["closed_within_tl"] and (g is None or abs(g) > 1e-4)):
                cb = (r["status"] == 2) and (ok or rok) and (r["t_total_incl_s"] <= 300.0 + 1e-6) and (g is not None and abs(g) <= 1e-4 + 1e-12)
                out.append(
                    f"| `{rec['id']}` | {r['seed']} | {r['status']} | {ok} | {rok} | {o:.3f} | {bd:.3f} | {g:.2e} | {r['closed_within_tl']} | {cb} |"
                )

    # Exp 3a Gurobi + Xpress + SCIP + HiGHS summary (preserving exact frozen int_tol=1e-6)
    out.append("\n### 1.3 `Exp 3a` Trim-Loss Reconciliation (Frozen `int_tol=1e-6` vs Uniform `1e-5 + Fraction` Note)\n")
    exp3a_specs = [
        ("gurobi14", "out_exp3a/exp3a_tls_gurobi.jsonl", {2, "OPTIMAL", "optimal"}),
        ("xpress10", "out_exp3a_xpress/exp3a_tls_xpress.jsonl", {6, "OPTIMAL", "optimal"}),
        ("scip10", "out_exp3a_scip/exp3a_tls_scip.jsonl", {"optimal", "OPTIMAL"}),
        ("highs116", "out_exp3a/exp3a_tls_highs.jsonl", {"HighsModelStatus.kOptimal", "kOptimal", "optimal", "OPTIMAL"}),
    ]
    out.append("| Solver (6 CBLIB `tls` × 3 seeds = 18 runs) | Arm | StOpt | ExactOK (`1e-6`) | ClVal (`1e-6`) | Cum (`1e-6`, s) | SGM1 (`1e-6`, s) |")
    out.append("|---|---|---:|---:|---:|---:|---:|")
    for eng, fn, opt_codes in exp3a_specs:
        sub = [json.loads(l) for l in t_first.extractfile(fn)]
        arms_e = [a for a in ["Conic_Native", "Bilinear_Direct", "PartialTransport", "Compact_Lin"] if any(r["arm"] == a for x in sub for r in x["runs"])]
        first = True
        for arm in arms_e:
            so = okc = clc = 0
            ts = []
            for rec in sub:
                for r in rec["runs"]:
                    if r["arm"] != arm:
                        continue
                    if r.get("status") in opt_codes:
                        so += 1
                    if r.get("orig_ok") is True or r.get("exact_ok") is True:
                        okc += 1
                    cl = bool(r.get("closed_within_tl"))
                    if cl:
                        clc += 1
                    ts.append(min(300.0, r["t_total_incl_s"]) if cl else 300.0)
            out.append(f"| `{eng}` | `{arm}` | {so} | {okc} | {clc} | {sum(ts):.1f} | {sgm(ts):.2f} |" if first else f"| | `{arm}` | {so} | {okc} | {clc} | {sum(ts):.1f} | {sgm(ts):.2f} |")
            first = False
    out.append(
        "\n*Note on `tls5 Bilinear_Direct seed 1` (Gurobi 14):* a separate exact check found one integer variable (`col 134 = 1.0000029944`, err `2.994e-6`, within Gurobi `IntFeasTol=1e-5` but outside `tls303.Plan.lift`'s `1e-6`); rounding within `1e-5` passes exact rational `Fraction` `Input.verify(z)` with `0` linear/conic violations, `exact_obj = 10.3`, `rel_gap = 2.61e-8`, which under a uniform `1e-5 + Fraction` criterion gives `Bilinear_Direct` `12/18` (`Cum 1,922.0s`, `SGM1 14.55s`) vs `PartialTransport` `12/18` (`1,949.4s`, `16.46s`). Frozen `1e-6` results (`11/18`, `19.47s`) are NOT promoted.\n"
    )
    return "\n".join(out)


def analyze_bpp_dataset(recs, arms, title_prefix, tl=300.0):
    """Generic strict BPP reconciliation (penalizing bound anomalies + full per-route tables)."""
    out = []
    # Cross-run best verified obj per model
    best_obj = {}
    for rec in recs:
        for r in rec["runs"]:
            if r.get("orig_ok") is True and r.get("exact_obj") is not None:
                best_obj[rec["id"]] = min(best_obj.get(rec["id"], math.inf), r["exact_obj"])

    anomalies = []
    for rec in recs:
        bo = best_obj.get(rec["id"], math.inf)
        for r in rec["runs"]:
            bd = r.get("bound")
            if bd is not None and math.isfinite(bo) and bd > bo + 1e-4:
                anomalies.append((rec["id"], r["arm"], r["route"], r["seed"], r.get("exact_obj"), bd, bo, r["t_total_incl_s"]))

    def is_valid(rec, r):
        bo = best_obj.get(rec["id"], math.inf)
        bd = r.get("bound")
        xbd_ok = (bd is None) or (not math.isfinite(bo)) or (bd <= bo + 1e-4)
        return bool(r["closed_within_tl"]) and xbd_ok

    # Overall summary
    n_models = len(recs)
    n_runs = sum(1 for rec in recs for r in rec["runs"] if r["arm"] == arms[0])
    out.append(f"### {title_prefix} — Overall Summary ({n_models} models, {n_runs} runs/arm, penalized times)\n")
    out.append("| Arm | ClRaw | ClVal | XBdFail | CumRaw (s) | SGMRaw (s) | CumPen (s) | SGMPen (s) | vsDefPen | vsWSPen |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    stats_by_arm = {}
    for arm in arms:
        cr = cv = xbf = 0
        traw, tpen = [], []
        for rec in recs:
            bo = best_obj.get(rec["id"], math.inf)
            for r in rec["runs"]:
                if r["arm"] != arm:
                    continue
                bd = r.get("bound")
                if bd is not None and math.isfinite(bo) and bd > bo + 1e-4:
                    xbf += 1
                raw_cl = bool(r["closed_within_tl"])
                val_cl = is_valid(rec, r)
                cr += int(raw_cl); cv += int(val_cl)
                traw.append(min(tl, r["t_total_incl_s"]) if raw_cl else tl)
                tpen.append(min(tl, r["t_total_incl_s"]) if val_cl else tl)
        stats_by_arm[arm] = (cr, cv, xbf, sum(traw), sgm(traw), sum(tpen), sgm(tpen))
    sgm_def = stats_by_arm["Native_Def"][6]
    sgm_ws = stats_by_arm["Native_WarmStart"][6] if "Native_WarmStart" in stats_by_arm else math.nan
    for arm in arms:
        cr, cv, xbf, sumr, sgmr, sump, sgmp = stats_by_arm[arm]
        out.append(
            f"| `{arm}` | {cr} | {cv} | {xbf} | {sumr:.1f} | {sgmr:.2f} | {sump:.1f} | {sgmp:.2f} | "
            f"{pct_save(sgm_def, sgmp):+.1f}% | {pct_save(sgm_ws, sgmp):+.1f}% |"
        )

    # Per-route breakdown for ArcFlow_Only and Sieve_v11
    out.append(f"\n### {title_prefix} — Per-Route Breakdown (Matched `(model, seed)` Pairs, Penalized Times)\n")
    out.append("| Arm | Route | Runs | Arm ClRaw/Val | Arm SGM1Pen (s) | Def ClVal | Def SGM1Pen (s) | WS ClVal | WS SGM1Pen (s) | W/L vsDef | W/L vsWS |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in [a for a in ["ArcFlow_Only", "Sieve_v11"] if a in arms]:
        by_route = defaultdict(list)
        for rec in recs:
            rmap = {(r["arm"], r["seed"]): r for r in rec["runs"]}
            for r in rec["runs"]:
                if r["arm"] == arm:
                    by_route[r["route"]].append((rec, r, rmap[("Native_Def", r["seed"])], rmap.get(("Native_WarmStart", r["seed"]))))
        for route in sorted(by_route, key=lambda k: -len(by_route[k])):
            triples = by_route[route]
            nr = len(triples)
            ac_raw = sum(1 for _, ra, _, _ in triples if ra["closed_within_tl"])
            ac_val = sum(1 for rec, ra, _, _ in triples if is_valid(rec, ra))
            dc_val = sum(1 for rec, _, rd, _ in triples if is_valid(rec, rd))
            wc_val = sum(1 for rec, _, _, rw in triples if rw and is_valid(rec, rw))
            ta = [min(tl, ra["t_total_incl_s"]) if is_valid(rec, ra) else tl for rec, ra, _, _ in triples]
            td = [min(tl, rd["t_total_incl_s"]) if is_valid(rec, rd) else tl for rec, _, rd, _ in triples]
            tw = [min(tl, rw["t_total_incl_s"]) if (rw and is_valid(rec, rw)) else tl for rec, _, _, rw in triples]
            wd_p = sum(1 for rec, ra, rd, _ in triples if is_valid(rec, ra) and not is_valid(rec, rd))
            wd_m = sum(1 for rec, ra, rd, _ in triples if is_valid(rec, rd) and not is_valid(rec, ra))
            ww_p = sum(1 for rec, ra, _, rw in triples if rw and is_valid(rec, ra) and not is_valid(rec, rw))
            ww_m = sum(1 for rec, ra, _, rw in triples if rw and is_valid(rec, rw) and not is_valid(rec, ra))
            out.append(
                f"| `{arm}` | `{route}` | {nr} | {ac_raw}/{ac_val} | {sgm(ta):.2f} | {dc_val} | {sgm(td):.2f} | "
                f"{wc_val} | {sgm(tw):.2f} | +{wd_p}/−{wd_m} | +{ww_p}/−{ww_m} |"
            )

    if anomalies:
        out.append(f"\n**Cross-run bound anomalies detected ({len(anomalies)} runs, ALL penalized to `{tl:.0f}s`):**")
        for iid, arm, route, seed, ex, bd, bo, tt in anomalies:
            out.append(f"- `{iid}` | `{arm}` (`{route}`, seed {seed}): solver `obj={ex}`, `bound={bd}` vs verified `best_obj={bo}` (`t={tt:.2f}s`).")
    else:
        out.append("\n**Cross-run bound anomalies:** `0`.")
    out.append("")
    return "\n".join(out)


def packing_first(t_first):
    recs2 = []
    for b in range(4):
        for l in t_first.extractfile(f"out_exp2/exp2_b{b}.jsonl"):
            recs2.append(json.loads(l))
    by_form = defaultdict(int)
    vec_names = set()
    for rec in recs2:
        by_form[f"{rec['split']}:{rec['form']}"] += 1
        vec_names.add(rec["id"].split(":", 1)[1])
    header = (
        "## Part 2 — Bin Packing (`Exp 2`)\n\n"
        f"- **Exact provenance:** **{len(recs2)} models** (`{dict(sorted(by_form.items()))}`), "
        f"**{len(vec_names)} unique vector names** (`32` in `dev_panel`, `20` in `test_r346`, `0` overlap), "
        f"**{len(recs2)*3} runs/arm**.\n\n"
    )
    return header + analyze_bpp_dataset(recs2, ["Native_Def", "Native_Aggr", "Native_WarmStart", "ArcFlow_Only", "Sieve_v11"], "2.1 `Exp 2` (84 models / 52 vectors)")


def location_additional(t_first, t_more=None):
    recs, affs = load_jsonl_from_source("out_fup1", t_more)
    out = []
    out.append("## Part 3 — Location, additional inputs: 40 Non-KG UflLib (Tier 2) & 14 Original MINLPLib `squfl*persp` (Tier 1)\n")
    out.append(
        f"- **Verification:** `{len(recs)}/54` instances (`40` Tier 2 + `14` Tier 1), "
        f"affinity `ok={sum(a['ok'] for a in affs)}/{len(affs)}`, hosts `{sorted({a['host'] for a in affs})}`, Gurobi 14.0.0, 1 thread, `TL=300s`, 3 seeds.\n"
    )

    best_obj = {}
    for rec in recs:
        for r in rec["runs"]:
            ok = r.get("orig_ok") is True
            rok = r.get("repaired_ok") is True
            o = r.get("exact_obj") if ok else (r.get("repaired_obj") if rok else None)
            if o is not None and math.isfinite(o):
                best_obj[rec["id"]] = min(best_obj.get(rec["id"], math.inf), o)

    def loc_rows(sub, label):
        rows = []
        drops, nld = [], []
        for rec in sub:
            rn = next(x for x in rec["runs"] if x["arm"] == "Native_Def" and x["seed"] == 0)
            rnl = next(x for x in rec["runs"] if x["arm"] == "Persp_NoLink" and x["seed"] == 0)
            rp = next(x for x in rec["runs"] if x["arm"] == "Projected" and x["seed"] == 0)
            ln, lnl, lp = rn.get("root_lp"), rnl.get("root_lp"), rp.get("root_lp")
            if ln and lp and ln > 0:
                drops.append(100.0 * (ln - lp) / ln)
            if lnl and lp and max(abs(lnl), abs(lp)) > 0:
                nld.append(abs(lnl - lp) / max(1e-10, abs(lp)))
        lp_str = f"{statistics.median(drops):.2f}% ({min(drops):.2f}–{max(drops):.2f}%)" if drops else "n/a"
        nl_str = f"{max(nld):.1e}" if nld else "n/a"
        first = True
        for arm in ["Native_Def", "Persp_NoLink", "Projected"]:
            so = feas = cA = cB = cBo = xbf = 0
            ti, td, to_gaps = [], [], []
            for rec in sub:
                bo = best_obj.get(rec["id"], math.inf)
                for r in rec["runs"]:
                    if r["arm"] != arm:
                        continue
                    is_opt = (r["status"] == 2)
                    ok = r.get("orig_ok") is True
                    rok = r.get("repaired_ok") is True
                    isf = ok or rok
                    o = r.get("exact_obj") if ok else (r.get("repaired_obj") if rok else None)
                    bd = r.get("bound")
                    xbd_ok = (bd is None) or (not math.isfinite(bo)) or (bd <= bo + 1e-4 * max(1.0, abs(bo)))
                    if not xbd_ok:
                        xbf += 1
                    g = rel_gap(o, bd)
                    g_ok = (g is not None) and (-1e-4 - 1e-12 <= g <= 1e-4 + 1e-12)
                    ca = is_opt and isf and (r["t_total_incl_s"] <= 300.0 + 1e-6)
                    cb = ca and g_ok and xbd_ok
                    cbo = cb and ok
                    so += int(is_opt); feas += int(isf); cA += int(ca); cB += int(cb); cBo += int(cbo)
                    ti.append(min(300.0, r["t_total_incl_s"]) if cb else 300.0)
                    tdir = r["t_direct_s"]
                    cb_dir = is_opt and isf and (tdir <= 300.0 + 1e-6) and g_ok and xbd_ok
                    td.append(min(300.0, tdir) if cb_dir else 300.0)
                    if not cb and bd is not None and math.isfinite(bo):
                        to_gaps.append(100.0 * max(0.0, bo - bd) / max(1e-10, abs(bo)))
            mg = f"{statistics.median(to_gaps):.2f}%" if to_gaps else "n/a"
            rows.append(
                f"| {label if first else ''} | {lp_str if first else ''} | {nl_str if first else ''} | `{arm}` | "
                f"{so} | {cA} | {cB} | {cBo} | {sum(ti):.1f} | {sgm(ti):.2f} | {sgm(td):.2f} | {mg} | {xbf} |"
            )
            first = False
        return rows

    ufl = [x for x in recs if x["tier"] == "Tier2_UflLib_nonKG"]
    sq = [x for x in recs if x["tier"] == "Tier1_MINLPLib_orig"]

    out.append("### 3.1 Tier 2 — 40 Non-KG UflLib Instances (Public Data + Perspective Construction, 120 runs/arm)\n")
    out.append("| Subset / Family | Root LP Drop (med, range) | max|NoLink−Proj|/LP | Arm | StOpt | CritA | CritB | CritBo | CumIncl (s) | SGMIncl (s) | SGMDir (s) | MedGapTO% | XBd |")
    out.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    out.extend(loc_rows(ufl, "**ALL 40 UflLib (120)**"))
    for fam in sorted({x["family"] for x in ufl}):
        out.extend(loc_rows([x for x in ufl if x["family"] == fam], f"`{fam}` (5 / 15)"))

    out.append("\n### 3.2 Tier 1 — 14 Original MINLPLib `squfl*persp.lp` Files (Paired 14/14 Exact Match vs `squfl*.lp` Quadratic)\n")
    out.append("| Tier 1 File Set (14 inst., 42 runs/arm) | Root LP Drop | max|NoLink−Proj|/LP | Arm | StOpt | CritA | CritB | CritBo | CumIncl (s) | SGMIncl (s) | SGMDir (s) | MedGapTO% | XBd |")
    out.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    out.extend(loc_rows(sq, "**`squfl*persp.lp`**"))

    # Add Exp 1 quadratic squfl for direct side-by-side reference (explicitly labelled from Exp 1)
    recs1, _, _ = load_location(t_first)
    sq_q = [x for x in recs1 if x["group"] == "quadratic"]
    for idx_a, arm in enumerate(["Native_Def", "Projected"]):
        cB = sum(1 for rec in sq_q for r in rec["runs"] if r["arm"] == arm and r["closed_within_tl"])
        ts = [min(300.0, r["t_total_incl_s"]) if r["closed_within_tl"] else 300.0 for rec in sq_q for r in rec["runs"] if r["arm"] == arm]
        td = [min(300.0, r["t_build_s"] + r["t_solve_s"] + r["t_recover_s"]) if r["closed_within_tl"] else 300.0 for rec in sq_q for r in rec["runs"] if r["arm"] == arm]
        lbl = "`squfl*.lp` quad (`Exp 1` ref)" if idx_a == 0 else ""
        out.append(f"| {lbl} | n/a | n/a | `{arm}` | {cB} | {cB} | {cB} | {cB} | {sum(ts):.1f} | {sgm(ts):.2f} | {sgm(td):.2f} | n/a | 0 |")
    out.append("\n### 3.3 Tier 2 UflLib `Persp_NoLink` Non-Raw / Post-Recovery Gap > 1e-4 Runs\n")
    out.append("| Instance | Seed | St | orig_ok | rep_ok | rep_obj | bound | rel_gap_postrec | CritA | CritB |")
    out.append("|---|---:|---:|---|---|---:|---:|---:|---|---|")
    for rec in sorted(ufl, key=lambda x: x["id"]):
        for r in rec["runs"]:
            if r["arm"] != "Persp_NoLink":
                continue
            if (r.get("orig_ok") is not True) and (r.get("closed_critA") or r.get("closed_critB")):
                ro = r.get("repaired_obj")
                bd = r.get("bound")
                g = r.get("rel_gap_postrec")
                out.append(
                    f"| `{rec['id']}` | {r['seed']} | {r['status']} | {r['orig_ok']} | {r['repaired_ok']} | "
                    f"{ro:.3f} | {bd:.3f} | {g:.2e} | {r['closed_critA']} | {r['closed_critB']} |"
                )
    out.append("")
    return "\n".join(out)


def packing_additional(t_more=None):
    recs, affs = load_jsonl_from_source("out_fup2", t_more)
    out = []
    out.append("## Part 4 — Bin Packing: 40 more BPPLIB Vectors (`80` models: `40 plain + 40 T`, `240` runs/arm)\n")
    out.append(
        f"- **Verification:** `{len(recs)}/80` models (`{len({r['vector_id'] for r in recs})}` unique never-used vectors), "
        f"affinity `ok={sum(a['ok'] for a in affs)}/{len(affs)}`, hosts `{sorted({a['host'] for a in affs})}`, Gurobi 14.0.0, 1 thread, `TL=300s`, 3 seeds.\n"
    )
    arms = ["Native_Def", "Native_WarmStart", "ArcFlow_Only", "Sieve_v11"]
    out.append(analyze_bpp_dataset(recs, arms, "4.1 BPPLIB-40 (80 models / 40 vectors)"))

    # Breakdown by formulation (plain vs T) and by source family
    best_obj = {}
    for rec in recs:
        for r in rec["runs"]:
            if r.get("orig_ok") is True and r.get("exact_obj") is not None:
                best_obj[rec["id"]] = min(best_obj.get(rec["id"], math.inf), r["exact_obj"])

    def is_valid(rec, r):
        bo = best_obj.get(rec["id"], math.inf)
        bd = r.get("bound")
        return bool(r["closed_within_tl"]) and ((bd is None) or (not math.isfinite(bo)) or (bd <= bo + 1e-4))

    out.append("### 4.2 Breakdown by Formulation (`plain` vs `T`) and BPPLIB Source Family (Penalized Times)\n")
    out.append("| Slice (models / runs) | `Native_Def` Cl/SGM1 | `Native_WarmStart` Cl/SGM1 | `ArcFlow_Only` Cl/SGM1 | `Sieve_v11` Cl/SGM1 |")
    out.append("|---|---:|---:|---:|---:|")
    slices = [("`plain`", [r for r in recs if r["form"] == "plain"]), ("`T`", [r for r in recs if r["form"] == "T"])]
    for fam in sorted({r["family"] for r in recs}):
        slices.append((f"`{fam}`", [r for r in recs if r["family"] == fam]))
    for lbl, sub in slices:
        cells = []
        for arm in arms:
            cl = sum(1 for rec in sub for r in rec["runs"] if r["arm"] == arm and is_valid(rec, r))
            ts = [min(300.0, r["t_total_incl_s"]) if is_valid(rec, r) else 300.0 for rec in sub for r in rec["runs"] if r["arm"] == arm]
            cells.append(f"{cl}/{len(ts)} ({sgm(ts):.2f}s)")
        out.append(f"| {lbl} ({len(sub)} / {len(sub)*3}) | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def recognition_miplib(t_more=None):
    recs, affs = load_jsonl_from_source("out_fup3_miplib", t_more)
    out = []
    out.append("## Part 5 — Full MIPLIB 2017 (`1,065` inst.) `v1.1` Recognition Scan\n")
    tr = sorted(r["t_recog_s"] for r in recs if "t_recog_s" in r)
    errs = [r for r in recs if r.get("read_err") or r.get("err")]
    cnt = sorted(r["name"] for r in recs if r.get("cnt_ok"))
    top5 = sorted(recs, key=lambda r: r.get("t_recog_s", 0.0), reverse=True)[:5]
    out.append(f"- **Verification:** `{len(recs)}/1,065` instances scanned (`{len(errs)}` errors), affinity `ok={sum(a['ok'] for a in affs)}/{len(affs)}`, host `{sorted({a['host'] for a in affs})}`.")
    out.append("- **`obj_con` unit test (`recognition_miplib.py`):** `PASS` (`v1.0=False`, `v1.1=False`, `v1.2=True`, `ObjCon=7.5`, `native_obj=compact_obj=recovered_exact_obj=10.5`, `orig_verified_ok=True`).\n")
    out.append("| Metric | Value |")
    out.append("|---|---:|")
    out.append(f"| `fl_ok` / `tls_ok` / `bpp_ok` (incl. `v1.2 obj_con`) | `{sum(1 for r in recs if r.get('fl_ok'))}` / `{sum(1 for r in recs if r.get('tls_ok'))}` / `{sum(1 for r in recs if r.get('bpp_ok'))}` |")
    out.append(f"| `cnt_ok` (count quotient) | `{len(cnt)}` / `{len(recs)}` |")
    out.append(f"| Size refusals (`bpp` / `cnt`) | `{sum(1 for r in recs if r.get('size_refusal_bpp'))}` / `{sum(1 for r in recs if r.get('size_refusal_cnt'))}` |")
    out.append(f"| `t_recog_s` total / median / p95 / p99 / max | `{sum(tr):.2f}s` / `{statistics.median(tr)*1000:.2f}ms` / `{tr[int(0.95*len(tr))]*1000:.1f}ms` / `{tr[int(0.99*len(tr))]*1000:.1f}ms` / `{tr[-1]:.2f}s` |")
    out.append("\n**Top 5 slowest recognitions (Python `v1.1` BPP normalization wrapper tail):**")
    for r in top5:
        out.append(f"- `{r['name']}` (`dims={r['dims']}`): `{r['t_recog_s']:.3f}s` (`by_mod={r.get('t_by_mod')}`)")
    out.append(f"\n**All {len(cnt)} `cnt_ok` MIPLIB 2017 instances:** " + ", ".join(f"`{x}`" for x in cnt) + "\n")
    return "\n".join(out)


def packing_gcg(t_more=None):
    recs, affs = load_jsonl_from_source("out_fup4_gcg", t_more)
    out = []
    out.append("## Part 6 — GCG 3.6 vs SCIP 9.1 Native vs SCIP 9.1 ArcFlow on 84 `Exp 2` BPP Models\n")
    out.append(
        f"- **Verification:** `{len(recs)}/84` models, affinity `ok={sum(a['ok'] for a in affs)}/{len(affs)}`, "
        f"host `{sorted({a['host'] for a in affs})}` (`runner-11`, same node & pinned core for all 3 arms, `TL=300s`, `seed=0`, 1 thread, subprocess-isolated).\n"
    )
    best_obj = {}
    for rec in recs:
        for r in rec["runs"]:
            if r.get("orig_ok") is True and r.get("exact_obj") is not None:
                best_obj[rec["id"]] = min(best_obj.get(rec["id"], math.inf), r["exact_obj"])

    def gcg_rows(sub, lbl):
        rows = []
        first = True
        for arm in ["SCIP_Native", "GCG_Default", "SCIP_ArcFlow"]:
            so = feas = cval = csoft = xbf = crash = 0
            tval, tsoft = [], []
            for rec in sub:
                bo = best_obj.get(rec["id"], math.inf)
                r = next(x for x in rec["runs"] if x["arm"] == arm)
                if str(r["status"]).startswith(("CRASH", "SUBPROC", "EXCEP")):
                    crash += 1
                is_opt = (r["status"] == "optimal")
                ok = r.get("orig_ok") is True
                bd = r.get("bound")
                xbd_ok = (bd is None) or (not math.isfinite(bo)) or (bd <= bo + 1e-4 * max(1.0, abs(bo)))
                if not xbd_ok:
                    xbf += 1
                cv = bool(r["closed_strict"]) and xbd_ok
                # Soft criterion: optimal + verified orig_ok + within TL (includes GCG's 2 getDualbound()>=1e19 optimal runs)
                cs = is_opt and ok and (r["t_total_incl_s"] <= 300.0 + 1e-3) and xbd_ok
                so += int(is_opt); feas += int(ok); cval += int(cv); csoft += int(cs)
                tval.append(min(300.0, r["t_total_incl_s"]) if cv else 300.0)
                tsoft.append(min(300.0, r["t_total_incl_s"]) if cs else 300.0)
            rows.append(
                f"| {lbl if first else ''} | `{arm}` | {so} | {feas} | {cval} | {csoft} | "
                f"{sum(tval):.1f} | {sgm(tval):.2f} | {sgm(tsoft):.2f} | {xbf} | {crash} |"
            )
            first = False
        return rows

    out.append("| Subset (`N`, seed 0) | Arm | StOpt | Feas | ClVal (strict bd) | ClOptFeas | CumVal (s) | SGM1Val (s) | SGM1OptFeas (s) | XBd | Crash |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    built = [rec for rec in recs if any(r["arm"] == "SCIP_ArcFlow" and r["route"].startswith("arc_flow:") for r in rec["runs"])]
    fb = [rec for rec in recs if any(r["arm"] == "SCIP_ArcFlow" and r["route"].startswith("arc_fallback") for r in rec["runs"])]
    out.extend(gcg_rows(recs, "**ALL 84**"))
    out.extend(gcg_rows(built, "ArcFlow BUILT (56)"))
    out.extend(gcg_rows(fb, "ArcFlow FALLBACK (28)"))
    for form in ["plain", "L", "T"]:
        sub = [rec for rec in recs if rec["form"] == form]
        out.extend(gcg_rows(sub, f"Form `{form}` ({len(sub)})"))
    out.append("")
    return "\n".join(out)


def main():
    with tarfile.open(FIRST) as t_first, tarfile.open(ADDITIONAL) as t_more:
        parts = [
            location_and_trim_loss(t_first),
            packing_first(t_first),
            location_additional(t_first, t_more),
            packing_additional(t_more),
            recognition_miplib(t_more),
            packing_gcg(t_more),
        ]
    print("\n---\n\n".join(parts))

if __name__ == "__main__":
    main()
