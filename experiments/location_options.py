"""Quadratic facility location with other settings of Gurobi, seed 0: outer approximation or conic relaxations, and a looser tolerance.

N is the input, D is Drop and P is Project. The letter is followed by the setting.
"""
import os, json, zipfile, tempfile, argparse
from time import perf_counter as clock
import gurobipy as gp, numpy as np
import inputs, location_kg as E1, location_ufllib as E2
from mip_sieve import location as L, groups as G, facility as F
A = {'N_def_g1e-3': ('N', {'MIPGap': 1e-3}), 'N_qcp0': ('N', {'MIQCPMethod': 0}), 'N_oa1': ('N', {'MIQCPMethod': 1}),
     'D_oa1': ('D', {'MIQCPMethod': 1}), 'P_def': ('P', {}), 'P_qcp0': ('P', {'MIQCPMethod': 0}), 'P_oa1': ('P', {'MIQCPMethod': 1})}
def run(om, env, arm, seed, tl, log):
    kind, par = A[arm]; t0 = clock(); plan = None
    if kind == 'N': w = om.copy(env=env)
    else:
        plan = L.recognize(om); gpl = None if plan is not None else G.recognize(om)
        if kind == 'D': w = F.build_persp_nolink(om, env, loc_plan=plan) if plan is not None else F.build_persp_nolink(om, env, grp_plan=gpl)
        elif plan is not None: w, _ = F.build_location_compact(plan, env, tangents_k=0)
        else: plan = gpl; w, _ = F.build_groups_compact(plan, env, tangents_k=0)
    if os.path.exists(log): os.remove(log)
    w.Params.LogToConsole = 0; w.Params.OutputFlag = 1; w.Params.LogFile = log
    w.Params.Threads = 1; w.Params.Seed = seed
    for k, v in par.items(): w.setParam(k, v)
    pre = clock() - t0; w.Params.TimeLimit = max(0.1, tl - pre)
    t1 = clock(); w.optimize(); ts = clock() - t1
    o = dict(arm=arm, seed=seed, status=int(w.Status), nodes=w.NodeCount, bound=float(w.ObjBound), raw=None, t_pre=pre, t_solve=ts, obj=None, ok=None)
    t2 = clock()
    if w.SolCount:
        o['raw'] = float(w.ObjVal)
        try:
            v = plan.recover(om, w) if kind == 'P' else np.asarray(w.getAttr('X'))
            r = F.verify_original_model(om, v); o['ok'] = bool(r[0]); o['obj'] = float(r[5])
            if kind == 'D' and plan is not None:
                r = F.verify_original_model(om, plan.lift(np.rint(v[plan.y]))); o['rep_ok'] = bool(r[0]); o['rep_obj'] = float(r[5])
        except Exception as ex: o['err'] = str(ex)
    o['t_post'] = clock() - t2; o['t_tot'] = pre + ts + o['t_post']
    w.dispose(); o['log'] = open(log, errors='replace').read()[-9000:]
    return o
def main():
    a = argparse.ArgumentParser(); a.add_argument('--slot', type=int); a.add_argument('--n', type=int); a.add_argument('--core', type=int)
    a.add_argument('--out'); a.add_argument('--tl', type=float, default=300.); a.add_argument('--smoke', action='store_true'); q = a.parse_args()
    os.sched_setaffinity(0, {q.core}); jobs = []
    it1 = [i for i in E1.build_instance_list() if i['group'] != 'quadratic']
    it2, zp = E2.build_item_list(); it2 = [i for i in it2 if i['tier'].startswith('Tier2')]
    for i in it1:
        for m in (['N_def_g1e-3', 'N_qcp0', 'N_oa1', 'D_oa1', 'P_def', 'P_qcp0', 'P_oa1'] if i['group'] == 'kg' else ['N_oa1', 'P_oa1']): jobs.append((1, i, m))
    for i in it2: jobs += [(2, i, 'N_oa1'), (2, i, 'P_oa1')]
    if q.smoke: jobs = [jobs[0], jobs[2], jobs[4], jobs[7 * 30], jobs[-1]]
    # long runs first, then dealt out to the slots
    jobs.sort(key=lambda j: (j[2][0] == 'P', j[2], j[1]['id'])); jobs = jobs[q.slot::q.n]
    kz, pz = inputs.read('kg.zip'), inputs.read('panel.zip')
    with tempfile.TemporaryDirectory() as tmp, gp.Env(empty=True) as env, zipfile.ZipFile(zp) as uz, open(q.out + f'/p{q.slot:02d}.jsonl', 'w') as fo:
        env.setParam('OutputFlag', 0); env.start()
        for src, i, m in jobs:
            om = E1.load_model(i, env, kz, pz, tmp) if src == 1 else E2.load_orig_model(i, env, uz, None, tmp)
            r = run(om, env, m, 0, q.tl, tmp + '/g.log'); r['id'] = i['id']; r['family'] = i.get('family') or i['group']
            r['gurobi'] = list(gp.gurobi.version()); r['host'] = __import__("socket").gethostname()
            fo.write(json.dumps(r) + '\n'); fo.flush(); om.dispose()
if __name__ == '__main__': main()
