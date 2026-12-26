"""Substitution of copied variables before the location tests. One process, one core, one subset (slot) of the inputs.

Blocks: psc (the eight uflquad-psc files, four methods), scan (recognition only, the CBLIB files that the tests can
        accept), regress (recognition only, the location inputs already in the paper). --files is the folder of the CBF files.
Methods: Native is the model of the file, with its copies of the openings. Substituted is the same model after
        copies.substitute. Drop and Project apply the substitution, then the test and the formulation.
Every returned point is mapped back and checked in the model as written.
"""
import argparse, gzip, hashlib, io, json, math, os, socket, tarfile, tempfile, zipfile
from time import perf_counter as clock
import numpy as np
import gurobipy as gp

import inputs, cbf_scan, synthetic_copies
import location_kg as e1
import location_ufllib as f1
from mip_sieve import copies, groups, location
from mip_sieve import facility as flt

ARMS = ['Native', 'Substituted', 'Drop', 'Project']
PSC = [f'uflquad-psc-{k}.cbf.gz' for k in ('10-100', '10-150', '20-100', '20-150', '30-100', '30-150', '30-200', '30-300')]


def read(path, sha, env):
    """The literal reading of the scan: one variable for each variable of the file, no simplification."""
    raw = open(path, 'rb').read()
    assert hashlib.sha256(raw).hexdigest() == sha, path
    c = cbf_scan.CBF(gzip.decompress(raw))
    assert cbf_scan.classify(c) == 'candidate'
    return cbf_scan.to_gurobi(cbf_scan.Work(c), env)


def relaxation(m, tl=30.0):
    r = m.relax()
    r.Params.TimeLimit = tl
    r.optimize()
    v = float(r.ObjVal) if r.Status == 2 else None
    r.dispose()
    return v


def run_arm(orig, env, arm, seed, tl, root=False):
    r = {'arm': arm, 'seed': seed, 'status': None, 'bound': None, 'raw_obj': None, 'exact_obj': None, 'orig_ok': None,
         'repaired_obj': None, 'repaired_ok': None, 'nodes': None, 'root_lp': None, 'err': None}
    t0 = clock()
    sub = copies.substitute(orig, env) if arm != 'Native' else None
    t1 = clock()
    plan = None
    if arm in ('Drop', 'Project'):
        plan = location.recognize(sub.model)
        assert plan is not None
    t2 = clock()
    if arm == 'Native':
        w = orig.copy()
    elif arm == 'Substituted':
        w = sub.model.copy()
    elif arm == 'Drop':
        w = flt.build_persp_nolink(sub.model, env, loc_plan=plan)
    else:
        w, _ = flt.build_location_compact(plan, env)
    t3 = clock()
    r['dims'] = [int(w.NumVars), int(w.NumConstrs), int(w.NumQConstrs)]
    if root:
        r['root_lp'] = relaxation(w)                          # not charged to the run
    w.Params.Threads, w.Params.Seed = 1, seed
    w.Params.TimeLimit = max(0.0, tl - (t3 - t0))
    t4 = clock()
    w.optimize()
    t5 = clock()
    r.update(status=int(w.Status), nodes=float(w.NodeCount), work=float(w.Work))
    if math.isfinite(w.ObjBound) and abs(w.ObjBound) < 1e90:
        r['bound'] = float(w.ObjBound)
    if w.SolCount:
        r['raw_obj'] = float(w.ObjVal)
        try:
            if arm == 'Project':
                v = plan.recover(sub.model, w)
            else:
                v = np.asarray(w.getAttr('X'))
            ok, *vio, p = flt.verify_original_model(orig, sub.expand(v) if sub else v)
            r.update(orig_ok=bool(ok), exact_obj=float(p), vio=[float(x) for x in vio])
            if arm == 'Drop':
                u = np.rint(v[plan.y])
                ok, *_, p = flt.verify_original_model(orig, sub.expand(plan.lift(u)))
                r.update(repaired_ok=bool(ok) and bool(abs(v[plan.y] - u).max() <= 1e-4), repaired_obj=float(p))
        except Exception as exc:
            r['err'] = repr(exc)[:400]
            r['orig_ok'] = bool(r['orig_ok'])
    t6 = clock()
    r.update(t_step_s=t1 - t0, t_recog_s=t2 - t1, t_build_s=t3 - t2, t_solve_s=t5 - t4, t_recover_s=t6 - t5,
             t_total_s=t3 - t0 + t6 - t4)
    w.dispose()
    if sub:
        sub.model.dispose()
    return r


def recognition(m, env):
    """The step and the two location tests, before and after it."""
    out = {'size': [m.NumVars, m.NumConstrs, m.NumQConstrs]}
    t0 = clock(); a = location.recognize(m); t1 = clock()
    b = groups.recognize(m) if a is None else None
    t2 = clock(); sub = copies.substitute(m, env); t3 = clock()
    out.update(before=['location'] if a is not None else ['groups'] if b is not None else [], t_location_s=t1 - t0,
               t_groups_s=t2 - t1, t_step_s=t3 - t2, changed=sub is not None, after=None)
    if sub is not None:
        s = sub.model
        out['after'] = [k for k, q in (('location', location), ('groups', groups)) if q.recognize(s) is not None]
        out['size_after'] = [s.NumVars, s.NumConstrs, s.NumQConstrs]
        s.dispose()
    return out


def earlier_inputs(env, tmp):
    """The perspective location inputs of the paper, built as there."""
    kz, pz = inputs.read('kg.zip'), inputs.read('panel.zip')
    for it in e1.build_instance_list():
        if it['group'] != 'quadratic':
            yield it['id'], (lambda it=it: e1.load_model(it, env, kz, pz, tmp))
    items, path = f1.build_item_list()
    uz, qz = zipfile.ZipFile(path), zipfile.ZipFile(io.BytesIO(pz))
    for it in items:
        yield it['id'], (lambda it=it: f1.load_orig_model(it, env, uz, qz, tmp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', choices=['psc', 'scan', 'regress'], required=True)
    ap.add_argument('--slot', type=int, default=0); ap.add_argument('--n-slots', type=int, default=1)
    ap.add_argument('--core', type=int); ap.add_argument('--tl', type=float, default=300.0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--files', help='folder with the .cbf.gz files'); ap.add_argument('--only', nargs='+')
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    mask = None
    if a.core is not None:
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[a.core]})
        mask = sorted(os.sched_getaffinity(0))
    os.makedirs(a.out_dir, exist_ok=True)
    with tarfile.open(inputs.HERE / 'records' / 'cblib_scan.tgz') as t:
        scan = t.extractfile('scan.jsonl').read().decode()
    sha = {r['file']: r['sha256'] for r in map(json.loads, scan.splitlines()) if r['cls'] == 'candidate'}
    assert len(sha) == 501
    with gp.Env(empty=True) as env, tempfile.TemporaryDirectory() as tmp, \
            open(os.path.join(a.out_dir, f'{a.block}_s{a.slot:02d}.jsonl'), 'w', encoding='utf-8') as out:
        env.setParam('OutputFlag', 0); env.setParam('Threads', 1); env.start()

        def write(rec):
            rec.update(host=socket.gethostname(), slot=a.slot, mask=mask, gurobi=list(gp.gurobi.version()))
            out.write(json.dumps(rec, allow_nan=False) + '\n'); out.flush()
        if a.block == 'psc':
            # warm-up outside the measures, on a random model
            rng = np.random.default_rng(1)
            warm = synthetic_copies.disguise(rng, rng.uniform(1, 100, 6), rng.uniform(1, 50, (6, 20)), env, False, 0)
            for arm in ARMS:
                run_arm(warm, env, arm, 0, 60.0, True)
            names = [n for n in PSC if not a.only or n in a.only]
            for k, name in list(enumerate(names))[a.slot::a.n_slots]:
                orig = read(os.path.join(a.files, name), sha[name], env)
                runs = []
                for s in a.seeds:
                    j = (k + s) % len(ARMS)
                    for arm in ARMS[j:] + ARMS[:j]:
                        runs.append(run_arm(orig, env, arm, s, a.tl, s == a.seeds[0]))
                write({'id': name, 'block': 'psc', 'tl': a.tl, 'dims': [orig.NumVars, orig.NumConstrs, orig.NumQConstrs],
                       'runs': runs})
                orig.dispose()
                print(name, ' '.join(f"{r['arm']}/{r['seed']}:{r['t_total_s']:.2f}s,{r['status']},{r['exact_obj']}"
                                     + (' ERR' if r['err'] else '') for r in runs), flush=True)
        else:
            if a.block == 'scan':
                todo = [(n, lambda n=n: read(os.path.join(a.files, n), sha[n], env)) for n in sorted(sha)]
            else:
                todo = list(earlier_inputs(env, tmp))
            for name, load in todo[a.slot::a.n_slots]:
                rec = {'id': name, 'block': a.block}
                try:
                    m = load(); rec.update(recognition(m, env)); m.dispose()
                except cbf_scan.Refuse as exc:
                    rec['refuse'] = str(exc)
                write(rec)
    print('COMPLETE', a.block, a.slot, flush=True)


if __name__ == '__main__':
    main()
