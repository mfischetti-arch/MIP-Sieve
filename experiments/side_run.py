"""Side constraints on 70 matrices of location costs. One process, one core, one lane.

Blocks: limits  the problem without side constraints, Project, seed 0: openings, cost and the limits
        recog   the 260 models: groups found against groups computed from the data, no optimization
        smoke   a synthetic matrix outside the panel, seed 0, K = 5 and 10
        panel   one matrix for each task: every model, method and seed on the same machine
A lane of limits and recog takes every n-th matrix. A lane of smoke and panel takes some (model, seed) units of matrix --task.
The limits used in the paper are in panels/side_limits.json.
"""
import argparse, hashlib, io, json, math, os, re, socket, tempfile, zipfile
from time import perf_counter as clock
import numpy as np
import gurobipy as gp
try: import resource
except ImportError: resource = None                           # Windows, local tests only

HERE = os.path.dirname(os.path.abspath(__file__))
import inputs, side_constraints as side, synthetic as synth
import location_kg as e1
import location_ufllib as f1
from mip_sieve import groups, location
from mip_sieve import facility as flt

ARMS = ['Native', 'Drop', 'Project']
TOL, LOOSE = 1e-4, 1e-3                                         # default gap of Gurobi, and the one of the control
sizes = lambda name: (5,) if name.startswith('ufl:') else (2, 5, 10)


def matrices():
    """The 70 cost matrices of the paper, in a fixed order: (name, class, f, c)."""
    out = []
    raw = inputs.read('kg.zip')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for key in sorted(z.namelist()):
            name = re.search(r'g[as]250[abc]-\d', key).group()
            out.append(('kg:'+name, name[:6], *e1.read_kg_raw(z.read(key))))
    pre = inputs.listing('ufllib40.json')
    path = inputs.members(pre['zip_file'], pre['instances'], 'raw_member_in_zip', 'raw_sha256')
    with zipfile.ZipFile(path) as z:
        for it in pre['instances']:
            out.append((it['id'], it['family'], *(f1.parse_simple if it['format'] == 'simple' else f1.parse_orlib_m)(z.read(it['raw_member_in_zip']))))
    assert len(out) == 70 and len({r[0] for r in out}) == 70
    return out


def digest(f, c):
    return hashlib.sha256(np.ascontiguousarray(f, float).tobytes()+np.ascontiguousarray(c, float).tobytes()).hexdigest()


def plain(name, cls, f, c, env, tl, sizes):
    """Best solution of the problem without side constraints, and the limits it gives."""
    w = side.build(env, f, c); ref = e1.build_kg_perspective(env, f, c)
    assert w.Fingerprint == ref.Fingerprint, name              # same model as in the paper
    ref.dispose(); plan = location.recognize(w); s, _ = flt.build_location_compact(plan, env)
    s.Params.Threads, s.Params.Seed, s.Params.TimeLimit = 1, 0, tl; s.optimize()
    v = plan.recover(w, s); ok, *_, p = flt.verify_original_model(w, v); y = np.rint(v[plan.y]); assert ok, name
    x = side.shares(c, y); assert abs(f@y+(c*x*x).sum()-p) <= 1e-6*abs(p), name
    lim = {}
    for K in sizes:
        for kind in 'RB':
            now, best, L = side.limit(kind, f, c, K, x); lim[f'{kind}{K}'] = dict(L=float(L), now=float(now), best=float(best))
    r = dict(id=name, cls=cls, shape=list(c.shape), sha=digest(f, c), status=int(s.Status), cost=float(p), bound=float(s.ObjBound), time=float(s.Runtime),
             open=np.flatnonzero(y).tolist(), limits=lim)
    s.dispose(); w.dispose(); return r


def expected(kind, f, c, K):
    """Groups computed from the data: for each customer, the facilities with the same label, at least two of them."""
    n, m = c.shape; lab = np.repeat(side.zones(f, c, K)[:, None], m, 1) if kind == 'R' else side.bands(c, K)
    return sorted((j, *np.flatnonzero(lab[:, j] == v).tolist()) for j in range(m) for v in np.unique(lab[:, j]) if (lab[:, j] == v).sum() > 1)


def recognition(name, cls, f, c, kind, K, L, env):
    n, m = c.shape; w = side.build(env, f, c, kind, K, L); whole = location.recognize(w) is not None
    t0 = clock(); plan = groups.recognize(w); t1 = clock(); got = []
    for g in plan.groups if plan else []:
        i, j = np.divmod(plan.triples[g.ids, 0]-n, m); assert len(set(j)) == 1; got.append((int(j[0]), *sorted(i.tolist())))
    want = expected(kind, f, c, K); inside = sum(len(g)-1 for g in want)
    r = dict(id=name, cls=cls, kind=kind, K=K, L=L, whole=whole, same=sorted(got) == want, groups=len(want), per_customer=len(want)/m,
             loose=n*m-inside, dims=[w.NumVars, w.NumConstrs, w.NumQConstrs], t_recog_s=t1-t0)
    w.dispose(); return r


def formulation(orig, env, arm):
    """Model solved by an arm, its plan, and the time of tests and construction."""
    t0 = clock()
    if arm == 'Native':
        return orig.copy(), None, 0., clock()-t0
    assert location.recognize(orig) is None                     # charged: the test on the whole model comes first
    plan = groups.recognize(orig); assert plan is not None; t1 = clock()
    w = flt.build_persp_nolink(orig, env, grp_plan=plan) if arm == 'Drop' else flt.build_groups_compact(plan, env)[0]
    return w, plan, t1-t0, clock()-t1


def run(orig, env, arm, seed, tl, gap, side_rows, log):
    r = dict(arm=arm, seed=seed, gap=gap, status=None, bound=None, raw=None, cost=None, ok=None, repaired=False, err=None)
    t0 = clock(); w, plan, r['t_recog_s'], r['t_build_s'] = formulation(orig, env, arm)
    w.Params.LogToConsole, w.Params.LogFile, w.Params.OutputFlag = 0, log, 1
    w.Params.Threads, w.Params.Seed, w.Params.MIPGap = 1, seed, gap
    w.Params.TimeLimit = max(0., tl-(clock()-t0)); t1 = clock(); w.optimize(); t2 = clock(); v = None
    try:
        if w.SolCount:
            raw = np.asarray(w.getAttr('X')); v = side.from_project(plan, raw) if arm == 'Project' else raw
            ok, *vio, p = flt.verify_original_model(orig, v)
            if arm == 'Drop' and not ok:
                v = side.from_drop(plan, raw); r['repaired'] = True; r['returned_vio'] = [float(a) for a in vio]
                ok, *vio, p = flt.verify_original_model(orig, v)
            r.update(ok=bool(ok), cost=float(p), vio=[float(a) for a in vio])
    except Exception as exc:
        r['err'] = repr(exc)[:400]; r['ok'] = False
    t3 = clock()                                                # the clock stops here
    r.update(status=int(w.Status), nodes=float(w.NodeCount), work=float(w.Work), dims=[w.NumVars, w.NumConstrs, w.NumQConstrs],
             t_solve_s=t2-t1, t_recover_s=t3-t2, t_total_s=t3-t0)
    if math.isfinite(w.ObjBound) and abs(w.ObjBound) < 1e90: r['bound'] = float(w.ObjBound)
    if w.SolCount: r['raw'] = float(w.ObjVal)
    if v is not None and r['ok']:
        n = int((np.asarray(orig.getAttr('VType')) == 'B').sum()); r['open'] = np.flatnonzero(np.rint(v[:n])).tolist()
        o = np.asarray(orig.getAttr('Obj')); q = (len(o)-n)//2; r['exact'] = float(o[:n]@np.rint(v[:n])+o[n+q:]@v[n:n+q]**2)   # cost with z = x^2: no gain from cones violated within tolerance
        r['side_lhs'] = (orig.getA()[-side_rows:]@v).tolist(); r['side_rhs'] = np.asarray(orig.getAttr('RHS'))[-side_rows:].tolist()
    if arm == 'Project' and w.SolCount:                         # what the check of the paper, at 1e-6, would have said
        try: plan.recover(orig, w); r['old'] = 'ok'
        except ValueError as exc: r['old'] = str(exc)
    r['rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024 if resource else 0
    w.dispose(); return r


def relaxation(orig, env, arm, tl=60.):
    w, *_ = formulation(orig, env, arm); s = w.relax(); s.Params.TimeLimit = tl; s.optimize()
    r = dict(arm=arm, status=int(s.Status), value=float(s.ObjVal) if s.Status == 2 else None, time=float(s.Runtime)); s.dispose(); w.dispose(); return r


def units(models, seeds, loose, lanes):
    """(model, seed) units spread over the lanes, longest first; with the control on tolerance, seed 0 has five runs instead of three."""
    load = [0]*lanes; out = [[] for _ in range(lanes)]
    for u in sorted(((k, s) for s in seeds for k in range(len(models))), key=lambda u: (not (loose and u[1] == 0), u[1], u[0])):
        l = load.index(min(load)); load[l] += 5 if loose and u[1] == 0 else 3; out[l].append(u)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--block', choices=['limits', 'recog', 'smoke', 'panel'], required=True)
    ap.add_argument('--task', type=int, default=0); ap.add_argument('--n-tasks', type=int, default=1)
    ap.add_argument('--lane', type=int, default=0); ap.add_argument('--lanes', type=int, default=4); ap.add_argument('--pin', action='store_true')
    ap.add_argument('--tl', type=float, default=300.); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--out-dir', required=True)
    a = ap.parse_args(); mask = None
    if a.pin:
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[a.lane]}); mask = sorted(os.sched_getaffinity(0))
    os.makedirs(a.out_dir, exist_ok=True); stem = os.path.join(a.out_dir, f'{a.block}_t{a.task:02d}_l{a.lane}')
    with gp.Env(empty=True) as env, tempfile.TemporaryDirectory() as tmp, open(stem+'.jsonl', 'w', encoding='utf-8') as out:
        env.setParam('OutputFlag', 0); env.setParam('Threads', 1); env.start(); log = os.path.join(tmp, 'run.log')

        def write(r):
            r.update(block=a.block, task=a.task, lane=a.lane, host=socket.gethostname(), mask=mask, gurobi=list(gp.gurobi.version()))
            out.write(json.dumps(r, allow_nan=False)+'\n'); out.flush()

        if a.block in ('limits', 'recog'):
            lim = {} if a.block == 'limits' else {r['id']: r for r in json.load(open(os.path.join(HERE, 'panels/side_limits.json'), encoding='utf-8'))}
            for name, cls, f, c in matrices()[a.lanes*a.task+a.lane::a.lanes*a.n_tasks]:
                if a.block == 'limits':
                    write(plain(name, cls, f, c, env, a.tl, sizes(name))); continue
                assert lim[name]['sha'] == digest(f, c)
                for K in sizes(name):
                    for kind in 'RB': write(recognition(name, cls, f, c, kind, K, lim[name]['limits'][f'{kind}{K}']['L'], env))
        else:
            rng = np.random.default_rng(1); f, c = rng.integers(20, 40, 6).astype(float), rng.integers(1, 40, (6, 20)).astype(float)
            warm = side.build(env, f, c, 'R', 2, .55)            # warm-up outside the measures
            for arm in ARMS: run(warm, env, arm, 0, 60., TOL, 2, log); relaxation(warm, env, arm)
            if a.block == 'smoke':
                name, cls = 'synth:ga250b-50', 'synth'; f, c = synth.instance('ga250b', 50); rec = plain(name, cls, f, c, env, 60., (5, 10)); ks = (5, 10); a.seeds = [0]
            else:
                name, cls, f, c = matrices()[a.task]; ks = sizes(name)
                rec = next(r for r in json.load(open(os.path.join(HERE, 'panels/side_limits.json'), encoding='utf-8')) if r['id'] == name)
            assert rec['sha'] == digest(f, c); models = [(kind, K) for K in ks for kind in 'RB']; loose = not name.startswith('ufl:')
            with zipfile.ZipFile(stem+'_logs.zip', 'w', zipfile.ZIP_DEFLATED) as logs:
                for k, s in units(models, a.seeds, loose, a.lanes)[a.lane]:
                    kind, K = models[k]; L = rec['limits'][f'{kind}{K}']['L']; orig = side.build(env, f, c, kind, K, L)
                    j = (a.task+k+s) % 3; todo = [(arm, TOL) for arm in ARMS[j:]+ARMS[:j]]
                    if loose and s == 0: todo += [(arm, LOOSE) for arm in (('Native', 'Project') if (a.task+k) % 2 else ('Project', 'Native'))]
                    for arm, gap in todo:
                        open(log, 'w').close(); r = run(orig, env, arm, s, a.tl, gap, K if kind == 'R' else 1, log)
                        r.update(id=name, cls=cls, kind=kind, K=K, L=L, tl=a.tl); write(r)
                        logs.writestr(f"{name.split(':')[1].replace('/', '_')}_{kind}{K}_{arm}_{s}_{gap:g}.log", open(log, encoding='utf-8', errors='replace').read())
                        print(name, kind, K, arm, s, gap, r['status'], '%.1f' % r['t_total_s'], r['cost'], r['bound'], r['ok'], r['err'] or '', flush=True)
                    if name.startswith('ufl:') and s == 0:
                        for arm in ('Native', 'Project'): write(dict(relaxation(orig, env, arm), id=name, cls=cls, kind=kind, K=K, L=L, relax=True))
                    orig.dispose()
    print('COMPLETE', a.block, a.task, a.lane, flush=True)


if __name__ == '__main__':
    main()
