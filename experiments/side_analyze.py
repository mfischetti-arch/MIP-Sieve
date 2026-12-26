"""Analysis of the runs with side constraints. Usage: python -B side_analyze.py FOLDER_OR_TGZ [panels/side_limits.json] [--partial]

A run is closed if the solver claims optimality within 300 seconds, the point is accepted in the model as written and
the bound agrees with its cost. The best cost of a model is the smallest one recomputed with z = x^2. Times are shifted
geometric means with shift 1 second. The unit of the bootstrap is the cost matrix.
"""
import collections, json, math, os, statistics as st, sys, tarfile
import numpy as np

ROWS = [('KG', 'R', 2), ('KG', 'R', 5), ('KG', 'R', 10), ('KG', 'B', 2), ('KG', 'B', 5), ('KG', 'B', 10), ('UflLib', 'R', 5), ('UflLib', 'B', 5)]
ARMS = ['Native', 'Drop', 'Project']
TL = 300.


def read(path, block):
    if os.path.isdir(path):
        files = [open(os.path.join(d, n), encoding='utf-8').read() for d, _, v in os.walk(path) for n in sorted(v) if n.startswith(block+'_t') and n.endswith('.jsonl')]
    else:
        with tarfile.open(path) as t:
            files = [t.extractfile(m).read().decode() for m in t if os.path.basename(m.name).startswith(block+'_t') and m.name.endswith('.jsonl')]
    return [json.loads(l) for v in files for l in v.splitlines()]


def sgm(v): return math.exp(st.mean(math.log1p(x) for x in v))-1


def best_costs(runs):
    best = {}
    for r in runs:
        if r['ok']: k = r['id'], r['kind'], r['K']; best[k] = min(best.get(k, (math.inf,)), (r['exact'], r['side_lhs'], r['side_rhs']))
    return best


def judge(r, best):
    """Closed or not, time charged, distance of the final bound from the best cost."""
    if (r['id'], r['kind'], r['K']) not in best: return False, TL, math.inf, True
    p = best[r['id'], r['kind'], r['K']][0]; d = -math.inf if r['bound'] is None else r['bound']; valid = d <= p+1e-4*max(1, abs(p))
    ok = r['status'] == 2 and r['ok'] is True and r['t_total_s'] <= TL+1e-6 and valid and abs(r['cost']-d) <= (r['gap']+1e-12)*abs(r['cost'])
    return ok, r['t_total_s'] if ok else TL, max(0., p-d)/abs(p), valid


def ratio(v, a, b, rng):
    """Geometric mean over seeds, then over matrices, of the time of a over the time of b, with a bootstrap over matrices within each class."""
    log = collections.defaultdict(lambda: collections.defaultdict(list)); cls = {}
    for r in v:
        if r['arm'] in (a, b): log[r['id']][r['arm']].append(math.log1p(r['t'])); cls[r['id']] = r['cls']
    d = {i: st.mean(q[a])-st.mean(q[b]) for i, q in log.items()}; strata = [np.array([d[i] for i in d if cls[i] == c]) for c in sorted(set(cls.values()))]
    boot = sum(rng.choice(s, (10000, len(s))).sum(axis=1) for s in strata)/len(d); lo, hi = np.exp(np.percentile(boot, [2.5, 97.5]))
    return math.exp(st.mean(d.values())), float(lo), float(hi)


def table(runs, limits, partial=False):
    best = best_costs(runs); out = {}; stop = []; closed = collections.defaultdict(list)
    for r in runs:
        r['closed'], r['t'], r['dist'], valid = judge(r, best); key = r['id'], r['kind'], r['K']
        if not valid: stop.append(('bound above the best cost', key, r['arm'], r['seed'], r['bound'], best[key][0]))
        if r['closed']: closed[key].append((r['exact'], r['gap']+max(0, r['exact']/r['cost']-1), r['arm']))
    for key, v in closed.items():
        for p, gap, arm in v:
            if p-best[key][0] > (gap+1e-5)*abs(p): stop.append(('closed runs with different costs', key, arm, p, best[key][0]))
    for data, kind, K in ROWS:
        v = [r for r in runs if (r['id'].startswith('ufl:')) == (data == 'UflLib') and r['kind'] == kind and r['K'] == K]
        main = [r for r in v if r['gap'] == 1e-4]; loose = [r for r in v if r['gap'] == 1e-3]; rng = np.random.default_rng(20261225); n = 120 if data == 'UflLib' else 90
        if not main: continue
        q = dict(arms={}, loose={})
        for arm in ARMS:
            w = [r for r in main if r['arm'] == arm]; assert partial or len(w) == n and len({(r['id'], r['seed']) for r in w}) == n, (data, kind, K, arm, len(w))
            q['arms'][arm] = dict(runs=len(w), closed=sum(r['closed'] for r in w), time=sgm([r['t'] for r in w]), median=100*st.median(r['dist'] for r in w),
                                  worst=100*max(r['dist'] for r in w), nodes=st.median(r['nodes'] for r in w))
        for arm in ('Native', 'Project'):
            w = [r for r in loose if r['arm'] == arm]; assert partial or len(w) == (0 if data == 'UflLib' else 30)
            if w: q['loose'][arm] = dict(runs=len(w), closed=sum(r['closed'] for r in w), time=sgm([r['t'] for r in w]))
        for a, b in (('Native', 'Project'), ('Native', 'Drop'), ('Drop', 'Project')): q[a+'/'+b] = ratio(main, a, b, rng)
        c = {(r['id'], r['seed'], r['arm']): r['closed'] for r in main}; pairs = [(c[i, s, 'Project'], c.get((i, s, 'Native'))) for i, s, arm in c if arm == 'Project']
        q['won'], q['lost'] = sum(p and x is False for p, x in pairs), sum(x is True and not p for p, x in pairs)
        proj = [r for r in main if r['arm'] == 'Project']; q['old_refuses'] = sum(r.get('old', 'ok') != 'ok' for r in proj if r['closed'])
        q['cone_slack'] = {a: max((r['exact']/r['cost']-1 for r in main if r['arm'] == a and r['ok']), default=0) for a in ARMS}
        q['repaired'] = sum(r['repaired'] for r in main); q['refused'] = sum(r['status'] == 2 and not r['ok'] for r in main); q['errors'] = sum(r['err'] is not None for r in main)
        keys = sorted({(r['id'], r['kind'], r['K']) for r in v}); act = [sum(b >= (1-1e-4)*c for b, c in zip(*best[k][1:])) for k in keys if k in best]
        q['active'] = dict(models=len(keys), solved=len(act), none=sum(a == 0 for a in act), mean=st.mean(act), several=sum(a > 1 for a in act))
        if limits:
            up = [100*(best[k][0]/limits[k[0]]['cost']-1) for k in keys if k in best and limits[k[0]]['status'] == 2]
            q['increase'] = (len(up), st.median(up), min(up), max(up)) if up else None
            q['already'] = sum(limits[k[0]]['limits'][f'{kind}{K}']['now'] <= limits[k[0]]['limits'][f'{kind}{K}']['L'] for k in keys)
        q['classes'] = {cl: {arm: (sum(r['closed'] for r in w), len(w), sgm([r['t'] for r in w]), 100*st.median(r['dist'] for r in w))
                             for arm in ARMS for w in [[r for r in main if r['cls'] == cl and r['arm'] == arm]] if w} for cl in sorted({r['cls'] for r in main})}
        out[data, kind, K] = q
    return out, stop


def relaxations(rel):
    """Fall of the continuous relaxation from the written model to Project, by family."""
    v = collections.defaultdict(dict); fall = collections.defaultdict(list)
    for r in rel: v[r['cls'], r['kind'], r['id']][r['arm']] = r['value']
    for (cls, kind, _), q in v.items(): fall[cls, kind].append(None if None in (q.get('Native'), q.get('Project')) else 100*(1-q['Project']/q['Native']))
    return fall


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; partial = '--partial' in sys.argv; block = 'smoke' if '--smoke' in sys.argv else 'panel'
    recs = read(args[0], block); runs = [r for r in recs if 'relax' not in r]; rel = [r for r in recs if 'relax' in r]
    limits = {r['id']: r for r in json.load(open(args[1], encoding='utf-8'))} if len(args) > 1 else None
    out, stop = table(runs, limits, partial); errors = [r for r in runs if r['err']]
    print(len(runs), 'runs,', len(rel), 'relaxations, errors', len(errors), 'peak MB', max(r['rss_mb'] for r in runs))
    print('STOP' if stop else 'no stop condition', *stop, sep='\n  ')
    for k, q in out.items():
        print('\n', *k, '| '.join(f"{a}: {x['closed']}/{x['runs']} T {x['time']:.2f} dist {x['median']:.3f}% max {x['worst']:.2f}% nodes {x['nodes']:.0f} " for a, x in q['arms'].items()))
        print('   ', ' '.join(f"{n} {q[n][0]:.2f} [{q[n][1]:.2f}, {q[n][2]:.2f}]" for n in ('Native/Project', 'Native/Drop', 'Drop/Project')), 'won', q['won'], 'lost', q['lost'])
        print('    gap 0.1%:', ' '.join(f"{a} {x['closed']}/{x['runs']} T {x['time']:.2f}" for a, x in q['loose'].items()), '| active', q['active'], '| increase', q.get('increase'), 'already', q.get('already'),
              '| old refuses', q['old_refuses'], 'repaired', q['repaired'], 'refused', q['refused'], 'cone slack', *('%.0e' % x for x in q['cone_slack'].values()), 'errors', q['errors'])
        for cl, w in q['classes'].items(): print('      %-14s' % cl, ' | '.join(f"{a} {x[0]}/{x[1]} T {x[2]:.1f} d {x[3]:.3f}%" for a, x in w.items()))
    for (cls, kind), v in sorted(relaxations(rel).items()):
        w = [x for x in v if x is not None]; print('fall', cls, kind, len(w), 'of', len(v), *(['median %.2f min %.2f max %.2f' % (st.median(w), min(w), max(w))] if w else []))


if __name__ == '__main__':
    main()
