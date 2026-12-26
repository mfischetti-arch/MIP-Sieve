"""Recognition scan of the public CBLIB files in CBF format. Nothing is optimized.

Conventions, fixed before looking at any outcome:
  literal  one variable for each CBF variable. Bounds come from the variable domains and from rows with one
           variable. Integer variables with bounds [0,1] become binary. Empty rows are dropped. A cone of
           dimension 3 becomes r^2 <= k p q, directly on the variables when p, q and r are multiples of single
           variables, otherwise on auxiliary variables equal to the entries of the cone.
  rows     as literal, but rows with one variable stay rows. This is how the trim loss test wants them.
  copies   as literal, after substituting fixed variables and continuous variables defined by a row a v = b w.
           Diagnostic only, the tests of the paper have no such step.
  epigraph as copies, and a variable z that occurs only in the objective and in x^2 <= k z goes to the objective.
           Diagnostic only.
Files with integer variables and a cone of another kind or dimension are classified and not built, since both
conic tests require every quadratic constraint to have the form r^2 <= p q.
"""
import argparse, gzip, hashlib, json, math, os, sys, time, traceback
from collections import Counter, defaultdict

INF = math.inf
SKIP2 = ('PSDVAR', 'PSDCON')


def tokens(raw):
    out = []
    for l in raw.decode('utf-8', 'replace').splitlines():
        l = l.split('#', 1)[0].strip()
        if l:
            out.append(l)
    return out


class CBF:
    """Sparse data of one file. rows[i] = {j: a}, b[i]; domains as lists (type, size)."""

    def __init__(self, raw, header_only=False):
        L = tokens(raw)
        self.dom_v, self.dom_c, self.ints, self.obj, self.b = [], [], [], defaultdict(float), {}
        self.psd = self.power = False
        self.n = self.m = 0
        self.sense, self.objc = 'MIN', 0.0
        self.rows = defaultdict(lambda: defaultdict(float))
        self.seen = []
        i = 0
        while i < len(L):
            t = L[i]; i += 1
            self.seen.append(t)
            if t == 'VER':
                self.ver = L[i]; i += 1
            elif t == 'OBJSENSE':
                self.sense = L[i]; i += 1
            elif t in ('VAR', 'CON'):
                size, k = map(int, L[i].split()); i += 1
                dom = [(a, int(d)) for a, d in (x.split() for x in L[i:i + k])]; i += k
                assert sum(d for _, d in dom) == size
                if t == 'VAR': self.n, self.dom_v = size, dom
                else: self.m, self.dom_c = size, dom
            elif t == 'INT':
                k = int(L[i]); i += 1
                self.ints = [int(x) for x in L[i:i + k]]; i += k
            elif t in SKIP2:
                k = int(L[i]); i += 1 + k
                self.psd = self.psd or k > 0
            elif t in ('POWCONES', 'POW*CONES'):
                self.power = True
                k, size = map(int, L[i].split()); i += 1
                for _ in range(k):
                    i += 1 + int(L[i])
            elif t in ('OBJACOORD', 'ACOORD', 'BCOORD', 'OBJFCOORD', 'FCOORD', 'HCOORD', 'DCOORD'):
                k = int(L[i]); i += 1
                block = L[i:i + k]; i += k
                assert len(block) == k
                if header_only: continue
                if t == 'OBJACOORD':
                    for x in block:
                        j, a = x.split(); self.obj[int(j)] += float(a)
                elif t == 'ACOORD':
                    for x in block:
                        r, j, a = x.split(); self.rows[int(r)][int(j)] += float(a)
                elif t == 'BCOORD':
                    for x in block:
                        r, a = x.split(); self.b[int(r)] = self.b.get(int(r), 0.0) + float(a)
                elif k:
                    self.psd = True
            elif t == 'OBJBCOORD':
                self.objc = float(L[i]); i += 1
            else:
                raise ValueError('unknown section ' + t[:40])

    def census(self):
        cones = Counter()
        for t, d in self.dom_v + self.dom_c:
            if t not in ('F', 'L+', 'L-', 'L='):
                cones[f'{t}{d}' if t in ('Q', 'QR') and d <= 3 else f'{t}>3' if t in ('Q', 'QR') else t] += 1
        return cones


class Refuse(Exception):
    pass


class Work:
    """Editable form: rows (coef dict, const, sense in < > =) and cones (type, three (coef dict, const))."""

    def __init__(self, c, keep=False):
        self.n, self.keep = c.n, keep
        self.lb, self.ub = [-INF] * c.n, [INF] * c.n
        self.int = set(c.ints)
        self.obj = dict(c.obj); self.objc = c.objc; self.sense = c.sense
        self.rows, self.cones = [], []
        j = 0
        for t, d in c.dom_v:
            for v in range(j, j + d):
                if t in ('L+', 'L='): self.lb[v] = 0.0
                if t in ('L-', 'L='): self.ub[v] = 0.0
            if t in ('Q', 'QR'):
                self.cones.append((t, [({v: 1.0}, 0.0) for v in range(j, j + d)]))
            j += d
        i = 0
        S = {'L+': '>', 'L-': '<', 'L=': '='}
        for t, d in c.dom_c:
            ent = [({k: a for k, a in c.rows[r].items() if a}, c.b.get(r, 0.0)) if r in c.rows else ({}, c.b.get(r, 0.0))
                   for r in range(i, i + d)]
            if t in S: self.rows += [(e, b, S[t]) for e, b in ent]
            elif t in ('Q', 'QR'): self.cones.append((t, ent))
            i += d
        self.dead = set()
        self.tidy()

    def bound(self, v, lo, hi):
        self.lb[v] = max(self.lb[v], lo); self.ub[v] = min(self.ub[v], hi)

    def tidy(self):
        keep = []
        for e, b, s in self.rows:
            if not e:
                tol = 1e-9
                if (s == '=' and abs(b) > tol) or (s == '>' and b < -tol) or (s == '<' and b > tol):
                    raise Refuse('inconsistent empty row')
                continue
            if len(e) == 1 and not self.keep:
                (v, a), = e.items()
                r = -b / a + 0.0
                if s == '=': self.bound(v, r, r)
                elif (s == '>') == (a > 0): self.bound(v, r, INF)
                else: self.bound(v, -INF, r)
                continue
            keep.append((e, b, s))
        self.rows = keep

    def substitute(self, sub):
        """sub: v -> (w or None, k): v = k w, or v = k when w is None. No chains inside one call."""
        def f(e, b):
            if not any(v in sub for v in e): return e, b
            o = {}
            for v, a in e.items():
                if v in sub:
                    w, k = sub[v]
                    if w is None: b += a * k; continue
                    v, a = w, a * k
                o[v] = o.get(v, 0.0) + a
            return {v: a for v, a in o.items() if a}, b
        self.rows = [(*f(e, b), s) for e, b, s in self.rows]
        self.cones = [(t, [f(e, b) for e, b in ent]) for t, ent in self.cones]
        self.obj, self.objc = f(self.obj, self.objc)
        self.dead |= set(sub)

    def remove_copies(self):
        """Merge the variables of the rows a v = b w into classes, one representative each (the integer variable if any)."""
        while True:
            self.tidy()
            fixed = {v for v in range(self.n) if v not in self.dead and self.lb[v] == self.ub[v]}
            up = {}                              # v -> (parent, k), v = k parent

            def find(v):
                path, k = [], 1.0
                while v in up:
                    path.append(v); v = up[v][0]
                for x in reversed(path):         # from the top down, so that each x points to the root
                    p, c = up[x]
                    k = c if p == v else c * up[p][1]
                    up[x] = (v, k)
                return v, k

            for e, b, s in self.rows:
                if s != '=' or b or len(e) != 2: continue
                (v, a), (w, c) = e.items()
                if v in fixed or w in fixed: continue
                (rv, kv), (rw, kw) = find(v), find(w)
                if rv == rw: continue
                if rv in self.int: rv, kv, a, rw, kw, c = rw, kw, c, rv, kv, a
                if rv in self.int: continue
                k = -c * kw / (a * kv)           # rv = k rw
                lo, hi = self.lb[rv] / k, self.ub[rv] / k
                if k < 0: lo, hi = hi, lo
                self.bound(rw, lo, hi)
                up[rv] = (rw, k)
            sub = {v: find(v) for v in list(up)}
            sub.update((v, (None, self.lb[v])) for v in fixed)
            if not sub: return
            self.substitute(sub)


def single(e, b):
    return len(e) == 1 and b == 0


def add(p, q, s):
    o = dict(p[0])
    for v, a in q[0].items(): o[v] = o.get(v, 0.0) + s * a
    return {v: a for v, a in o.items() if a}, p[1] + s * q[1]


def product_form(t, ent):
    """Entries p, q, r and k with r^2 <= k p q, p, q >= 0."""
    if t == 'QR': return ent[0], ent[1], ent[2], 2.0
    opts = [(add(ent[0], ent[i], 1), add(ent[0], ent[i], -1), ent[3 - i], 1.0) for i in (1, 2)]
    for o in opts:
        if all(single(*x) for x in o[:3]): return o
    return opts[0]


def snap(k):
    return 1.0 if math.isclose(k, 1.0, rel_tol=1e-12) else k


def to_gurobi(w, env, epigraph=False):
    import gurobipy as gp
    lb, ub = list(w.lb), list(w.ub)
    cons, quad = [], {}
    aux_rows, aux = [], []
    const = lambda x: not x[0]
    for t, ent in w.cones:
        p, q, r, k = product_form(t, ent)
        if const(p): p, q = q, p
        if const(q) and q[1] > 0 and single(*p) and single(*r):
            (z, a), = p[0].items(); (x, c), = r[0].items()
            cons.append(('e', x, z, k * a * q[1] / c ** 2)); continue
        idx, f = [], [1.0, 1.0, 1.0]
        for i, x in enumerate((p, q, r)):
            if single(*x):
                (v, a), = x[0].items()
                if i < 2:
                    if a > 0: lb[v] = max(lb[v], 0.0)
                    else: ub[v] = min(ub[v], 0.0)
                f[i] = a
            else:
                v = w.n + len(aux); aux.append((0.0 if i < 2 else -INF)); aux_rows.append((x, v))
            idx.append(v)
        cons.append(('q', *idx, snap(k * f[0] * f[1] / f[2] ** 2)))
    if epigraph:
        inrow = Counter(v for e, _, _ in w.rows for v in e)
        incone = Counter(v for c in cons for v in c[1:3 if c[0] == 'e' else 4])
        for c in cons:
            if c[0] != 'e': raise Refuse('epigraph')
            _, x, z, k = c
            if inrow[z] or incone[z] != 1 or z in w.int or w.obj.get(z, 0.0) < 0 or lb[z] > 0 or ub[z] < INF:
                raise Refuse('epigraph')
            quad[x] = quad.get(x, 0.0) + w.obj.get(z, 0.0) / k
        w.dead |= {c[2] for c in cons}
    m = gp.Model(env=env)
    if w.sense != 'MIN': m.ModelSense = -1
    use = [v for v in range(w.n) if v not in w.dead]
    vt = ['B' if v in w.int and lb[v] == 0 and ub[v] == 1 else 'I' if v in w.int else 'C' for v in use]
    X = dict(zip(use, m.addVars(len(use), lb=[lb[v] for v in use], ub=[ub[v] for v in use], vtype=vt,
                               obj=[w.obj.get(v, 0.0) for v in use]).values()))
    for i, l in enumerate(aux): X[w.n + i] = m.addVar(lb=l)
    m.ObjCon = w.objc
    for e, b, s in w.rows:
        m.addLConstr(gp.LinExpr(list(e.values()), [X[v] for v in e]), s, -b)
    for (e, b), v in aux_rows:
        m.addLConstr(gp.LinExpr(list(e.values()) + [-1.0], [X[j] for j in e] + [X[v]]), '=', -b)
    if epigraph:
        q = gp.QuadExpr(gp.quicksum(w.obj.get(v, 0.0) * X[v] for v in use) + w.objc)
        for x, a in quad.items(): q.add(X[x] * X[x], a)
        m.setObjective(q)
    else:
        for c in cons:
            if c[0] == 'e': m.addQConstr(X[c[1]] * X[c[1]] - c[3] * X[c[2]] <= 0)
            else: m.addQConstr(X[c[3]] * X[c[3]] <= c[4] * X[c[1]] * X[c[2]])
    m.update()
    return m


def stages(model):
    """How far the cones and the allocations get in the group test (same conditions, counted)."""
    import numpy as np
    q = model.NumQConstrs
    t = model.getAttr('VType'); c = model.getAttr('Obj'); lb = model.getAttr('LB'); ub = model.getAttr('UB')
    persp = unit = 0; tr = []
    for row in model.getQConstrs():
        e = model.getQCRow(row)
        if row.QCSense != '<' or row.QCRHS != 0 or e.size() != 2 or e.getLinExpr().size(): continue
        a = int(e.getCoeff(0) < 0)
        if e.getVar1(a).index != e.getVar2(a).index: continue
        i, j, k = e.getVar1(a).index, e.getVar1(1 - a).index, e.getVar2(1 - a).index
        if t[k] == 'B': j, k = k, j
        if t[j] == 'B' and t[k] == 'C' and t[i] == 'C':
            persp += 1
            if e.getCoeff(a) == -e.getCoeff(1 - a): unit += 1
    return {'cones': q, 'persp': persp, 'unit': unit, 'bin': model.NumBinVars, 'int': model.NumIntVars - model.NumBinVars}


def tests(model, env):
    """Names of the tests that accept the model: those of the paper and the extended ones of exp4."""
    import groups, location, tls_s2, exp4_robustness as e4
    hit = []
    if location.recognize(model) is not None: hit.append('location')
    if groups.recognize(model) is not None: hit.append('groups')
    p, tag = e4.fl_recognize_v11(model, env)
    if p is not None: hit.append('ext:' + tag)
    if tls_s2.recognize(model) is not None: hit.append('trim')
    if e4.tls_recognize_v11(model) is not None: hit.append('ext:trim')
    return hit


def classify(c):
    k = c.census()
    if not c.ints: return 'continuous'
    if c.psd or c.power or any(x.rstrip('>0123456789') not in ('Q', 'QR') for x in k): return 'other cones'
    if not k: return 'linear'
    if any(x not in ('Q3', 'QR3') for x in k): return 'other dimension'
    return 'candidate'


def one(name, raw, env, maxcones=10 ** 9):
    out = {'file': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    t0 = time.perf_counter()
    try:
        txt = gzip.decompress(raw)
        c = CBF(txt)
        out.update(ver=c.ver, n=c.n, m=c.m, ints=len(c.ints), cones=dict(c.census()), cls=classify(c))
        out['int_hash'] = hashlib.sha256(','.join(map(str, sorted(c.ints))).encode()).hexdigest()[:16]
        if out['cls'] == 'candidate':
            import tls303
            try:
                tls303.Plan(tls303.Input(raw)); out['raw_trim'] = True
            except (ValueError, ArithmeticError, StopIteration, IndexError, KeyError) as e:
                out['raw_trim'] = False; out['raw_why'] = type(e).__name__
            for level in ('rows', 'literal', 'copies', 'epigraph'):
                try:
                    if level != 'epigraph': w = Work(c, level == 'rows')
                    if level in ('copies', 'epigraph'): w.remove_copies()   # the second call only repeats the checks
                    if not w.cones: raise Refuse('no cone left')
                    m = to_gurobi(w, env, level == 'epigraph')
                    out[level] = {'hit': tests(m, env), 'size': [m.NumVars, m.NumConstrs, m.NumQConstrs]}
                    if m.NumQConstrs: out[level]['stages'] = stages(m)
                    m.dispose()
                except Refuse as e:
                    out[level] = {'hit': [], 'refuse': str(e)}
    except Exception:
        out['error'] = traceback.format_exc()[-600:]
    out['sec'] = round(time.perf_counter() - t0, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    import gurobipy as gp
    k, n = map(int, a.part.split('/'))
    files = sorted(f for f in os.listdir(a.dir) if f.endswith('.cbf.gz'))[k::n]
    with gp.Env(empty=True) as env, open(a.out, 'w') as fo:
        env.setParam('OutputFlag', 0); env.start()
        for f in files:
            fo.write(json.dumps(one(f, open(os.path.join(a.dir, f), 'rb').read(), env)) + '\n'); fo.flush()
    print('done', k, len(files))


if __name__ == '__main__':
    main()
