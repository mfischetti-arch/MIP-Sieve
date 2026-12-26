"""Side constraints on quadratic facility location: regional capacities and delivery bands."""
import numpy as np, gurobipy as gp

def zones(f, c, K):
    """Region 0..K-1 of every facility: K equal blocks by increasing opening cost, ties by mean unit cost, then by index."""
    r = np.empty(len(f), int); r[np.lexsort((c.mean(axis=1), f))] = np.arange(len(f)); return K*r//len(f)

def bands(c, K):
    """Band 1..K of every pair: K intervals of equal width between the smallest and the largest unit cost of the instance."""
    lo, hi = c.min(), c.max(); return np.minimum(K, 1 + np.floor(K*(c-lo)/(hi-lo)).astype(int))

def shares(c, y):
    """Least-cost shares of each customer at binary openings y, no side constraint."""
    o = np.flatnonzero(y > .5); x = np.zeros(c.shape)
    for j in range(c.shape[1]):
        d = c[o, j]
        if (d == 0).any(): x[o[np.argmin(d)], j] = 1
        else: x[o, j] = 1/d/np.sum(1/d)
    return x

def limit(kind, f, c, K, x=None):
    """Value at the plain solution x, best attainable value and limit, per unit of demand.
    R: regional capacities 10% above the demand in total. B: halfway between the plain solution and the best value, rounded up to 1e-4."""
    m = c.shape[1]
    if kind == 'R':
        now = None if x is None else max(x[zones(f, c, K) == k].sum() for k in range(K))/m; return now, 1/K, round(1.1/K, 4)
    b = bands(c, K); now = (b*x).sum()/m; best = b.min(axis=0).mean(); return now, best, np.ceil((now+best)/2*1e4)/1e4

def build(env, f, c, kind=None, K=0, L=None):
    n, m = c.shape; w = gp.Model(env=env)
    y = w.addMVar(n, vtype='B', obj=f); x = w.addMVar((n, m), ub=1.); z = w.addMVar((n, m), obj=c)
    w.update(); Y, X, Z = y.tolist(), x.tolist(), z.tolist()
    for j in range(m): w.addConstr(gp.quicksum(X[i][j] for i in range(n)) == 1)
    for i in range(n):
        for j in range(m):
            w.addConstr(X[i][j] <= Y[i]); w.addQConstr(X[i][j]*X[i][j] <= Y[i]*Z[i][j])
    if kind == 'R':
        q = zones(f, c, K)
        for k in range(K): w.addConstr(gp.quicksum(X[i][j] for i in range(n) if q[i] == k for j in range(m)) <= L*m)
    elif kind == 'B':
        b = bands(c, K); w.addConstr(gp.quicksum(int(b[i, j])*X[i][j] for i in range(n) for j in range(m)) <= L*m)
    w.update(); return w

def rebuild(plan, v, totals):
    """Openings rounded, then the least-cost allocation of every group at its total, as in groups.py but with no test: the verifier decides."""
    v = np.array(v, float); yc = np.unique(plan.triples[:, 1]); v[yc] = np.rint(v[yc])
    for u, g in zip(totals, plan.groups):
        x, y, z = plan.triples[g.ids].T; c = plan.costs[g.ids]; o = v[y] == 1; free = np.flatnonzero(o & (c == 0)); w = np.zeros(len(x))
        if free.size: w[free[0]] = 1
        elif o.any(): w[o] = 1/c[o]; w /= w.sum()
        v[x] = np.clip(u, 0., 1.)*w; v[z] = v[x]**2
    return v

def from_project(plan, vals):
    """Point of the written model from the solution of Project."""
    v = np.zeros(plan.source.NumVars); k = len(plan.keep); v[plan.keep] = vals[:k]; return rebuild(plan, v, vals[k:k+len(plan.groups)])

def from_drop(plan, v):
    """Second attempt for Drop, if the returned point fails the verifier: same openings and same group totals."""
    return rebuild(plan, v, [v[plan.triples[g.ids, 0]].sum() for g in plan.groups])
