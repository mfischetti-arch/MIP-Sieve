"""Small random location models written with copies of the variables."""
import gurobipy as gp


def disguise(rng, f, c, env, side, mode):
    """Location model where some variables of the cones are replaced by scaled copies, possibly in chains.

    mode 0: h = y/2 as in CBLIB; 1: random scales that cancel exactly; 2: also copies of x and z, chains, fixed columns."""
    n, m = c.shape
    g = gp.Model(env=env)
    y = g.addVars(n, vtype='B', obj=f.tolist())
    x, z = g.addVars(n, m), g.addVars(n, m, obj=c.ravel().tolist())

    def copy(v, k, free=False):                               # new variable w = k v
        w = g.addVar(lb=0.0 if k > 0 and not free else -gp.GRB.INFINITY, ub=0.0 if k < 0 and not free else gp.GRB.INFINITY)
        a = float(rng.choice([1.0, 2.0, -4.0]))
        g.addConstr(a * w - a * k * v == 0)
        return w
    dummy = [g.addVar(lb=d, ub=d) for d in ((0.0,) if mode < 2 else (0.0, 0.75))]
    for j in range(m):
        g.addConstr(x.sum('*', j) == 1)
    for i in range(n):
        for j in range(m):
            g.addConstr(x[i, j] <= y[i])
            k = 0.5 if mode == 0 else float(rng.choice([0.25, 0.5, 2.0, -1.0]))
            h, zz, xx, coef = copy(y[i], k), z[i, j], x[i, j], 1 / k
            if mode == 2 and rng.random() < .5:
                h = copy(h, -2.0, True); coef /= -2.0
            if mode == 2 and rng.random() < .3:
                xx = copy(xx, 1.0)
            g.addQConstr(xx * xx <= coef * h * zz)
    if side:
        g.addConstr(gp.quicksum(x[i, j] for i in range(0, n, 2) for j in range(m)) >= .4 * m)
    if mode == 2:
        g.addConstr(y.sum() + 4 * dummy[1] <= n + 3)
    g.update()
    return g
