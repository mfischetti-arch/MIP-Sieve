"""One-sided compact MILP comparator for discrete TLS, not a transport model."""
from fractions import Fraction
import gurobipy as gp
from mip_sieve.tls303 import Plan


def product(left, right, demand, first):
    """Return local rows and linear contribution to the covering constraint."""
    if len(left) > len(right):
        left, right = right, left
    # z_i is the useful portion of B allocated to active option i.
    cap = {i: min(max(right.values()), Fraction(demand) / a)
           for i, a in left.items()}
    limit = max(cap.values())
    shared = {j: -min(limit, b) for j, b in right.items()}
    rows = []
    terms = {}
    for k, (i, a) in enumerate(left.items(), first):
        terms[k] = a
        shared[k] = 1
        rows.append(({k: 1, i: -cap[i]}, 'L-', 0))
        if cap[i] < limit:
            # Tighter than the shared bound when a high option is selected.
            row = {j: -min(cap[i], b) for j, b in right.items()}
            row[k] = 1
            rows.append((row, 'L-', 0))
    rows.append((shared, 'L-', 0))
    return rows, terms


def linear(plan):
    m = plan.m
    for h, t in enumerate(m.dom):
        if t != 'Q' and h not in plan.groups:
            yield m.A[h], t, -m.b[h]
    first = m.n
    for h, triples in plan.groups.items():
        demand = plan.rhs[h]
        cover = {}
        for u, v, _ in triples:
            rows, terms = product(plan.menus[u], plan.menus[v], demand, first)
            yield from rows
            cover.update(terms)
            first += len(terms)
        yield cover, 'L+', demand


def build(instance, env):
    """Same return convention as pilot304.build. Reuse recognition and lift only."""
    p = Plan(instance)
    w = gp.Model(env=env)
    try:
        x = {j: w.addVar(lb=-gp.GRB.INFINITY,
                         vtype='I' if j in instance.I else 'C',
                         obj=float(instance.obj.get(j, 0)))
             for j in range(instance.n) if j not in p.drop}
        for row, t, rhs in linear(p):
            for j in row:
                if j >= instance.n and j not in x:
                    x[j] = w.addVar(lb=0)
            expr = gp.LinExpr([float(a) for a in row.values()], [x[j] for j in row])
            w.addLConstr(expr, {'L+': '>', 'L-': '<', 'L=': '='}[t], float(rhs))
        w.update()
        return w, p, x
    except BaseException:
        w.dispose()
        raise
