"""Benders decomposition for uncapacitated quadratic location, written for this paper after Fischetti, Ljubic and Sinnl (2017).

It starts from a plan of location.recognize and replaces the solution phase only. The first n variables of the final
model are the openings, so plan.recover applies unchanged.
"""
from time import perf_counter as clock
import math
import numpy as np
import gurobipy as gp
from gurobipy import GRB

EPS = 1e-5              # epsilon of the 2017 paper, used only for delta = 2 epsilon
NODE_ROUNDS = 20        # rounds of cuts at a fractional node
ROOT_ITERS = 2000
STALL = 5
PROGRESS = 1e-6         # smallest relative increase of the bound that counts as progress


class Separator:
    """Aggregated cut w >= sum_j [lam_j - sum_i h_ij(lam_j) y_i], valid for every lam_j >= 0."""

    def __init__(self, cost):
        self.c = np.asarray(cost, dtype=float)
        self.n, self.m = self.c.shape
        self.order = np.argsort(self.c, axis=0, kind="stable")
        self.cs = np.take_along_axis(self.c, self.order, axis=0)
        with np.errstate(divide="ignore"):
            self.inv = np.where(self.c > 0, 1.0 / self.c, 0.0)
            self.invs = np.where(self.cs > 0, 1.0 / self.cs, 0.0)
        self.free = self.c == 0
        self.has_free = bool(self.free.any())
        self.cols = np.arange(self.m)

    def multipliers(self, y):
        ys = y[self.order]
        r = ys * self.invs
        tail = np.cumsum(r[::-1], axis=0)[::-1]             # position k included
        head = np.cumsum(ys, axis=0) - ys                   # position k excluded
        hit = head + self.cs * tail >= 1.0
        k = hit.argmax(axis=0)
        found = hit[k, self.cols]
        t = tail[k, self.cols]
        lam = np.where(found & (t > 0), 2.0 * (1.0 - head[k, self.cols]) / np.where(t > 0, t, 1.0), 0.0)
        # Total just below one by rounding: all the links are active.
        lam = np.where(found, lam, 2.0 * self.cs[-1])
        return np.maximum(lam, 0.0)

    def cut(self, y):
        """Returns (constant, coefficients h): w >= constant - h @ y."""
        lam = self.multipliers(np.clip(y, 0.0, None))
        h = np.where(2.0 * self.c >= lam, 0.25 * lam * lam * self.inv, lam - self.c)
        if self.has_free:
            h[self.free] = np.broadcast_to(lam, h.shape)[self.free]
        return float(lam.sum()), h.sum(axis=1)

    def cost(self, mask):
        """Least allocation cost for integer openings."""
        on = np.asarray(mask, dtype=bool)
        s = self.inv[on].sum(axis=0)
        if self.has_free:
            paid = ~self.free[on].any(axis=0)
            return float((1.0 / s[paid]).sum())
        return float((1.0 / s).sum())


def violation_tol(w):
    return max(1e-6, 1e-9 * abs(w))


def rounding(y):
    """Heuristic (a) of the 2017 paper for the quadratic case: fixed threshold max y - 0.2."""
    return y >= y.max() - 0.2


def root_inout(sep, opening, env, deadline):
    """In-out loop of Section 4.2 of the 2017 paper on the relaxation. Returns active cuts, bound, y and statistics."""
    n = sep.n
    lp = gp.Model(env=env)
    lp.Params.Threads = 1
    lp.Params.Method = 1
    y = lp.addMVar(n, ub=1.0, obj=opening)
    w = lp.addVar(obj=1.0)
    lp.addConstr(y.sum() >= 1.0)
    active = []                                             # (row, constant, h)
    stab = np.ones(n)
    mu, delta = 0.2, 2.0 * EPS
    best, stall, it, ncuts, stopped = -math.inf, 0, 0, 0, "stall"
    lp.optimize()
    ystar = y.X
    while it < ROOT_ITERS:
        if clock() >= deadline:
            stopped = "time"
            break
        it += 1
        stab = 0.5 * (stab + ystar)
        a, h = sep.cut(mu * ystar + (1.0 - mu) * stab + delta)
        row = lp.addConstr(gp.LinExpr([1.0, *h.tolist()], [w, *y.tolist()]) >= a)
        active.append((row, a, h))
        ncuts += 1
        lp.optimize()
        if lp.Status != GRB.OPTIMAL:
            raise RuntimeError(f"LP radice: stato {lp.Status}")
        ystar, bound = y.X, lp.ObjVal
        if bound > best + PROGRESS * max(1.0, abs(best)):
            best, stall = bound, 0
        else:
            best = max(best, bound)
            stall += 1
            if stall >= STALL:
                stall = 0
                if mu < 1.0:
                    mu = 1.0
                elif delta > 0.0:
                    delta = 0.0
                else:
                    break
        if it % 5 == 0:
            keep = []
            for cut in active:
                if cut[0].Slack < -1e-9 * max(1.0, abs(cut[1])):
                    lp.remove(cut[0])
                else:
                    keep.append(cut)
            active = keep
    else:
        stopped = "iters"
    if len(active):
        lp.update()
        lp.optimize()
        ystar = y.X
        active = [c for c in active if c[0].Slack >= -1e-9 * max(1.0, abs(c[1]))]
        best = lp.ObjVal
    lp.dispose()
    return [(a, h) for _, a, h in active], best, ystar, {
        "root_iters": it, "root_cuts_made": ncuts, "root_cuts_kept": len(active), "root_stop": stopped}


class Callback:
    def __init__(self, sep, opening, constant, base=False):
        self.sep, self.f, self.k, self.base = sep, opening, constant, base
        self.node, self.rounds, self.max_rounds = -1.0, 0, 0
        self.user = self.lazy = self.heur = self.calls = 0
        self.best = math.inf
        self.pending = None
        self.secs = 0.0
        self.error = None

    def offer(self, mask):
        val = float(self.f[mask].sum()) + self.sep.cost(mask)
        if val < self.best - 1e-9 * max(1.0, abs(val)):
            self.best, self.pending = val, mask.copy()

    def __call__(self, model, where):
        if where not in (GRB.Callback.MIPNODE, GRB.Callback.MIPSOL):
            return
        t = clock()
        try:
            self.node_event(model) if where == GRB.Callback.MIPNODE else self.sol_event(model)
        except Exception as exc:                            # an error must not become a false proof of optimality
            self.error = repr(exc)
            model.terminate()
        self.secs += clock() - t

    def node_event(self, model):
        if model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
            return
        self.calls += 1
        node = model.cbGet(GRB.Callback.MIPNODE_NODCNT)
        self.rounds = self.rounds + 1 if node == self.node else 1
        self.node = node
        self.max_rounds = max(self.max_rounds, self.rounds)
        v = np.asarray(model.cbGetNodeRel(model._all))
        y, w = v[:-1], v[-1]
        if not self.base:
            self.offer(rounding(y))
        if self.pending is not None:
            mask, self.pending = self.pending, None
            model.cbSetSolution(model._all, [*mask.astype(float).tolist(), self.sep.cost(mask)])
            self.heur += 1
        if self.rounds > NODE_ROUNDS and node > 0:
            return
        a, h = self.sep.cut(y)
        if a - float(h @ y) > w + violation_tol(w):
            model.cbCut(gp.LinExpr([1.0, *h.tolist()], [model._all[-1], *model._all[:-1]]) >= a)
            self.user += 1

    def sol_event(self, model):
        v = np.asarray(model.cbGetSolution(model._all))
        mask, w = v[:-1] > 0.5, v[-1]
        if not mask.any():
            return
        true = self.sep.cost(mask)
        if true <= w + violation_tol(w):
            self.best = min(self.best, float(self.f[mask].sum()) + true)
            return
        a, h = self.sep.cut(mask.astype(float))
        wv, yv = model._all[-1], model._all[:-1]
        model.cbLazy(gp.LinExpr([1.0, *h.tolist()], [wv, *yv]) >= a)
        closed = np.flatnonzero(~mask)                      # FLS (45)
        model.cbLazy(gp.LinExpr([1.0, *([true] * len(closed))], [wv, *[yv[i] for i in closed]]) >= true)
        self.lazy += 2
        if not self.base:
            self.offer(mask)


def solve(plan, env, seed, time_limit, base=False):
    """Build and solve. Returns the Gurobi model and statistics. With base=True no in-out loop and no heuristic."""
    t0 = clock()
    deadline = t0 + time_limit
    opening = np.asarray(plan.opening, dtype=float)
    sep = Separator(plan.cost)
    info = {"root_bound": None, "t_sort_s": clock() - t0}
    cuts, ystar = [], None
    if not base:
        cuts, bound, ystar, stats = root_inout(sep, opening, env, deadline)
        info.update(stats, root_bound=bound + plan.constant)
    info["t_root_s"] = clock() - t0
    mip = gp.Model(env=env)
    yv = mip.addVars(sep.n, vtype=GRB.BINARY, obj=opening.tolist()).values()
    w = mip.addVar(obj=1.0)
    mip._all = [*yv, w]
    mip.ObjCon = float(plan.constant)
    mip.addConstr(gp.quicksum(yv) >= 1.0)
    for a, h in cuts:
        mip.addConstr(gp.LinExpr([1.0, *h.tolist()], [w, *yv]) >= a)
    cb = Callback(sep, opening, plan.constant, base)
    if ystar is not None:
        mask = rounding(ystar)
        cb.best = float(opening[mask].sum()) + sep.cost(mask)
        mip.update()
        mip.setAttr("Start", mip._all, [*mask.astype(float).tolist(), sep.cost(mask)])
    mip.Params.Threads = 1
    mip.Params.Seed = int(seed)
    mip.Params.LazyConstraints = 1
    mip.Params.PreCrush = 1
    mip.update()
    info["t_build_s"] = clock() - t0
    left = deadline - clock()
    t1 = clock()
    if left > 0:
        mip.Params.TimeLimit = left
        mip.optimize(cb)
    info["t_solve_s"] = clock() - t1
    if cb.error:
        raise RuntimeError(cb.error)
    info.update(user_cuts=cb.user, lazy_cuts=cb.lazy, heur_sols=cb.heur, node_calls=cb.calls,
                max_rounds=cb.max_rounds, t_callback_s=cb.secs)
    return mip, info
