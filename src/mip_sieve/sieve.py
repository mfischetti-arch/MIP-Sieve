"""Research API v0. Binary linear models, integer coefficients, <= rows.

Plugins are trusted mathematical code. The runner checks primal recovery,
not the validity of the supplied transformation or the solver's dual proof.
"""
from dataclasses import dataclass, replace
from math import isfinite, gcd
from time import monotonic
from typing import Callable

Row = tuple[tuple[tuple[int, int], ...], int]


@dataclass(frozen=True)
class Model:
    cost: tuple[int, ...]
    rows: tuple[Row, ...]
    offset: int = 0
    maximize: bool = False

    def __post_init__(self):
        def exact(xs):
            if any(type(x) is not int for x in xs) or sum(map(abs,xs)) > 2**40:
                raise ValueError("expected bounded integer data")
        if (type(self.cost) is not tuple or not self.cost or type(self.rows) is not tuple
                or type(self.maximize) is not bool):
            raise ValueError("expected immutable binary model")
        exact((*self.cost,self.offset))
        for row in self.rows:
            if type(row) is not tuple or len(row)!=2 or type(row[0]) is not tuple:
                raise ValueError("invalid row")
            terms,b=row
            seen=set()
            for term in terms:
                if type(term) is not tuple or len(term)!=2:
                    raise ValueError("invalid term")
                j,a=term
                if type(j) is not int or not 0<=j<len(self.cost) or j in seen or not a:
                    raise ValueError("invalid column or coefficient")
                seen.add(j)
            exact((b,*(a for j,a in terms)))

    def value(self,x):
        if len(x)!=len(self.cost) or any(type(v) is not int or v not in (0,1) for v in x):
            return None
        if any(sum(a*x[j] for j,a in terms)>b for terms,b in self.rows):
            return None
        return self.offset+sum(c*v for c,v in zip(self.cost,x))


@dataclass(frozen=True)
class Plan:
    model: Model
    recover: Callable = tuple


@dataclass(frozen=True)
class Answer:
    status: str
    point: tuple = ()
    objective: float | None = None


@dataclass(frozen=True)
class Result:
    selected: str | None
    used: str | None
    answer: Answer
    elapsed: float
    rejected: bool


def verify(model,plan,answer):
    if answer.status not in ('optimal','feasible') or answer.objective is None:
        return None
    if any(not isfinite(v) or abs(v-round(v))>1e-5 for v in answer.point):
        return None
    y=tuple(int(round(v)) for v in answer.point)
    z=plan.model.value(y)
    if z is None or not isfinite(answer.objective) or abs(z-answer.objective)>1e-5:
        return None
    x=plan.recover(y)
    if x is None:
        return None
    x=tuple(x)
    return Answer(answer.status,x,z) if model.value(x)==z else None


def run(model, modules, solve, seconds, *, clock=monotonic):
    """Ordered (name, recognizer) pairs. None from a recognizer means abstention."""
    start=clock()
    if not isfinite(seconds) or seconds<0:
        raise ValueError("invalid time budget")
    remaining=lambda: seconds-(clock()-start)
    selected=None
    rejected=False
    def finish(used,answer):
        return Result(selected,used,answer,clock()-start,rejected)
    for name,recognize in modules:
        if remaining()<=0:
            return finish(None,Answer('limit'))
        plan=recognize(model)
        if plan is None:
            continue
        selected=name
        left=remaining()
        if left<=0:
            return finish(None,Answer('limit'))
        checked=verify(model,plan,solve(plan.model,left))
        if checked is not None:
            return finish(name,checked)
        rejected=True
        break
    left=remaining()
    if left<=0:
        return finish(None,Answer('limit'))
    ans=solve(model,left)
    if ans.status in ('limit','infeasible') and not ans.point and ans.objective is None:
        return finish('native',ans)
    return finish('native',verify(model,Plan(model),ans) or Answer('unverified'))


def divide_rows(m):
    """Round down after exact division of a row's left side by its gcd."""
    rows=[]
    for terms,b in m.rows:
        d=gcd(*(a for j,a in terms))
        if d>1 and b%d:
            rows.append((tuple((j,a//d) for j,a in terms),b//d))
        else:
            rows.append((terms,b))
    return Plan(replace(m,rows=tuple(rows))) if tuple(rows)!=m.rows else None
