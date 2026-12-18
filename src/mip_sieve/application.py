"""Application runner. Complete static single-objective minimization only.
Call with a fresh Gurobi model and a default environment. Caller retains ownership.
A recognizer returns None or an object implementing compact(env), recover(model,small).
An optional prove(model,seconds) method returns a verified primal and lower bound.
"""
from dataclasses import dataclass
from time import perf_counter
import math
import gurobipy as gp
import numpy as np


@dataclass(frozen=True)
class Outcome:
    selected: str | None
    used: str | None
    status: int | None
    objective: float | None
    bound: float | None
    point: np.ndarray | None
    elapsed: float
    probes: tuple
    reason: str
    reserve_used: bool = False
    reserve_bound_conflict: bool = False


def run(model, modules, env, seconds, *, clock=perf_counter):
    start=clock()
    if not math.isfinite(seconds) or seconds<0:
        raise ValueError("invalid budget")
    model.update()
    saved=model.Params.TimeLimit
    limit=min(saved,seconds)
    def remaining():
        return limit-(clock()-start)
    probes=[]
    selected=None
    plan=None
    def answer(used=None,status=gp.GRB.TIME_LIMIT,z=None,b=None,x=None,reason=''):
        backup=None
        if status==gp.GRB.TIME_LIMIT and hasattr(plan,'timeout_reserve'):
            backup=plan.timeout_reserve(z,b)
        conflict=False
        if backup is not None:
            z,x,b,conflict=backup
        elif (status==gp.GRB.TIME_LIMIT and hasattr(plan,'timeout_reserve')
              and z is not None and b is not None and b>z):
            # A matching or better incumbent bypasses timeout_reserve.
            # Never report a negative gap, even on native fallback.
            conflict=True
            floor=plan.fee*(plan.volume if plan.saturated else plan.floor)
            b=float(floor) if floor<=z else None
        return Outcome(selected,used,status,z,b,x,clock()-start,tuple(probes),reason,
                       backup is not None,conflict)
    def bound(m):
        try:
            b=m.ObjBound
            return b if math.isfinite(b) and abs(b)<gp.GRB.INFINITY else None
        except (AttributeError,gp.GurobiError):
            return None
    if model.NumObj!=1 or model.ModelSense!=1 or model.NumScenarios or model.IsMultiObj:
        raise ValueError('requires single-objective static minimization')
    if model.Status!=gp.GRB.LOADED or model.NumStart or model.Params.LazyConstraints:
        raise ValueError('requires fresh static model without starts')
    allowed={'TimeLimit','OutputFlag','Threads','Seed','MIPGap','MIPGapAbs',
             'IntFeasTol','FeasibilityTol','LogToConsole'}
    for key in ('WorkLimit','NodeLimit','SolutionLimit','IterationLimit','Cutoff',
                'PoolSearchMode','BestObjStop','BestBdStop'):
        if getattr(model.Params,key)!=model.getParamInfo(key)[5]:
            raise ValueError('unsupported stopping rule or search mode')
    def optimize(m):
        left=remaining()
        if left<=0:
            return False
        m.Params.TimeLimit=left
        m.optimize()
        return True
    why=''
    for name,recognize in modules:
        if remaining()<=0:
            return answer(reason='budget before recognition')
        before=clock()
        plan=recognize(model)
        probes.append((name,clock()-before,plan is not None))
        if plan is None:
            continue
        selected=name
        if remaining()<=0:
            return answer(reason='budget during recognition')
        try:
            if hasattr(plan,'prove'):
                proof=plan.prove(model,remaining())
                if remaining()<=0:
                    return answer(reason='budget during proof search')
                if proof is not None:
                    x,value=proof
                    if (np.shape(x)!=(model.NumVars,) or not np.isfinite(x).all()
                            or not math.isfinite(value)
                            or float(np.dot(model.getAttr('Obj'),x)+model.ObjCon)!=value):
                        raise ValueError('inconsistent proof')
                    plan.verify_optimum(value)
                    return answer(plan.proof_kind,gp.GRB.OPTIMAL,value,value,x)
            with plan.compact(env) as small:
                for key in sorted(allowed-{'TimeLimit'}):
                    small.setParam(key,getattr(model.Params,key))
                if not optimize(small):
                    return answer(reason='budget during construction')
                if small.Status not in (gp.GRB.OPTIMAL,gp.GRB.TIME_LIMIT):
                    raise ValueError('unconfirmed reduced status')
                b=bound(small)
                if small.SolCount==0:
                    if small.Status==gp.GRB.TIME_LIMIT:
                        if getattr(plan,'saturated',False):
                            b=plan.fee*plan.volume
                        return answer(name,b=b)
                    raise ValueError('no primal solution')
                x=plan.recover(model,small)
                if np.shape(x)!=(model.NumVars,) or not np.isfinite(x).all():
                    raise ValueError('invalid lifted vector')
                z=float(np.dot(model.getAttr('Obj'),x)+model.ObjCon)
                tol=1e-6*max(1.,abs(z))
                packing_timeout=(small.Status==gp.GRB.TIME_LIMIT and hasattr(plan,'timeout_reserve'))
                if not math.isfinite(z) or (b is not None and b>z+tol and not packing_timeout):
                    raise ValueError('invalid lifted cost or dual bound')
                if z>small.ObjVal+tol:
                    raise ValueError('lift increased cost')
                if small.Status==gp.GRB.OPTIMAL:
                    if hasattr(plan,'verify_optimum'):
                        plan.verify_optimum(z)
                    gap=max(model.Params.MIPGapAbs,model.Params.MIPGap*abs(z))
                    if b is None or z-b>gap+1e-8*max(1.,abs(z)):
                        raise ValueError('unconfirmed gap')
                if getattr(plan,'saturated',False):
                    b=plan.volume*plan.fee
                return answer(name,small.Status,z,b,x)
        except (ValueError,ArithmeticError,gp.GurobiError) as exc:
            why=str(exc)
            break
    try:
        if not optimize(model):
            return answer(reason=why or 'budget before native solve')
        z,x=(model.ObjVal,np.asarray(model.getAttr('X'))) if model.SolCount else (None,None)
        if getattr(plan,'saturated',False):
            floor=plan.fee*plan.volume
            if x is not None:
                try:
                    x=plan._checked(np.rint(x))
                    z=float(np.dot(model.getAttr('Obj'),x)+model.ObjCon)
                except ValueError:
                    x=z=None
            if z==floor:
                return answer('native',gp.GRB.OPTIMAL,z,floor,x,why)
            status=model.Status if model.Status==gp.GRB.TIME_LIMIT else None
            return answer('native',status,z,floor,x,'volume proof missing on fallback')
        return answer('native',model.Status,z,bound(model),x,why)
    finally:
        if model.Params.TimeLimit!=saved:
            model.Params.TimeLimit=saved
