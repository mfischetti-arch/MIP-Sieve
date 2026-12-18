"""Optional independent primal check on an untouched Gurobi model, after run().

No solver calls. Raises ValueError on an unsupported input or failed check.
Does not certify a dual bound, optimality, infeasibility or timing.
"""
import math
import numpy as np


def check(original, outcome, *, feasibility=1e-6, integrality=1e-5, cost=1e-6):
    """Check all stored rows, bounds, domains and objective in original order."""
    for tol in (feasibility, integrality, cost):
        if not math.isfinite(tol) or tol < 0:
            raise ValueError('invalid tolerance')
    m = original
    m.update()
    if (m.ModelSense != 1 or m.NumObj != 1 or m.IsMultiObj or m.NumScenarios
            or m.NumGenConstrs or m.NumSOS or m.NumPWLObjVars
            or any(m.getAttr('Lazy'))):
        raise ValueError('unsupported model')
    if outcome.point is None or outcome.objective is None:
        raise ValueError('missing primal solution')
    x = np.asarray(outcome.point, dtype=float)
    if x.shape != (m.NumVars,) or not np.isfinite(x).all():
        raise ValueError('invalid point')
    types = np.asarray(m.getAttr('VType'))
    if not set(types).issubset({'B','I','C'}):
        raise ValueError('unsupported domain')
    if np.any(x < np.asarray(m.getAttr('LB')) - feasibility) or np.any(
            x > np.asarray(m.getAttr('UB')) + feasibility):
        raise ValueError('variable bound')
    integers = x[types != 'C']
    if np.any(abs(integers - np.rint(integers)) > integrality):
        raise ValueError('integrality')
    binaries = x[types == 'B']
    if np.any(binaries < -feasibility) or np.any(binaries > 1+feasibility):
        raise ValueError('binary range')

    def check_rows(residual, sense, kind):
        if not np.isfinite(residual).all():
            raise ValueError('nonfinite residual')
        bad = ((sense != '>') & (residual > feasibility)) | (
               (sense != '<') & (residual < -feasibility))
        if np.any(bad):
            raise ValueError(f'{kind} row {np.flatnonzero(bad)[0]}')

    check_rows(m.getA() @ x - np.asarray(m.getAttr('RHS')),
               np.asarray(m.getAttr('Sense')), 'linear')
    if m.NumQConstrs:
        residuals = []
        for row in m.getQConstrs():
            q = m.getQCRow(row)
            a = q.getLinExpr()
            linear = math.fsum(a.getCoeff(i)*x[a.getVar(i).index] for i in range(a.size()))
            quad = math.fsum(q.getCoeff(i)*x[q.getVar1(i).index]*x[q.getVar2(i).index]
                             for i in range(q.size()))
            residuals.append(quad + linear + a.getConstant() - row.QCRHS)
        check_rows(np.asarray(residuals), np.asarray(m.getAttr('QCSense')), 'quadratic')
    z = float(m.ObjCon + np.asarray(m.getAttr('Obj')) @ x)
    if m.NumQNZs:
        z += float(x @ (m.getQ() @ x))
    if (not math.isfinite(z) or not math.isfinite(outcome.objective)
            or abs(z-outcome.objective) > cost*max(1.,abs(z))):
        raise ValueError('objective mismatch')
    return z

