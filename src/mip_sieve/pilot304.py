"""Model builder for the optional trim-loss replay."""
import gurobipy as gp
from mip_sieve.tls303 import Plan,require

def build(env,m,project):
    p=Plan(m) if project else None
    cols=[j for j in range(m.n) if not p or j not in p.drop]
    w=gp.Model(env=env)
    x={j:w.addVar(lb=-gp.GRB.INFINITY,vtype='I' if j in m.I else 'C',
                  obj=float(m.obj.get(j,0))) for j in cols}
    def add(row,t,rhs):
        for j in row:
            if j not in x:
                require(j>=m.n)
                x[j]=w.addVar(lb=0)
        expr=gp.LinExpr([float(a) for a in row.values()],[x[j] for j in row])
        w.addLConstr(expr,{'L+':'>','L-':'<','L=':'='}[t],float(rhs))
    if project:
        for row,t,rhs in p.linear():add(row,t,rhs)
    else:
        for i,t in enumerate(m.dom):
            if t!='Q':add(m.A[i],t,-m.b[i])
        for i in m.q:
            a,b,c=m.A[i:i+3]
            require(not any(m.b[i:i+3]) and sorted(a.values())==[1,1])
            require(set(a)==set(b) and sorted(b.values())==[-1,1] and list(c.values())==[2])
            u,v=a
            y=next(iter(c))
            x[u].LB=x[v].LB=0
            w.addQConstr(x[y]*x[y]<=x[u]*x[v])
    w.update()
    return w,p,x
