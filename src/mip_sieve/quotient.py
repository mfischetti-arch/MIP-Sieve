"""One exact-one quotient, using binary digits in the v0 interface.

The historical driver uses bounded integer counts. This implementation is
for structural and lifting checks, not a replication of the reported times.
"""
from collections import defaultdict
from mip_sieve.sieve import Model,Plan


def quotient(m):
    if len(m.cost)>50000 or len(m.rows)>50000:
        return None
    up={}
    down={}
    incidence=[[] for _ in m.cost]
    for i,(terms,b) in enumerate(m.rows):
        for j,a in terms:
            incidence[j].append((i,a))
        if b in (1,-1) and 2<=len(terms)<=64 and all(a==b for j,a in terms):
            (up if b==1 else down)[tuple(sorted(j for j,a in terms))]=i
    groups=defaultdict(list)
    for cols,i in up.items():
        if cols not in down:continue
        h=down[cols]
        def signature(j):
            return m.cost[j],tuple((r,v) for r,v in incidence[j] if r not in (i,h))
        ordered=sorted((signature(j),j) for j in cols)
        groups[tuple(s for s,j in ordered)].append((i,h,tuple(j for s,j in ordered)))
    for key,group in sorted(groups.items(),key=lambda x:-len(x[1])):
        g=len(group)
        if g<3:continue
        private={j for i,h,cols in group for j in cols}
        if len(private)!=g*len(key):continue
        removed={r for i,h,cols in group for r in (i,h)}
        if any(r in removed for c,entries in key for r,a in entries):continue
        keep=[j for j in range(len(m.cost)) if j not in private]
        idx={j:k for k,j in enumerate(keep)}
        rows={i:[(idx[j],a) for j,a in terms if j in idx]
              for i,(terms,b) in enumerate(m.rows) if i not in removed}
        cost=[m.cost[j] for j in keep]
        digits=[]
        for c,entries in key:
            option=[]
            for k in range(g.bit_length()):
                j=len(cost)
                w=1<<k
                option.append((j,w))
                cost.append(c*w)
                for r,a in entries:rows[r].append((j,a*w))
            digits.append(option)
        result=[(tuple(t),m.rows[i][1]) for i,t in rows.items()]
        for sign in (1,-1):
            result.append((tuple((j,w*sign) for option in digits for j,w in option),sign*g))
        try:
            reduced=Model(tuple(cost),tuple(result),m.offset,m.maximize)
        except ValueError:
            return None
        def recover(y):
            x=[0]*len(m.cost)
            for j in keep:x[j]=y[idx[j]]
            first=0
            for k,option in enumerate(digits):
                last=first+sum(w*y[j] for j,w in option)
                if last>g:return None
                for _,_,cols in group[first:last]:x[cols[k]]=1
                first=last
            return tuple(x) if first==g else None
        return Plan(reduced,recover)
    return None
