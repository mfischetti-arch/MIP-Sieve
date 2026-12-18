"""Bin packing component, derived from the validated application sources.
Complete binary assignment models only. No historical dispatcher dependencies.
"""
from dataclasses import dataclass
from math import gcd
from bisect import bisect_left,bisect_right
from itertools import accumulate
from collections import defaultdict
from mip_sieve.packing_limits import too_many_visits, too_many_arcs
from time import perf_counter as clock
import math
import heapq
import numpy as np
import gurobipy as gp


def matrix(m):
    if (m.NumVars+m.NumConstrs>300000 or m.DNumNZs>2000000 or m.NumIntVars==0
        or m.Status!=gp.GRB.LOADED or m.NumObj!=1 or m.NumStart or m.NumSOS
        or m.NumGenConstrs or m.NumQConstrs or m.NumQNZs or m.NumScenarios
        or m.NumPWLObjVars or m.Params.LazyConstraints or m.Params.PoolSearchMode
        or m.Params.Cutoff!=m.getParamInfo("Cutoff")[5] or any(m.getAttr("Lazy"))):
        return None
    a=m.getA().tocsr()
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    args=(a,)+tuple(np.asarray(m.getAttr(k)) for k in ("Sense","RHS","Obj","LB","UB","VType"))
    if not np.all(np.isin(args[-1],["B","I","C"])):
        return None
    return args

@dataclass
class Flow:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    items: list
    source: int
    arcs: list
    fees: list
    price: int
    minbins: int
    minactive: list


def lower(types, capacity):
    """Volume and cardinality lower bounds for every heavy-item prefix."""
    weight = count = bound = 0
    for w, demand in sorted(types, reverse=True):
        weight += w*demand
        count += demand
        per_bin = capacity//w
        bound = max(bound, (count+per_bin-1)//per_bin)
    return max(bound, (weight+capacity-1)//capacity)


def build(x, y, z, items, types, setup, c, capacity):
    if len(types)>256:
        return None
    by_class = [[] for _ in setup]
    fees = [0]*len(setup)
    for h, (g, w) in enumerate(types):
        if w+int(setup[g])>capacity:
            return None
        by_class[g].append((w,len(items[h])))
        fees[g] = int(c[y[items[h][0],0]])
    minactive = [lower(group, capacity-int(setup[g])) for g,group in enumerate(by_class)]
    all_types = [pair for group in by_class for pair in group]
    all_types += [(int(a),b) for a,b in zip(setup,minactive) if a]
    minbins = max(max(minactive),lower(all_types,capacity))
    # Keep each class contiguous, heavy items first. Class identifiers are
    # irrelevant except to break ties between otherwise isomorphic classes.
    order = sorted(range(len(types)),key=lambda h:(-int(setup[types[h][0]]),
        -fees[types[h][0]],types[h][0],-types[h][1]))
    states, signatures, arcs = {}, {}, []
    visits = 0

    def visit(i, free, active):
        nonlocal visits
        if i==len(order):
            return 0 if free<capacity else -1  # sink, or empty-bin prohibition
        state = (i,free,active)
        if state in states:
            return states[state]
        h = order[i]
        g,w = types[h]
        same = i+1<len(order) and types[order[i+1]][0]==g
        take = min(len(items[h]), max(0,(free-(0 if active else int(setup[g])))//w))
        visits += 1+take
        if visits>400000:
            raise OverflowError
        choices = []
        for amount in range(take+1):
            first = amount>0 and not active
            rest = free-amount*w-(int(setup[g]) if first else 0)
            child = visit(i+1,rest,same and (active or amount>0))
            if child>=0:
                choices.append((child,h,amount,g if first else -1))
        # Contract forced skips. Merge only nodes with identical labelled
        # continuation arcs, including the charge for entering a class.
        if not choices:
            node = -1
        elif len(choices)==1 and choices[0][2]==0:
            node = choices[0][0]
        else:
            key = tuple(choices)
            node = signatures.get(key)
            if node is None:
                node = signatures[key] = len(signatures)+1
                arcs.extend((node,*edge) for edge in choices)
                if len(arcs)>60000:
                    raise OverflowError
        states[state] = node
        return node

    try:
        source = visit(0,capacity,False)
    except (OverflowError,RecursionError):
        return None
    if source<=0:
        return None
    return Flow(x,y,z,items,source,arcs,fees,int(c[z[0]]),minbins,minactive)


class ArcModel:
    @staticmethod
    def apply(w,route,p):
        import gurobipy as gp
        w.remove(w.getConstrs())
        w.remove(w.getVars())
        w.update()
        def row(sense,rhs):
            return w.addLConstr(gp.LinExpr(),sense,rhs)
        demand = [row("=",len(group)) for group in p.items]
        balance = [None]+[row("=",0) for _ in range(1,p.source)]
        active = [row(">",lb) for lb in p.minactive]
        bins = [row(">",p.minbins),row("<",len(p.z))]
        for start,end,h,num,g in p.arcs:
            col = gp.Column()
            obj, ub = 0,len(p.z)
            if start==p.source:
                col.addTerms([1,1],bins)
                obj += p.price
            else:
                col.addTerms(1,balance[start])
            if end:
                col.addTerms(-1,balance[end])
            if num:
                col.addTerms(num,demand[h])
                ub = min(ub,len(p.items[h])//num)
            if g>=0:
                col.addTerms(1,active[g])
                obj += p.fees[g]
            w.addVar(vtype="I",ub=ub,obj=obj,column=col)
        w.update()
        if w.NumVars!=len(p.arcs):raise ValueError("arc count mismatch")

    @staticmethod
    def restore(x,p,kept,n):
        if x.shape!=(len(p.arcs),) or not np.isfinite(x).all():
            return None
        flow = np.rint(x)
        if np.any(abs(x-flow)>1.001e-5) or np.any(flow<0) or np.any(flow>len(p.z)):
            return None
        outgoing = [[] for _ in range(p.source+1)]
        for i in np.flatnonzero(flow):
            outgoing[p.arcs[i][0]].append(i)
        out = np.zeros(n)
        unused = [group.copy() for group in p.items]
        for b,j in enumerate(p.z):
            if not outgoing[p.source]:
                break
            out[j] = 1
            node = p.source
            while node:
                if not outgoing[node]:
                    return None
                i = outgoing[node][-1]
                flow[i] -= 1
                if not flow[i]:
                    outgoing[node].pop()
                _,node,h,amount,_ = p.arcs[i]
                if amount>len(unused[h]):
                    return None
                for _ in range(amount):
                    a = unused[h].pop()
                    out[p.x[a,b]] = out[p.y[a,b]] = 1
        return None if any(unused) or np.any(flow) else out


def sizes(columns, rows, nz):
    """k bins and n items imply k=2*columns-nz and n=rows-k."""
    if columns+rows>300000 or nz!=int(nz):
        return False
    k=2*columns-int(nz)
    n=rows-k
    return n>=2 and k>=2 and columns==(n+1)*k


def plain(A,s,b,c,l,u,t,*,builder=build):
    rows,cols=A.shape
    if (not sizes(cols,rows,A.nnz) or not A.has_canonical_format
            or not np.isin(t,["B","I"]).all() or np.any(l!=0) or np.any(u!=1)
            or not np.isfinite(c).all() or np.any(c!=np.rint(c)) or np.any(c>1e7)
            or not np.isfinite(A.data).all() or np.any(A.data!=np.rint(A.data))
            or np.any(abs(A.data)>1e8)):
        return None
    k=2*cols-A.nnz
    n=rows-k
    item=np.flatnonzero(s=="=")
    bins=np.flatnonzero((s=="<")|(s==">"))
    width=np.diff(A.indptr)
    if (len(item)!=n or len(bins)!=k or np.any(width[item]!=k)
            or np.any(width[bins]!=n+1) or np.any(b[bins]!=0) or np.any(abs(b[item])!=1)):
        return None
    pos=A.indptr[item,None]+np.arange(k)
    assignment=A.indices[pos]
    if (np.any(A.data[pos]!=b[item,None]) or np.any(c[assignment]!=0)
            or np.any(np.bincount(assignment.ravel(),minlength=cols)>1)):
        return None
    # Each column must appear once in the entire capacity block. Sorting
    # each bin by the other incidence reconstructs its assignment columns.
    pos=A.indptr[bins,None]+np.arange(n+1)
    idx=A.indices[pos]
    if np.any(np.bincount(idx.ravel(),minlength=cols)!=1):
        return None
    owner=np.full(cols,-1,dtype=np.intp)
    owner[assignment]=np.arange(n)[:,None]
    pos=np.take_along_axis(pos,np.argsort(owner[idx],axis=1),axis=1)
    idx=A.indices[pos]
    if np.any(owner[idx]!=np.arange(-1,n)):
        return None
    z=idx[:,0]
    x=idx[:,1:].T
    coeff=A.data[pos]*np.where(s[bins]=="<",1,-1)[:,None]
    if (c[z[0]]<=0 or np.any(c[z]!=c[z[0]]) or coeff[0,0]>=0
            or np.any(coeff!=coeff[0]) or np.any(coeff[0,1:]<=0)):
        return None
    capacity=int(-coeff[0,0])
    groups={}
    for i,w in enumerate(coeff[0,1:]):
        groups.setdefault(int(w),[]).append(i)
        if len(groups)>256:
            return None
    weights=sorted(groups)
    items=[groups[w] for w in weights]
    # One costless class. Alias y to x for R115: all indexed fees are zero,
    # and its second write in restore is idempotent on each selected item.
    # The inherited search caps are 400,000 transitions and 60,000 arcs.
    p=builder(x,x,z,items,[(0,w) for w in weights],[0],c,capacity)
    if p is None or len(p.arcs)>max(512,4*cols):
        return None
    # Number of first activations equals number of nonempty bins. R115
    # already imposes the same lower bound on the latter, so omit this row.
    p.arcs=[(a,b,h,num,-1) for a,b,h,num,_ in p.arcs]
    p.fees=[]
    p.minactive=[]
    return p


@dataclass
class Plan:
    x: np.ndarray
    z: np.ndarray
    weights: np.ndarray
    capacity: int
    fee: int
    drop: tuple
    unfix: tuple
    targets: np.ndarray
    score: np.ndarray
    rank: np.ndarray
    original: tuple

    def lift(self, v, tol=1e-5):
        """Return a checked 0/1 vector in original column order or None."""
        A,s,b,l,u=self.original
        if v is None or not 0<=tol<=1e-5:
            return None
        a=np.asarray(v,dtype=float)
        if a.shape!=u.shape or not np.isfinite(a).all():
            return None
        y=np.rint(a)
        if np.any(abs(a-y)>tol) or np.any((y!=0)&(y!=1)):
            return None
        y=y.astype(np.int64)
        z=y[self.z]
        x=y[self.x]
        if np.any(x.sum(axis=1)!=1) or np.any(self.weights@x>self.capacity*z):
            return None
        if self.rank is not None:
            first=np.where(x,self.rank[:,None],len(self.rank)).min(axis=0)
            order=np.lexsort((first,-z))
        else:
            order=np.lexsort((-(self.score@x),-z))
        y[self.z[self.targets]]=z[order]
        y[self.x[:,self.targets]]=x[:,order]
        if np.any(y<l) or np.any(y>u) or y[self.z].sum()!=z.sum():
            return None
        delta=A@y-b
        if not np.all(np.where(s=="=",delta==0,np.where(s=="<",delta<=0,delta>=0))):
            return None
        return y.astype(float)


def _topo(edges,priority):
    """Topological bin labels. Prefer bins with fewer forbidden items."""
    incoming=[0]*len(edges)
    for row in edges:
        for j in row:
            incoming[j]+=1
    q=[(priority[i],i) for i,d in enumerate(incoming) if not d]
    heapq.heapify(q)
    result=[]
    while q:
        _,i=heapq.heappop(q)
        result.append(i)
        for j in edges[i]:
            incoming[j]-=1
            if not incoming[j]:
                heapq.heappush(q,(priority[j],j))
    return np.asarray(result,dtype=np.intp) if len(result)==len(edges) else None


def ordered(A,s,b,c,l,u,t):
    """Classify every extra row, then prove a single compatible relabeling."""
    r,p=A.shape
    k=int(np.count_nonzero(c))
    if (k<2 or p%k or p//k<3 or p+r>300000 or A.nnz>2000000
            or A.format!="csr" or not A.has_canonical_format
            or not np.isfinite(A.data).all() or np.any(A.data==0)
            or np.any(abs(A.data)>10**8) or np.any(A.data!=np.rint(A.data))
            or np.any(l!=0) or not np.isin(u,[0,1]).all()
            or not np.isin(s,["=","<",">"]).all()):
        return None
    n=p//k-1
    if r<n+k or (r==n+k and np.all(u==1)):
        return None
    size=np.diff(A.indptr)
    item=(s=="=")&(abs(b)==1)&(size==k)
    opened=np.flatnonzero(c)
    if np.any(u[opened]!=1):
        return None
    touches=np.bincount(np.repeat(np.arange(r),size)[c[A.indices]!=0],minlength=r)
    bins=(s!="=")&(size==n+1)&(touches==1)&(b==0)
    keep=np.flatnonzero(item|bins)
    if int(item.sum())!=n or int(bins.sum())!=k:
        return None
    data=[]
    def capture(x,y,z,items,types,setup,c,capacity):
        w=np.empty(n,dtype=np.int64)
        for group,(_,weight) in zip(items,types):
            w[group]=weight
        data.append((x,z,w,capacity))
    plain(A[keep],s[keep],b[keep],c,l,np.ones_like(u),t,builder=capture)
    if not data:
        return None
    x,z,w,capacity=data[0]
    owner=np.empty(p,dtype=np.intp)
    owner[x]=np.arange(k)
    owner[z]=np.arange(k)
    who=np.full(p,-1,dtype=np.intp)
    who[x]=np.arange(n)[:,None]
    edges=[set() for _ in range(k)]
    forbidden=(u[x]==0)
    precedence=[]
    score=None
    extra=~(item|bins)
    drop=tuple(map(int,np.flatnonzero(extra)))
    # Validate x_ij <= y_j in a single pass, including reversed signs and
    # arbitrary column order. Other two-column rows still need full checks.
    links=np.flatnonzero(extra&(size==2)&(touches==1)&(b==0)&(s!="="))
    if len(links):
        start=A.indptr[links]
        at=start+(who[A.indices[start]]==-1)
        opening=2*start+1-at
        if (np.any(owner[A.indices[at]]!=owner[A.indices[opening]]) or
                np.any(A.data[at]!=-A.data[opening]) or
                np.any((A.data[at]>0)!=(s[links]=="<"))):
            return None
        extra[links]=False
    for i in np.flatnonzero(extra):
        if b[i]!=0:
            return None
        a=slice(A.indptr[i],A.indptr[i+1])
        ix=A.indices[a]
        v=A.data[a]*(1 if s[i]=="<" else -1)
        if len(ix)==1 and (s[i]=="=" or v[0]>0) and who[ix[0]]>=0:
            j=ix[0]
            forbidden[who[j],owner[j]]=True
            continue
        if s[i]=="=" or not len(ix):
            return None
        neg=ix[v<0]
        pos=ix[v>0]
        if not len(neg) or not len(pos):
            return None
        first,last=owner[neg[0]],owner[pos[0]]
        if np.any(owner[neg]!=first) or np.any(owner[pos]!=last):
            return None
        uniform=np.all(abs(v)==abs(v[0]))
        if touches[i]:
            if len(ix)!=2 or not uniform or who[neg[0]]!=-1:
                return None
            if who[pos[0]]>=0:
                if last!=first:  # only x_ij <= y_j is implied
                    return None
                continue
        elif len(pos)==1 and uniform and who[pos[0]] not in who[neg]:
            # First-use order. All earlier ranked items must be in the RHS.
            precedence.append((int(who[pos[0]]),set(map(int,who[neg]))))
        else:
            # The same positive item score, up to scale, on both sides.
            left={int(who[j]):-int(vv) for j,vv in zip(ix,v) if vv<0}
            right={int(who[j]):int(vv) for j,vv in zip(ix,v) if vv>0}
            if left!=right:
                return None
            g=gcd(*left.values())
            rule={j:v//g for j,v in left.items()}
            if score is not None and rule!=score:
                return None
            score=rule
        if first==last:
            return None
        edges[first].add(last)
    targets=_topo(edges,forbidden.sum(axis=0))
    if targets is None:
        return None
    rank=None
    if precedence or forbidden.any():
        if score is not None:
            return None
        # A bin containing item i is among the first rank[i]+1 bins.
        bad=forbidden[:,targets]
        prefix=np.where(bad.any(axis=1),bad.argmax(axis=1),k)
        latest=np.where(prefix==k,n,prefix)
        for i,prior in precedence:
            latest[i]=min(latest[i],len(prior)+1)
        order=np.argsort(latest,kind="stable")
        rank=np.argsort(order)
        if np.any(rank>=latest):
            return None
        for i,prior in precedence:
            if any(j not in prior for j in order[:rank[i]]):
                return None
    key=np.zeros(n,dtype=np.int64)
    for i,val in (score or {}).items():
        key[i]=val
    original=(A.astype(np.int64),s.copy(),b.astype(np.int64),l.copy(),u.copy())
    return Plan(x,z,w,capacity,int(c[z[0]]),drop,tuple(map(int,np.flatnonzero(u==0))),
                targets,key,rank,original)


def packing_lower(w,c):
    """For h <= c/2, a bin with weight > c-h has no other item >= h."""
    a=sorted(w)
    prefix=list(accumulate(a,initial=0))
    best=prefix[-1]
    bound=0
    for h in sorted(set(a)):
        per_bin=c//h
        i=bisect_left(a,h)
        bound=max(bound,(len(a)-i+per_bin-1)//per_bin)
        if 2*h<=c:
            j=bisect_right(a,c-h)
            best=max(best,(len(a)-j)*c+prefix[j]-prefix[i])
    return max(bound,(best+c-1)//c)


def packing(w,c,k,deadline=math.inf):
    """Return a volume/threshold/cardinality-tight partition, or abstain."""
    n=len(w)
    if not 0<n<=512 or min(w)<=0 or max(w)>c:
        return None
    lb=packing_lower(w,c)
    if lb>k:
        return None
    order=sorted(range(n),key=lambda i:-w[i])
    for best in (False,True):
        gap=[]
        bins=[]
        for i in order:
            if clock()>=deadline:
                return None
            choices=(j for j,s in enumerate(gap) if s>=w[i])
            j=min(choices,key=gap.__getitem__,default=None) if best else next(choices,None)
            if j is None:
                if len(bins)==lb:
                    break
                j=len(bins)
                gap.append(c)
                bins.append([])
            gap[j]-=w[i]
            bins[j].append(i)
        else:
            if len(bins)==lb:
                return bins
    # Bound the number and width of all subset-sum shifts before allocation.
    if c>65536 or n*n*c>1_000_000_000:
        return None
    bins=[]
    while order:
        if len(bins)==lb or clock()>=deadline:
            return None
        first,*order=order
        room=c-w[first]
        mask=(1<<(room+1))-1
        states=[1]
        for i in order:
            states.append(states[-1]|((states[-1]<<w[i])&mask))
            if states[-1].bit_length()==room+1:
                break
        goal=states[-1].bit_length()-1
        chosen={first}
        for j in reversed(range(len(states)-1)):
            if not ((states[j]>>goal)&1):
                chosen.add(order[j])
                goal-=w[order[j]]
        if goal:
            return None
        bins.append(sorted(chosen))
        order=[i for i in order if i not in chosen]
    return bins if len(bins)==lb else None


def certificate(args,x,z,items,types,capacity,deadline):
    if len(x)>512:
        return None
    w=[0]*len(x)
    for group,(_,a) in zip(items,types):
        for i in group:
            w[i]=int(a)
    bins=packing(w,capacity,len(z),deadline)
    if bins is None:
        return None
    A,s,b,c,*_=args
    vector=np.zeros(len(c))
    vector[z[:len(bins)]]=1
    for j,group in enumerate(bins):
        vector[x[group,j]]=1
    # Verify original rows. All integer sums are exact in binary64 under
    # plain120's coefficient and dimensions caps (300000 * 1e8 < 2**53).
    lhs=A@vector
    if not np.all(np.where(s=="=",lhs==b,np.where(s=="<",lhs<=b,lhs>=b))):
        return None
    value=len(bins)*int(c[z[0]])
    if float(c@vector)!=value:
        return None
    return vector,float(value)


def exact_triples(weights, capacity, deadline):
    """A sparse restriction for finding certificates only."""
    n = len(weights)
    if not 0 < n <= 300 or n%3 or sum(weights) != n//3*capacity:
        return None
    by_weight = defaultdict(list)
    for i,w in enumerate(weights):
        by_weight[w].append(i)
    patterns = []
    seen = set()
    for i,w in enumerate(weights):
        if clock() >= deadline:
            return None
        for j in range(i+1,n):
            for h in by_weight.get(capacity-w-weights[j],()):
                if h > j:
                    patterns.append((i,j,h))
                    seen.update((i,j,h))
                    if len(patterns)>5000:
                        return None
    return patterns if len(seen)==n else None


def triple_proof(model, weights, capacity, x, z, deadline):
    if len(z) < len(weights)//3:
        return None
    patterns = exact_triples(weights,capacity,deadline)
    if patterns is None or clock() >= deadline:
        return None
    with model.copy() as aux:
        aux.remove(aux.getConstrs())
        aux.remove(aux.getVars())
        aux.update()
        choices = aux.addVars(len(patterns),vtype='B')
        cover = [[] for _ in weights]
        for j,p in enumerate(patterns):
            for i in p:
                cover[i].append(choices[j])
        for row in cover:
            aux.addConstr(gp.quicksum(row)==1)
        left = deadline-clock()
        if left <= 0:
            return None
        aux.Params.TimeLimit = left
        aux.optimize()
        if not aux.SolCount:
            return None
        bins = [p for p,v in zip(patterns,aux.X) if v>.5]
    if (len(bins)*3!=len(weights) or
            sorted(i for p in bins for i in p)!=list(range(len(weights))) or
            any(sum(weights[i] for i in p)!=capacity for p in bins)):
        return None
    vector = np.zeros(model.NumVars)
    vector[z[:len(bins)]] = 1
    for j,p in enumerate(bins):
        vector[x[list(p),j]] = 1
    return vector


class Packing:
    def __init__(self,src,core,order,fields):
        self.src=src
        self.core=core
        self.order=order
        self.fields=fields
        self.flow=None
        x,_,z,items,types,_,c,capacity=fields
        self.weights=[0]*len(x)
        for group,(_,w) in zip(items,types):
            for i in group:
                self.weights[i]=int(w)
        self.volume=(sum(self.weights)+capacity-1)//capacity
        self.floor=packing_lower(self.weights,capacity)
        self.fee=int(c[z[0]])
        # Conservative even if the restricted search abstains or fails.
        self.saturated=(len(x)%3==0 and sum(self.weights)==len(x)//3*capacity)
        self.proof_kind='packing-direct'
        self.reserve=None

    def prepare_reserve(self,deadline):
        """Store a feasible best-fit decreasing packing, never a solver start."""
        self.reserve=None
        x,_,z,_,_,_,c,capacity=self.fields
        if len(x)>512 or self.floor>len(z):
            return
        free=[]
        point=np.zeros(len(c))
        for i in sorted(range(len(x)),key=lambda i:-self.weights[i]):
            if clock()>=deadline:
                return
            w=self.weights[i]
            b=min((j for j,room in enumerate(free) if room>=w),
                  key=free.__getitem__,default=None)
            if b is None:
                b=len(free)
                if b==len(z):
                    return
                free.append(capacity)
            free[b]-=w
            point[x[i,b]]=1
        point[z[:len(free)]]=1
        v=self._checked(point)
        cost=self.fee*len(free)
        if float(c@v)!=cost:
            raise ValueError('invalid reserve cost')
        self.reserve=(float(cost),v)

    def timeout_reserve(self,incumbent,bound):
        """Only for TIME_LIMIT. Do not copy a disputed dual bound."""
        if self.reserve is None:
            return None
        cost,v=self.reserve
        if incumbent is not None and incumbent<=cost:
            return None
        # Already in original order. Do not apply the ordered-bin lift twice.
        A,s,b,c,l,u,_=self.src
        if (v.shape!=c.shape or not np.isin(v,[0,1]).all() or np.any(v<l)
                or np.any(v>u) or float(c@v)!=cost):
            return None
        residual=A@v-b
        if (np.any(residual[s!='>']>0) or np.any(residual[s!='<']<0)):
            return None
        floor=float(self.fee*(self.volume if self.saturated else self.floor))
        if cost<floor:
            return None
        conflict=bound is not None and (not math.isfinite(bound) or bound>cost)
        if conflict or bound is None or self.saturated:
            bound=floor
        return cost,v.copy(),bound,conflict

    def _checked(self,v):
        A,s,b,c,l,u,t=self.src
        if self.order is not None:
            v=self.order.lift(v)
        if v is None or not np.isin(v,[0,1]).all() or np.any(v<l) or np.any(v>u):
            raise ValueError('invalid packing vector')
        r=A@v-b
        if np.any((s!='>')&(r>0)) or np.any((s!='<')&(r<0)):
            raise ValueError('original row violation')
        return v

    def prove(self,model,seconds):
        x,_,z,items,types,_,c,capacity=self.fields
        begin=clock()
        self.reserve=None
        self.proof_kind='packing-direct'
        if self.saturated and self.order is None and seconds>0:
            raw=triple_proof(model,self.weights,capacity,x,z,begin+min(6.,seconds/2))
            if raw is not None:
                v=self._checked(raw)
                value=float(self.fee*self.volume)
                if float(c@v)!=value:
                    raise ValueError('invalid triple cost')
                self.proof_kind='packing-triples'
                return v,value
        if clock()>=begin+seconds:
            return None
        candidate=certificate(self.core,x,z,items,types,capacity,begin+seconds)
        if candidate is None:
            self.prepare_reserve(begin+seconds)
            return None
        v,value=candidate
        v=self._checked(v)
        if value!=self.fee*self.floor or float(c@v)!=value:
            raise ValueError('invalid packing lower bound')
        if self.saturated and value!=self.fee*self.volume:
            # The conservative policy withholds a claim above volume.
            self.reserve=(value,v)
            return None
        return v,value

    def compact(self,env):
        _,_,_,items,types,setup,c,capacity=self.fields
        if too_many_visits(items,types,setup,[0],capacity):
            raise ValueError('packing transition budget')
        if too_many_arcs(items,types,capacity,len(c)):
            raise ValueError('packing arc budget')
        self.flow=plain(*self.core)
        if self.flow is None:
            raise ValueError('packing diagram refused')
        w=gp.Model(env=env)
        try:
            ArcModel.apply(w,None,self.flow)
            return w
        except BaseException:
            w.dispose()
            raise

    def recover(self,model,small):
        x=ArcModel.restore(np.asarray(small.X),self.flow,None,model.NumVars)
        if x is None:
            raise ValueError('failed flow decomposition')
        return self._checked(x)

    def verify_optimum(self,value):
        if self.saturated and value!=self.fee*self.volume:
            raise ValueError('independent volume proof missing')


def recognize(m):
    if (m.NumIntVars!=m.NumVars or m.ModelSense!=1 or m.ObjCon!=0
            or m.NumVars+m.NumConstrs>300000 or m.DNumNZs>2000000):
        return None
    original=matrix(m)
    if original is None:
        return None
    core=original
    order=None
    captured=[]
    def collect(*fields):
        captured.append(fields)
    plain(*core,builder=collect)
    if not captured:
        order=ordered(*original)
        if order is None:
            return None
        A,s,b,c,l,u,t=original
        keep=np.ones(len(b),dtype=bool)
        keep[list(order.drop)]=False
        core=(A[keep],s[keep],b[keep],c,l,np.ones_like(u),t)
        plain(*core,builder=collect)
    if len(captured)!=1 or any(w>captured[0][-1] for _,w in captured[0][4]):
        return None
    return Packing(original,core,order,captured[0])
