"""Repeated cardinality rows. Standalone application module.

The hashing, exact group check and round-robin reconstruction follow the
validated R90 component. Only the exact check authorizes a change.
"""
from collections import defaultdict
from dataclasses import dataclass
from operator import index

import numpy as np


def _mix(x):
    """SplitMix64 finalizer on a disposable uint64 vector. Wrap is intentional."""
    x ^= x >> 30
    x *= np.uint64(0xbf58476d1ce4e5b9)
    x ^= x >> 27
    x *= np.uint64(0x94d049bb133111eb)
    x ^= x >> 31
    return x


def _duplicates(keys):
    order = np.argsort(keys)
    sorted_keys = keys[order]
    equal = sorted_keys[1:]==sorted_keys[:-1]
    keep = np.zeros(len(keys),dtype=bool)
    keep[order[1:][equal]] = True
    keep[order[:-1][equal]] = True
    return keep


def candidates(A,sense,rhs,c,lb,ub,types):
    """Return increasing original row indices (np.intp). False positives allowed."""
    sense,rhs = np.asarray(sense),np.asarray(rhs)
    possible = (sense=="=") & (rhs>=1)
    empty = np.empty(0,dtype=np.intp)
    if np.count_nonzero(possible)<2:
        return empty
    if not A.has_canonical_format or np.any(A.data==0):
        A = A.copy()
        A.sum_duplicates()
        A.eliminate_zeros()
    width = np.diff(A.indptr)
    rows = np.flatnonzero(possible & (width>=2) & (rhs<=width-1) & (rhs==np.rint(rhs)))
    if len(rows)<2:
        return empty
    key = (width[rows].astype(np.uint64)<<32) | rhs[rows].astype(np.uint64)
    keep = _duplicates(key)
    rows,key = rows[keep],key[keep]
    if not len(rows):
        return empty

    lb,ub,types = map(np.asarray,(lb,ub,types))
    free = ((types=="B") | (types=="I")) & (lb==0) & (ub==1)
    # Offsets in the concatenation of only the remaining candidate rows.
    lengths = width[rows]
    starts = np.cumsum(lengths,dtype=np.intp)-lengths
    pos = np.repeat(A.indptr[rows]-starts,lengths)
    pos += np.arange(len(pos),dtype=np.intp)
    cols = A.indices[pos]
    good = np.logical_and.reduceat(free[cols] & (A.data[pos]==1),starts)
    if not good.all():
        good &= _keep_good_pairs(key,good)
        if not good.any():
            return empty
        cols = cols[np.repeat(good,lengths)]
        rows,key,lengths = rows[good],key[good],lengths[good]
        starts = np.cumsum(lengths,dtype=np.intp)-lengths

    # Summing h(row,coefficient) allows removing exactly one incidence.
    # Restrict the scatter to columns participating in at least one candidate.
    useful = np.zeros(A.shape[1],dtype=bool)
    useful[cols] = True
    mask = useful[A.indices]
    label = np.arange(1,A.shape[0]+1,dtype=np.uint64)
    label *= np.uint64(0x9e3779b97f4a7c15)
    contributions = np.repeat(label,width)[mask]
    contributions ^= np.asarray(A.data[mask],dtype=np.float64).view(np.uint64)
    cost = np.array(c,dtype=np.float64,copy=True)
    cost[cost==0] = 0.  # Normalize -0.0 to +0.0.
    hashes = _mix(cost.view(np.uint64))
    np.add.at(hashes,A.indices[mask],_mix(contributions))
    own = _mix(label[rows] ^ np.uint64(0x3ff0000000000000))
    options = hashes[cols]-np.repeat(own,lengths)
    # Mix *after* removing the row. Otherwise the aggregate would ignore
    # which coefficients and costs belong together in one option.
    signatures = np.add.reduceat(_mix(options),starts,dtype=np.uint64)
    return rows[_duplicates(signatures ^ _mix(key))]


def _keep_good_pairs(key,good):
    active = np.flatnonzero(good)
    keep = np.zeros(len(key),dtype=bool)
    keep[active] = _duplicates(key[active])
    return keep

_MAX=int(np.iinfo(np.int64).max)


def _natural(value):
    if isinstance(value,(bool,np.bool_)):
        raise TypeError
    if isinstance(value,(float,np.floating)):
        if not np.isfinite(value) or value!=np.trunc(value):
            raise ValueError
        x=int(value)
    else:
        x=index(value)
    if x<0:
        raise ValueError
    return x


def recover(counts,multiplicity,k,d):
    """Return int64 local counts of shape (k,len(counts)), else None.

    Accept integer scalars and exactly integral finite floats. Check solver
    tolerances before calling. Invalid inputs and unrepresentable int64
    entries are rejected. Zero rows require all totals to vanish. Runtime
    is proportional to the output size plus the number of options.
    """
    try:
        k,d=_natural(k),_natural(d)
        if any(isinstance(v,(str,bytes)) or getattr(v,"ndim",1)!=1
               for v in (counts,multiplicity)):
            return None
        c=tuple(map(_natural,counts))
        m=tuple(map(_natural,multiplicity))
    except (ValueError,TypeError,OverflowError):
        return None
    # Python integers avoid overflow even when k*m[j] or sum(c) exceeds int64.
    if (len(c)!=len(m) or sum(c)!=k*d
            or any(t>k*min(_MAX,u) for t,u in zip(c,m))):
        return None
    try:
        out=np.empty((k,len(c)),dtype=np.int64)
    except (OverflowError,ValueError,MemoryError):
        return None
    if not k:
        return out
    cursor=0
    for j,total in enumerate(c):
        whole,extra=divmod(total,k)
        out[:,j]=whole
        if extra:
            end=cursor+extra
            out[cursor:min(k,end),j]=whole+1
            if end>k:
                out[:end-k,j]=whole+1
            cursor=end%k
    return out

@dataclass
class Block:
    rows:tuple
    d:int
    options:tuple
    caps:tuple

    def representatives(self):
        return [col[0][0] for col in self.options]

    def removed(self):
        for col in self.options:
            for i,chunk in enumerate(col):
                yield from chunk[int(i==0):]


def find(A,sense,rhs,c,lb,ub,types):
    if not A.has_canonical_format or not np.isfinite(A.data).all() or np.any(A.data==0):
        return []
    ids=candidates(A,sense,rhs,c,lb,ub,types)
    if len(ids)<2:
        return []
    B=A.tocsc()
    B.sort_indices()
    classes=defaultdict(list)
    by={}
    count=0
    nonneg=(lb>=0)
    unit=((sense=="<") | (sense=="=")) & (rhs==1)
    bad=(A.data<=0)| ~nonneg[A.indices]
    unit[np.searchsorted(A.indptr[1:],np.flatnonzero(bad),side="right")]=False
    if np.diff(A.indptr)[ids].sum()>200000:
        return []
    for i in ids.tolist():
        start,stop=A.indptr[i:i+2]
        js=A.indices[start:stop]
        if (sense[i]!="=" or not 1<=rhs[i]<len(js) or rhs[i]!=int(rhs[i])
            or not np.all(A.data[start:stop]==1) or not np.isin(types[js],["B","I"]).all()
            or np.any(lb[js]!=0) or np.any(ub[js]!=1)):
            continue
        count+=int(np.sum(B.indptr[js+1]-B.indptr[js]))
        if count>3000000:
            return []
        mapping=defaultdict(list)
        for j in js.tolist():
            t=slice(B.indptr[j],B.indptr[j+1])
            if t.stop-t.start>64:
                # A pair of exact compact byte strings instead of a Python
                # tuple and two Python scalars for each dense incidence.
                r,a=B.indices[t],B.data[t]
                use=r!=i
                key=(float(c[j]),(),r[use].tobytes(),a[use].tobytes(),
                     bool(np.any(unit[r]&use&(a>=1))))
            else:
                key=(float(c[j]),tuple((int(r),float(a)) for r,a in zip(B.indices[t],B.data[t]) if r!=i))
            mapping[key].append(j)
        signature=(int(rhs[i]),tuple(sorted((k,len(v)) for k,v in mapping.items())))
        classes[signature].append(i)
        by[i]=mapping
    if not classes:
        return []
    def cap_one(key):
        if len(key)>2:
            return key[-1]
        return any(unit[r] and a>=1 for r,a in key[1])
    plans=[]
    taken=set()
    for (d,signature),rows in sorted(classes.items(),key=lambda z:(-len(z[1]),z[1][0])):
        if len(rows)<2:
            continue
        total=sum(v for key,v in signature)*len(rows)
        opts=tuple(tuple(tuple(by[i][key]) for i in rows) for key,v in signature)
        cols={j for col in opts for chunk in col for j in chunk}
        if len(cols)!=total or cols & taken:
            continue
        caps=tuple(1 if cap_one(key) else len(rows)*v for key,v in signature)
        plans.append(Block(tuple(rows),d,opts,caps))
        taken.update(cols)
    return plans


def apply(w,plans):
    """Apply plans only to a fresh copy of the exact model used to find them."""
    cs=w.getConstrs()
    vs=w.getVars()
    drop=set()
    for block in plans:
        for j,cap in zip(block.representatives(),block.caps):
            if cap>1:
                vs[j].VType="I"
                vs[j].UB=cap
        cs[block.rows[0]].RHS=len(block.rows)*block.d
        w.remove([cs[i] for i in block.rows[1:]])
        drop.update(block.removed())
    w.remove([vs[j] for j in sorted(drop)])
    w.update()
    saved=np.array([j for j in range(len(vs)) if j not in drop],dtype=np.intp)
    if w.NumVars!=len(saved) or any(vs[j].index!=i for i,j in enumerate(saved)):
        raise ValueError('column index mismatch')
    for block in plans:
        if any(vs[j].UB!=cap for j,cap in zip(block.representatives(),block.caps)):
            raise ValueError('count bound mismatch')
    return saved


def restore(x,plans,saved,n):
    if len(x)!=len(saved) or not np.isfinite(x).all():
        return None
    y=np.zeros(n,dtype=float)
    y[saved]=x
    for b in plans:
        x0=y[b.representatives()]
        vals=np.rint(x0)
        if np.max(abs(x0-vals))>1.001e-5 or np.any(vals<0) or np.any(vals>b.caps):
            return None
        allocation=recover(vals,[len(col[0]) for col in b.options],len(b.rows),b.d)
        if allocation is None:
            return None
        for j,col in enumerate(b.options):
            for i,chunk in enumerate(col):
                for h,u in enumerate(chunk):
                    y[u]=int(h<allocation[i,j])
    return y


def data(m):
    return (m.getA().tocsr(),)+tuple(np.asarray(m.getAttr(k))
        for k in ('Sense','RHS','Obj','LB','UB','VType'))


class Counts:
    def __init__(self,model,original,first):
        self.model=model
        self.original=original
        self.first=first
        self.stack=[]

    def compact(self,env):
        self.stack=[]
        w=self.model.copy()
        try:
            plans=self.first
            for depth in range(4):
                if not plans:
                    break
                n=w.NumVars
                saved=apply(w,plans)
                self.stack.append((plans,saved,n))
                if depth<3:
                    plans=find(*data(w))
            return w
        except BaseException:
            w.dispose()
            raise

    def recover(self,model,small):
        if model is not self.model or not self.stack:
            raise ValueError('no matching count reduction')
        x=np.asarray(small.getAttr('X'))
        for plans,saved,n in reversed(self.stack):
            x=restore(x,plans,saved,n)
            if x is None:
                raise ValueError('rejected integer counts')
        A,s,rhs,c,lb,ub,types=self.original
        integer=types!='C'
        if np.any(np.abs(x[integer]-np.rint(x[integer]))>model.Params.IntFeasTol):
            raise ValueError('nonintegral original solution')
        x[integer]=np.rint(x[integer])
        tol=model.Params.FeasibilityTol
        residual=A@x-rhs
        if (not np.isfinite(x).all() or not np.isfinite(residual).all()
                or np.any(x<lb-tol) or np.any(x>ub+tol)
                or np.any((s!='>')&(residual>tol))
                or np.any((s!='<')&(residual< -tol))):
            raise ValueError('infeasible original solution')
        value=float(c@x+model.ObjCon)
        if abs(value-small.ObjVal)>1e-6*max(1.,abs(value)):
            raise ValueError('count recovery changed cost')
        return x


def recognize(m):
    """Refuse unsupported constraints and semantics before matrix extraction."""
    if (m.NumQConstrs or m.NumQNZs or m.NumSOS or m.NumGenConstrs or m.NumPWLObjVars
            or m.NumScenarios or m.IsMultiObj or m.NumObj!=1 or m.ModelSense!=1
            or m.NumConstrs<2 or m.NumIntVars<4 or m.DNumNZs>3000000
            or max(m.NumVars,m.NumConstrs)>500000 or any(m.getAttr('Lazy'))):
        return None
    args=data(m)
    if not np.isin(args[-1],['B','I','C']).all() or not np.isfinite(args[3]).all():
        return None
    plans=find(*args)
    return Counts(m,args,plans) if plans else None
