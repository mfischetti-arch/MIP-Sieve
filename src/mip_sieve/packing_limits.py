"""Packing size screens adapted from preflight124 and arc_count140."""
import numpy as np


def too_many_visits(items,types,setup,fees,capacity,limit=400000):
    """True only if R115 would exceed its transition budget. No feasibility decision."""
    if not 0<capacity<=65536 or not 1<=len(types)<=256:
        return False
    order=sorted(range(len(types)),key=lambda h:(-int(setup[types[h][0]]),
        -fees[types[h][0]],types[h][0],-types[h][1]))
    mask=(1<<(capacity+1))-1
    inactive,active=1,0
    visits=0
    for i,h in enumerate(order):
        g,w=types[h]
        visits+=inactive.bit_count()+active.bit_count()
        if visits>limit:
            return True
        # Charge a setup once, on the first positive amount. Count overlapping
        # successors separately until all outgoing transitions have been counted.
        used=active
        first=(inactive << min(int(setup[g]),capacity+1))&mask
        more=active
        for _ in range(min(len(items[h]),capacity//int(w))):
            first=(first<<int(w))&mask
            more=(more<<int(w))&mask
            if not (first or more):
                break
            visits+=first.bit_count()+more.bit_count()
            if visits>limit:
                return True
            used|=first|more
        if i+1<len(order) and types[order[i+1]][0]==g:
            active=used
        else:
            inactive|=used
            active=0
    return False

# Exact arc count for the single-class, zero-setup convention.


def _advance(bits,w,count,mask):
    more=bits
    for _ in range(count):
        more=(more<<w)&mask
        if not more:
            break
        bits|=more
    return bits


def _ones(bits,width):
    data=bits.to_bytes((width+7)//8,"little")
    return np.flatnonzero(np.unpackbits(np.frombuffer(data,dtype=np.uint8),
                                        bitorder="little",count=width))


def arcs(weights,capacity,*,limit=60000):
    """Return exact count, or a partial count already above limit. None abstains.

    weights is an iterable of distinct (positive weight, multiplicity) pairs.
    No setup costs, one dummy class. Count before R120 strips first-use flags.
    """
    a=sorted(weights,reverse=True)
    if not 0<capacity<=65536 or not 1<=len(a)<=256 or any(
            not 0<w<=capacity or q<1 for w,q in a):
        return None
    mask=(1<<(capacity+1))-1
    suffix=[1]*(len(a)+1)
    for i in reversed(range(len(a))):
        w,q=a[i]
        suffix[i]=_advance(suffix[i+1],w,q,mask)
    prefix=1
    total=0
    for i,(w,q) in enumerate(a):
        # Empty prefix is an independent state. Its all-zero completion is
        # forbidden. At the final level it therefore lacks the skip arc.
        total+=int(i+1<len(a))+min(q,capacity//w)
        # For nonempty prefixes free<w is a contracted skip. Otherwise
        # different suffix languages are separated by reachable suffix sums.
        occupied=_ones((prefix^1)&((1<<(capacity-w+1))-1),capacity+1)
        if len(occupied):
            free=capacity-occupied[::-1]
            sizes=_ones(suffix[i],capacity+1)
            classes=np.searchsorted(sizes,free,side="right")
            starts=np.r_[True,classes[1:]!=classes[:-1]]
            total+=int((1+np.minimum(q,free[starts]//w)).sum())
        if total>limit:
            return total
        prefix=_advance(prefix,w,q,mask)
    return total


def too_many_arcs(items,types,capacity,ncols):
    cap=min(60000,max(512,4*ncols))
    result=arcs([(int(w),len(group)) for group,(_,w) in zip(items,types)],
                int(capacity),limit=cap)
    return result is not None and result>cap
