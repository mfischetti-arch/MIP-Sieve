"""CBF subset and discrete SOC projection. No filename-based detection."""
from collections import defaultdict, Counter
from fractions import Fraction as F
from math import isqrt
import gzip

def require(test):
    if not test:
        raise ValueError('unsupported structure')

class Input:
    def __init__(self,raw):
        it=iter(l.strip() for l in gzip.decompress(raw).decode().splitlines()
                if l.strip() and not l.strip().startswith('#'))
        def read(tag):
            require(next(it)==tag)
            return next(it)
        require(read('VER')=='2' and read('OBJSENSE')=='MIN')
        n,k=map(int,read('VAR').split())
        require(k==1 and next(it).split()==['F',str(n)])
        self.n=n
        self.I={int(next(it)) for _ in range(int(read('INT')))}
        m,k=map(int,read('CON').split())
        self.dom=[]
        self.q=[]
        for _ in range(k):
            t,d=next(it).split()
            if t=='Q':
                require(d=='3')
                self.q.append(len(self.dom))
            else:
                require(t in ('L+','L=','L-'))
            self.dom.extend([t]*int(d))
        require(len(self.dom)==m)
        self.obj=defaultdict(F)
        self.A=[defaultdict(F) for _ in range(m)]
        self.b=[F(0)]*m
        for _ in range(int(read('OBJACOORD'))):
            j,c=next(it).split()
            self.obj[int(j)]+=F(c)
        for _ in range(int(read('ACOORD'))):
            i,j,c=next(it).split()
            self.A[int(i)][int(j)]+=F(c)
        for _ in range(int(read('BCOORD'))):
            i,c=next(it).split()
            self.b[int(i)]+=F(c)
        require(next(it,None) is None)
        require(all(0<=j<n for j in self.I|set(self.obj)))
        require(all(0<=j<n for row in self.A for j in row))

    def verify(self,z):
        require(len(z)==self.n and all(int(z[j])==z[j] for j in self.I))
        v=[b+sum(c*z[j] for j,c in row.items()) for row,b in zip(self.A,self.b)]
        for t,val in zip(self.dom,v):
            if t=='L=': require(val==0)
            if t=='L+': require(val>=0)
            if t=='L-': require(val<=0)
        for i in self.q:
            require(v[i]>=0 and v[i]**2>=v[i+1]**2+v[i+2]**2)
        return sum(c*z[j] for j,c in self.obj.items())

class Plan:
    def __init__(self,m):
        self.m=m
        A,b,d=m.A,m.b,m.dom
        C=defaultdict(set)
        for h,row in enumerate(A):
            for j in row:C[j].add(h)
        def menu(j):
            eq=[h for h in C[j] if d[h]=='L=' and len(A[h])>1]
            require(len(eq)==1)
            h=eq[0]
            opts=set(A[h])-{j}
            require(opts<=m.I and b[h]==-1 and A[h][j]==1)
            require(any(set(A[r])==opts and b[r]==1 and d[r]=='L+' and
                        set(A[r].values())=={-1} for r in C[min(opts)]))
            values={}
            for k in sorted(opts):
                require(any(len(A[r])==1 and A[r][k]==1 and d[r]=='L+' and b[r]==0 for r in C[k]))
                t=1-A[h][k]
                require(t>1 and isqrt(int(t))**2==t)
                values[k]=isqrt(int(t))-1
            return values
        self.groups=defaultdict(list)
        self.drop=set()
        self.menus={}
        require(m.q)
        for i in m.q:
            require(not any(b[i:i+3]) and sorted(A[i].values())==[1,1])
            require(set(A[i])==set(A[i+1]) and sorted(A[i+1].values())==[-1,1])
            require(list(A[i+2].values())==[2])
            x=next(iter(A[i+2]))
            require(x not in m.I and x not in m.obj and len(C[x])==2)
            h=next(iter(C[x]-{i+2}))
            require(d[h]=='L+' and A[h][x]==1)
            u,v=A[i]
            for j in (u,v):
                if j not in self.menus:self.menus[j]=menu(j)
            self.groups[h].append((u,v,x))
            self.drop.add(x)
        self.rhs={}
        for h,triples in self.groups.items():
            r=Counter(A[h])
            for u,v,x in triples:
                r[x]-=1
                r.update(self.menus[u])
                r.update(self.menus[v])
            require(not any(r.values()))
            self.rhs[h]=-b[h]-len(triples)
            require(self.rhs[h]>0)
        require(sum(len(self.menus[u])*len(self.menus[v]) for g in self.groups.values()
                    for u,v,x in g)<=100000)

    def linear(self):
        # Sparse row, sense, rhs. New nonnegative continuous cells start at n.
        m=self.m
        for h,t in enumerate(m.dom):
            if t!='Q' and h not in self.groups:
                yield m.A[h],t,-m.b[h]
        k=m.n
        for h,triples in self.groups.items():
            demand=self.rhs[h]
            cover={}
            for u,v,x in triples:
                left={i:{i:-1} for i in self.menus[u]}
                right={j:{j:-1} for j in self.menus[v]}
                for i,a in self.menus[u].items():
                    for j,b in self.menus[v].items():
                        cover[k]=min(demand,a*b)
                        left[i][k]=right[j][k]=1
                        k+=1
                for row in (*left.values(),*right.values()):
                    yield row,'L-',0
            yield cover,'L+',demand

    def lift(self,point):
        z=[F(0)]*self.m.n
        for j in self.m.I:
            require(abs(point[j]-round(point[j]))<=1e-6)
            z[j]=F(round(point[j]))
        for j,menu in self.menus.items():
            z[j]=(1+sum(a*z[k] for k,a in menu.items()))**2
        for triples in self.groups.values():
            for u,v,x in triples:z[x]=F(isqrt(int(z[u]*z[v])))
        # Recover remaining private affine variables exactly if triangular.
        unknown=set(range(self.m.n))-self.drop-self.m.I-set(self.menus)
        for h,t in enumerate(self.m.dom):
            if t!='L=':continue
            row=self.m.A[h]
            keys=unknown.intersection(row)
            if len(keys)==1:
                j=keys.pop()
                z[j]=(-self.m.b[h]-sum(c*z[k] for k,c in row.items() if k!=j))/row[j]
                unknown.remove(j)
        require(not unknown)
        self.m.verify(z)
        return z
