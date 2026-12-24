"""Independent checks of the cycle, shortest-path and determinant formulas."""
from itertools import permutations, product
from math import factorial
import random
from mpmath import mp
import numpy as np

mp.dps = 76
rand = random.Random(182782)
ZERO = mp.mpf(0)
ONE = mp.mpf(1)


def gram(z, B):
    return [[sum(a*b*B[i][j] for i,a in enumerate(v) for j,b in enumerate(w))
             for w in z] for v in z]


def form(s, positive=False):
    return [[((3+i)*(1 if positive or i%2 == 0 else -1) if i == k
              else int(abs(i-k) == 1)) for i in range(s)] for k in range(s)]


def f(x):
    return x/mp.sinh(x) if x else ONE


def h(x):
    return x/mp.tanh(x) if x else ONE


def det(M):
    # Fraction-free elimination with column pivot search.
    if not M:
        return ONE
    b = mp.matrix(M)
    n, scale, sign = b.rows, ONE, 1
    for i in range(n-1):
        k = max(range(i,n), key=lambda k: abs(b[k,i]))
        if b[k,i] == 0:
            return ZERO
        if i != k:
            for j in range(i,n):
                b[i,j], b[k,j] = b[k,j], b[i,j]
            sign = -sign
        for k in range(i+1,n):
            for j in range(i+1,n):
                b[k,j] = (b[k,j]*b[i,i]-b[k,i]*b[i,j])/scale
        scale = b[i,i]
    return sign*b[n-1,n-1]


def cofactor(a, x, b):
    """Uncompressed R cofactor. Drop node zero (nonzero x[0])."""
    m = len(x)
    ax = [a*t for t in x]
    hh = {u-v:h(u-v) for u in ax for v in ax}
    ff = {u-v:f(u-v) for u in ax for v in ax}
    R = []
    for i in range(1,m):
        row = [-ff[ax[i]-ax[k]]*b[i][k] for k in range(1,m)]
        row[i-1] += sum((hh[ax[i]-ax[k]]-h(ax[i]))*b[i][k] for k in range(m))
        R.append(row)
    return (-1)**m * a*a*det(R)/mp.sinh(ax[0])**2


def cycles(n, s, positive):
    j, m = n-2, n-1
    # Work with integer x and z. Normalize x by m in the evaluations.
    x = list(range(1,m+1))+[0]
    B = form(s, positive)
    z = [[m*rand.randrange(-3,4) for _ in range(s)] for _ in range(j)]
    z.append([-sum(x[i]*z[i][d] for i in range(j))//m for d in range(s)])
    z.append([-sum(v[d] for v in z) for d in range(s)])
    assert all(sum(z[i][a]*x[i] for i in range(n)) == 0 for a in range(s))
    b = gram(z, B)
    a = mp.mpf("1.31")
    sh = {i:mp.sinh(a*i/m) for i in range(-m,m+1)}
    th = {i:h(a*i/m) for i in range(-m,m+1)}
    short_sum, shortest, num, val, derivative = 0, 0, 0, ZERO, ZERO
    for w in permutations(range(m)):
        p = (m,)+w
        d = [x[p[i]]-x[p[(i+1)%n]] for i in range(n)]
        cost = sum((x[p[k]]-x[p[i]])*b[p[i]][p[k]]
                   for k in range(n) for i in range(k))
        running, alternate = 0, 0
        for k in range(n):
            running += b[p[k]][p[k]]+2*sum(b[p[k]][p[i]] for i in range(k))
            alternate += d[k]*running
        assert cost == alternate and running == 0
        tv = sum(abs(u) for u in d)
        assert tv >= 2*m
        if tv == 2*m:
            shortest += 1
            short_sum += (-1)**sum(t<0 for t in d)*cost**j
        if n <= 8:
            wgt = mp.mpf(cost)**j
            for t in d:
                wgt /= sh[t]
            val += wgt
            derivative += wgt*(n-sum(th[t] for t in d))
        num += 1
    assert shortest == 2**j
    leading = -factorial(j)
    for i in range(j):
        leading *= 2*sum((m*min(x[i],x[k])-x[i]*x[k])*b[i][k] for k in range(j))
    assert short_sum*m**j == leading
    if n > 8:
        return num, ZERO, leading
    scale = a**n/(factorial(j)*(2*m)**j)
    def expected(u):
        return cofactor(u, [mp.mpf(v)/m for v in x[:-1]], b)
    ref, dref = expected(a), a*mp.diff(expected, a)
    error = max(abs(scale*val-ref)/(1+abs(ref)),
                abs(scale*derivative-dref)/(1+abs(dref)))
    assert error < mp.mpf("1e-52"), (n, error)
    return num, error, leading


def parity(w):
    return (-1)**sum(w[i]>w[k] for i in range(len(w)) for k in range(i+1,len(w)))


def channel(s,q):
    B = form(s)
    basis = [[int(i==j) for i in range(s)] for j in range(s)]
    a = mp.mpf("0.4173")
    m = s+q+1
    xx = [-1,1]+[0]*(m-2)
    def raw(w,Y):
        return cofactor(a, xx, gram([w,w]+Y,B))
    A = f(2*a)*f(a)**2
    D = 2*(h(a)-1)
    if q:
        w = [i+1 for i in range(s)]
        b = gram([w],B)[0][0]
        assert b != 0
        Y = basis+[w]*(q-1)
        value = ZERO
        for signs in product([-1,1],repeat=m-2):
            arg = [[v*t for v in row] for t,row in zip(signs,Y)]
            value += (-1)**sum(t<0 for t in signs[s:])*raw(w,arg)
        value /= 2**(m-2)
        target = (-1)**(q+1)*A*D**q*det(B)*b**q/2
    else:
        # Central differences are exact on the projected quadratics.
        # Project each y to even degree: each entry occurs at least once.
        value = ZERO
        for p in permutations(range(s)):
            for steps in product([-1,1], repeat=s):
                V = [[int(i==j)+steps[i]*int(p[i]==j) for j in range(s)]
                     for i in range(s)]
                v = ZERO
                for signs in product([-1,1],repeat=s-1):
                    Y = [[t*a0 for a0 in row] for t,row in zip(signs,V[1:])]
                    v += raw(V[0],Y)
                value += v*parity(p)*(-1)**sum(t<0 for t in steps)
        value /= -(2**(2*s-1))*factorial(s+1)
        target = (2*A+(s-1)*f(a)**4)*det(B)/(s+1)
    rel = abs(value-target)/(1+abs(target))
    assert rel < mp.mpf("1e-57"), (s, q, value, target)
    return rel


def rank_mod_prime(a, p):
    h, w = a.shape
    r = 0
    for i in range(w):
        nz = np.flatnonzero(a[r:,i])
        if not nz.size:
            continue
        pivot = r+nz[0]
        a[[r,pivot]] = a[[pivot,r]]
        a[r] = a[r]*pow(int(a[r,i]),-1,p)%p
        a[r+1:] = (a[r+1:]-a[r+1:,i,None]*a[r])%p
        r += 1
    return r


def check_span(s, j):
    prime = 1000003
    count = s*(s+1)//2
    d = factorial(count+j-1)//(factorial(j)*factorial(count-1))
    rng = np.random.default_rng(6013+s*831+j)
    z = rng.integers(0,2*j+1,(d+24,j,s))
    # Normalize B_11=1 and use the integer simplex through total degree j
    # in the remaining coordinates, avoiding proportional evaluation columns.
    def simplex(degree,n):
        if not n:
            yield ()
        else:
            for k in range(degree+1):
                for rest in simplex(degree-k,n-1):
                    yield (k,)+rest
    points = np.array([(1,)+v for v in simplex(j,count-1)],dtype=np.int64)
    assert points.shape == (d,count)
    B = np.zeros((d,s,s),dtype=np.int64)
    a0,b0 = np.triu_indices(s)
    B[:,a0,b0] = points
    B[:,b0,a0] = points
    x = np.arange(1, j+1)
    G = (j+1)*np.minimum.outer(x,x)-np.outer(x,x)
    v = G@z
    a = np.ones((z.shape[0],d),dtype=np.int64)
    for i in range(j):
        fac = np.einsum("ka,lab,kb->kl",z[:,i,:],B,v[:,i,:])
        a = a*(fac%prime)%prime
    rank = rank_mod_prime(a,prime)
    assert rank == d, (s,j,rank,d)
    return rank


if __name__ == "__main__":
    data = [cycles(n,s,p) for s,p in [(2,True),(3,False)] for n in range(2,10)]
    print("cyclic orders",sum(d[0] for d in data),"nonzero leading",sum(d[2]!=0 for d in data),
          "of",len(data),"max rel",mp.nstr(max(d[1] for d in data),5),flush=True)
    ch = [channel(s,q) for s in range(1,5) for q in range(5)]
    print("coalesced determinant tests",len(ch),"max rel",mp.nstr(max(ch),5),flush=True)
    for s,top in [(2,18),(3,5),(4,3)]:
        ranks = [check_span(s,j) for j in range(1,top+1)]
        print("s",s,"ranks",ranks,flush=True)
    print("PASS")
