"""Small finite tests of confluent width profiles, collision powers and signs."""
from math import factorial
from mpmath import mp
from itertools import permutations
import random

mp.dps = 90
rand = random.Random(789832)


def scalar_matrix(r, t):
    """All 2r+1 nodes confluent for j=0.  Taylor columns in u=e^(-2 pi theta)."""
    L = 32
    u = mp.exp(-2*mp.pi*t)
    def row(i,x):
        lam=L+i
        y=-mp.log(x)/(2*mp.pi)
        a=mp.pi*lam*y
        # K_2 is positive. Factor out row and column sizes as in the proof.
        # f(a)^2=4*a^2*exp(-2*a)/(1-exp(-2*a))^2
        return x**i*(mp.coth(a)-1/a)/(1-x**lam)**2
    H=mp.matrix([mp.taylor(lambda x: row(i,x),u,2*r) for i in range(2*r+1)])
    assert mp.det(H)>0
    return mp.det(H)


def features(z, gram):
    def b(v,w):
        return sum(v[i]*w[k]*gram[i][k] for i in range(2) for k in range(2))
    x=[1,2,3,0]
    y=z+[[-(z[0][k]+2*z[1][k])//3 for k in range(2)]]
    y+=[[-sum(a[k] for a in y) for k in range(2)]]
    costs={}
    for p in permutations(range(3)):
        path=(3,)+p
        diffs=tuple(sorted(abs(x[path[i]]-x[path[(i+1)%4]]) for i in range(4)))
        c=sum((x[path[k]]-x[path[i]])*b(y[path[k]],y[path[i]])
              for k in range(4) for i in range(k))
        sign=(-1)**sum(x[path[i]]<x[path[(i+1)%4]] for i in range(4))
        costs[diffs]=costs.get(diffs,0)+sign*c*c
    return costs


def tensor_width_test():
    # Six independent mixed quadratic forms in three symmetric entries.
    # Use values on the degree-2 integer simplex in the affine B11=1 chart.
    matrices=[[[1,j],[j,k]] for j in range(3) for k in range(3-j)]
    z=[[[3*rand.randrange(-4,5) for i in range(2)] for a in range(2)] for b in range(6)]
    L=40
    t0=mp.mpf(".65")
    u0=mp.exp(-2*mp.pi*t0)
    costs=[[features(v,B) for B in matrices] for v in z]
    keys=sorted(costs[0][0])
    # The shortest part alone is -2! times the basis, in units of 6^2.
    # Both variation-six patterns must be included.
    lead=mp.matrix([[-mp.mpf(sum(row[d] for d in keys if sum(d)==6))/72
                     for row in rows] for rows in costs])
    assert mp.det(lead)!=0
    def scaled(u,i,d):
        a=-(L+i)*mp.log(u)/2
        v=mp.mpf(1)/72
        for k in d:
            v/=mp.sinh(k*a/3)
        v*=a**4*(4-sum((k*a/3)*mp.coth(k*a/3) for k in d))
        return v/((2*a)**5*u**L)
    H=mp.matrix(24,24)
    for i in range(4):
        jet={d:mp.taylor(lambda u: scaled(u,i,d),u0,3) for d in keys}
        for k in range(4):
            block=mp.matrix([[sum(row[d]*jet[d][k] for d in keys) for row in rows]
                              for rows in costs])
            H[6*i:6*(i+1),6*k:6*(k+1)] = mp.inverse(lead)*block
    det=mp.det(H)
    assert abs(det)>mp.mpf(".1")
    return det


def kernel(x):
    return 2*(x/mp.sinh(x))**2*(x*mp.coth(x)-1)


def collision(m):
    # Roots of T_m(t)=0 and T_m(t)=1/2.  Both lists sorted in reverse order.
    a,b=([mp.cos((mp.pi*i+mp.acos((-1)**i*c))/m) for i in range(m)]
          for c in [0,mp.mpf(".5")])
    for j in range(m):
        assert abs(mp.fsum(x**j for x in a)-mp.fsum(x**j for x in b))<mp.mpf("1e-75")
    def discrepancy(rho):
        return abs(mp.fsum(kernel(1+rho*x) for x in a)
                   -mp.fsum(kernel(1+rho*x) for x in b))
    x=mp.mpf("0.003")
    rate=mp.log(discrepancy(x)/discrepancy(x/2),2)
    assert abs(rate-m)<mp.mpf("0.0005")
    return rate


def sign_thresholds():
    # At fixed width the homothetic subclass gives scalar readings
    # t^q*sgn(t)^s.  Check the failing odd-dimensional first block.
    for r in range(1,9):
        def poly(t):
            return t*t*mp.fprod(t-k for k in range(1,r))
        c=(-1)**(r-1)*mp.mpf("0.000001")
        def near(x):
            y=mp.findroot(lambda t:poly(t)-c,x)
            assert abs(poly(y)-c)<mp.mpf("1e-70")
            return y
        d=mp.sqrt(abs(c)/factorial(r-1))
        lo=near((-2*d,-d/2))
        A=[near((d/2,2*d))]+[near(x) for x in range(1,r)]
        B=[lo]+list(range(1,r))
        assert len(set(A+B))==2*r and lo<0 and min(A)>0
        diff=[mp.fsum(x**j for x in A)-mp.fsum(mp.sign(x)*x**j for x in B)
              for j in range(1,r+2)]
        assert max(map(abs,diff[:-1]))<mp.mpf("1e-64")
        assert abs(diff[-1]-(r+1)*c)<mp.mpf("1e-64")


if __name__=="__main__":
    for r in (1,2,3,4):
        print("order-two confluent determinant",2*r+1,mp.nstr(scalar_matrix(r,mp.mpf(".35")),10))
    print("order-four confluent determinant",24,mp.nstr(tensor_width_test(),10),flush=True)
    for r in (1,2,3,4,8,12,16):
        print("r",r,"observed width exponent",mp.nstr(collision(r),12),flush=True)
    sign_thresholds()
    print("odd sign tests 8")
    print("PASS")
