"""Quadrature and cancellation checks from the physical side of the formulas."""
from collections import defaultdict
from math import comb
import numpy as np
from scipy.special import roots_legendre, expit, j0
import scipy


def f2(x):
    a = np.abs(x)
    t = np.divide(2*a*np.exp(-a), -np.expm1(-2*a),
                  out=np.ones_like(a), where=(a>0))
    return t*t


def K2(t):
    a = np.pi*t
    return 2*f2(a)*(a/np.tanh(a)-1)


def cutoff(x):
    v = np.zeros_like(x)
    v[x<=1]=1
    where = (x>1)&(x<2)
    a=x[where]
    v[where] = expit(1/(a-1)-1/(2-a))
    return v


def circle(R, N):
    """Integrate the thermal derivative before taking any angular limit."""
    theta = 0.29
    lam = 1.30
    u, w = roots_legendre(N)
    slope = np.sin(np.pi/4*(1+u))
    radial, weights = roots_legendre(max(180,4*R))
    r = (radial+1)*R
    # Unit circle. Integrate normal direction explicitly, polar Q via J0.
    vals = f2(r[:,None]*slope[None,:]/(2*theta))
    M = np.pi*theta*np.sum(vals*w,axis=1)
    predicted = 2*K2(lam*theta)
    obs = lam**3*R*np.sum(weights*r*M*cutoff(r/R)*j0(lam*r))
    return float(obs), float(predicted), float(abs(obs-predicted))


def cubic(alpha, t, step):
    """Use the six-ray link before any transform.  One-dimensional tangent."""
    y = np.arange(-36,36+step/2,step)
    u = np.arange(-80,80+step/2,step)
    p1,p2=np.meshgrid(u,u,indexing="ij")
    v = np.stack([p1,p1+p2,p2,-p1,-p1-p2,-p2])
    coeff = np.array([1,(1-alpha)**2,alpha**2]*2)[:,None,None]/2
    phase = np.cos(t*(alpha*p1+p2))
    # Z=(1,-alpha), x=(alpha,1,0). The link has constant, singles and edges.
    ans = 0.
    for yy in y:
        l = expit(-yy)*expit(yy)
        h = expit(v-yy)
        dl = h*(1-h)
        other = 1-np.roll(h,1,axis=0)-np.roll(h,-1,axis=0)
        ans += yy*l*np.sum(np.sum(dl*other*coeff,axis=0)*phase)
    ans *= t*t*step**3
    a=np.pi*t
    z=a*np.array([alpha,1-alpha,1])
    E=-a**3*alpha*(1-alpha)/np.prod(np.sinh(z))
    K=E*(3-np.sum(z/np.tanh(z)))
    return float(ans),float(K),float(abs(ans-K))


def halfwalks(top):
    # For a ray, list all unit sign steps from infinity towards zero by
    # final level, last nonzero sign and number of interior sign changes.
    tables = [{(0,0,0):1}]
    for n in range(1,top+1):
        new = defaultdict(int)
        for (level,last,changes),count in tables[-1].items():
            for s in (-1,1):
                v = level+s
                c = changes + int(v*last<0)
                new[(v,(-1 if v<0 else 1) if v else last,c)] += count
        assert sum(new.values()) == 2**n
        tables.append(new)
    return tables


def check_signs(r):
    # Verify the extremal jump constraints, not the moments themselves.
    tabs = halfwalks(2*r)
    cases = exceptions = 0
    for n in range(1,2*r+1):
        for left in range(n+1):
            for (v,l,a),c in tabs[left].items():
                for (w,k,b),d in tabs[n-left].items():
                    # v and w are unsigned-side sums of the supplied signs.
                    # t^(q-1)*F near the negative side has sign (-1)^q*l.
                    for q in (1,2):
                        cases += c*d
                        if a+b+int(((-1)**q)*l*k<0) < r:
                            continue
                        assert n==2*r and abs(v)==1 and w==(-1)**(q+1)*v
                        exceptions += c*d
    assert cases == 2*sum((n+1)*2**n for n in range(1,2*r+1))
    return cases,exceptions


def difference_test():
    # Exact discrete moments on a translated integer cloud.  Lower polynomial
    # terms and arbitrary translations must disappear from the top readout.
    tests = 0
    for j in range(1,19):
        for offset in (-5,0,3):
            for degree in range(2*j+1):
                v = sum((-1)**i*comb(2*j,i)*(offset+3*(i-j))**degree
                        for i in range(2*j+1))
                target = 0
                if degree==2*j:
                    from math import factorial
                    target = factorial(degree)*3**degree
                assert v == target
                tests += 1
    return tests


if __name__=="__main__":
    print("numpy",np.__version__,"scipy",scipy.__version__,flush=True)
    print("circle [R, integral, two-sheet prediction, abs error]")
    for R in [4,8,16,32,64,128,256]:
        z=circle(R,320)
        print(R,*z,flush=True)
    assert z[-1]<1e-6
    for step in [1.,0.5]:
        obs=cubic(0.37,0.71,step)
        print("cubic link",step,*obs,flush=True)
    assert obs[-1]<1e-7
    probes=difference_test()
    print("finite differences",probes,flush=True)
    print("step constraints at r=16 [cases, possible extrema]",*check_signs(16))
    print("PASS")
