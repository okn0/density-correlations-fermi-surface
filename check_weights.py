"""Exact trace tests for both thresholds and exhaustive checks of the zero count.
Python 3 and SymPy.  No input files or network access.
"""
from fractions import Fraction
from itertools import combinations
from math import cos, pi
from sympy import Poly, QQ, Rational, symbols

x = symbols("x")


def poly(expr):
    return Poly(expr, x, domain=QQ)


def product(nodes):
    p = poly(1)
    for a in nodes:
        p *= poly(x-a)
    return p


def traces(F, p, degree):
    # Trace of multiplication by x^q/p in Q[x]/F.  No numerical roots.
    d = F.degree()
    a = [Fraction(v) for v in F.monic().all_coeffs()][1:]
    pw = [Fraction(d)]
    for k in range(1, d):
        pw.append(-sum(a[j-1]*pw[k-j] for j in range(1, k))-k*a[k-1])
    h = p.invert(F)
    assert (p*h).rem(F) == poly(1)
    u = [Fraction(h.nth(j)) for j in range(d)]
    answer = []
    for _ in range(degree+1):
        answer.append(sum(aa*bb for aa, bb in zip(pw, u)))
        u = [v-u[-1]*a[d-j-1] for j, v in enumerate([0]+u[:-1])]
    return answer


def check_equal(r):
    # Round extrema of T_r.  Rational comparisons below certify the extrema
    # still bracket both root lists.  Floats only choose the integer nodes.
    nodes = sorted(round(10000*cos(pi*i/r)) for i in range(1, r))
    assert len(set(nodes)) == r-1
    U = product(nodes).integrate()
    vals = [U.eval(t) for t in nodes]
    # A monic polynomial has a minimum at the rightmost critical point.
    if r > 2:
        low, high = max(vals[::-2]), min(vals[-2::-2])
    else:
        low, high = vals[0], vals[0]+3
    assert low < high
    F = U-poly((2*low+high)/3)
    G = U-poly((low+2*high)/3)
    assert all(F.eval(a)*G.eval(a) > 0 for a in nodes)
    assert all(F.eval(a)*F.eval(b)<0 for a,b in zip(nodes, nodes[1:]))
    base = poly(1)
    tests = 0
    for l in range(1, r):
        base *= poly(x-nodes[l-1])
        A, B = traces(F, base, r+l), traces(G, base, r+l)
        assert A[:-1] == B[:-1] and A[-1] != B[-1], (r, l)
        tests += 1
    if r % 2 == 0 and r >= 4:
        pole = poly(x-nodes[r//2-2])
        A, B = traces(F, pole, r+1), traces(G, pole, r+1)
        assert A[:-1] == B[:-1] and A[-1] != B[-1]
        tests += 1
    return tests


def check_extra(r):
    V = product(range(1, r))
    V0 = V.eval(0)
    for varied in [False, True]:
        u = Rational(1, 64*r*3**r)
        if not varied:
            a, b = u, 2*u
        else:
            # Prescribe the omitted W root as the rational u.
            a = u/2
            h = V.diff().eval(u)/V.eval(u)
            b = u**2*(1+(u+a)*h)/(a-u*(u+a)*h)
        P = poly((x+a)*(x+b))*V
        Q = P-poly(2*(a+b)*V0*x)
        W = P.diff()*Q-P*Q.diff()
        assert W.degree() == r+1
        assert 0 < a < b < 3*u
        assert Q.eval(0)*Q.eval((a+b)/2) < 0
        assert Q.eval(0)*Q.eval(5*u)>0
        # A root in each indicated open interval gives the entire order.
        assert all(Q.eval(i)*Q.eval(i+Rational((-1)**i, 3))<0
                   for i in range(1, r))
        if varied:
            assert W.eval(u)==0 and Q.eval(0)*Q.eval(u)<0
            p = W.exquo(poly(x-u)).monic()
            A, B = traces(P, p, 2*r), traces(Q, p, 2*r)
            assert A[:-1] == B[:-1] and A[-1] != B[-1], r
        seq = [1, 1, -1, -1]
        for i in range(1, r):
            seq += [(-1)**i, -(-1)**i]
        gaps = [i for i in range(1,len(seq)) if seq[i-1] == seq[i]]
        assert len(gaps) == W.degree() and 3 in gaps
        sign = 1
        counts = [0, 0]
        for i, letter in enumerate(seq):
            if i in gaps and i != 3:
                sign = -sign
            counts[int(letter == sign)] += 1
        assert sorted(counts) == [r, r+2]


def check_words(m):
    # Dynamic programming over all sign choices. The score is count excess
    # minus the W zeros charged internally or at boundaries.
    total = 0
    for plus in combinations(range(2*m), m):
        word = [-1]*(2*m)
        for i in plus:
            word[i] = 1
        val = {-1: -word[0], 1: word[0]}
        level = last = flips = 0
        for i, a in enumerate(word):
            level += a
            if level:
                flips += int(last*level < 0)
                last = level
            if i:
                same = word[i-1] == a
                val = {s: s*a+max(val[t]-(1 if same else 2*int(t != s))
                                   for t in (-1,1)) for s in (-1,1)}
        assert max(val.values())+flips <= 0, (word, flips, val)
        total += 1
    return total


if __name__ == "__main__":
    print("equal-count trace pairs", sum(check_equal(r) for r in range(2, 17)), flush=True)
    for r in range(1, 17):
        check_extra(r)
    print("unequal-count root orders 32, rational trace pairs 16", flush=True)
    print("balanced words with all sign patterns", sum(check_words(m) for m in range(1, 10)))
    print("PASS")
