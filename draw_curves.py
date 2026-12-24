"""Draw the r=4 example as a TikZ input.  Output path must be fresh."""
from math import sqrt, tanh, atan, sin, cos, pi, fsum
from pathlib import Path
from sys import argv

half_width, height, b = 2.23, 0.68, 0.74


def g(t):
    if abs(t) >= 1:
        return 1. if t>0 else -1.
    return tanh(1.42*t/(1-t*t))


def grid(n):
    return [-1+2*k/n for k in range(n+1)]


def primitive(fun,n):
    # Composite Simpson panels, retaining all panel-end nodes.
    xs=grid(n)
    out=[0.]
    for u,v in zip(xs,xs[1:]):
        out.append(out[-1]+(v-u)*(fun(u)+4*fun((u+v)/2)+fun(v))/6)
    return out


def path(points):
    return "\n".join(" -- ".join("({:.5f},{:.5f})".format(x,y) for x,y in points[i:i+6])
                     +(" --" if i+6<len(points) else "") for i in range(0,len(points),6))


def curve(d):
    n=64
    G=primitive(lambda v:b*g(v),n)
    assert abs(G[-1])<1.e-13
    def graph(scales, sign):
        width=sum(2/abs(x) for x in scales)
        straight=half_width-width/2
        assert straight>0
        h=height+b*straight
        x=-width/2
        paths=[]
        for t in scales:
            pts=[(sign*(x+(v+1)/abs(t)),sign*(h-y/t)) for v,y in zip(grid(n),G)]
            assert min(sign*y for u,y in pts)>0
            paths.append((t,pts))
            x+=2/abs(t)
        return paths
    upper=graph((d[2],d[0],d[3]),1)
    lower=graph((d[1],),-1)
    def ang(t):
        return -pi/2-(pi/2-atan(b))*g(t)
    xs=primitive(lambda t:cos(ang(t)),n)
    ys=primitive(lambda t:sin(ang(t)),n)
    assert abs(xs[-1])<1.e-13
    scale=-2*height/ys[-1]
    cap=[(half_width+x*scale,height+y*scale) for x,y in zip(xs,ys)]
    allpts=[(-half_width,height)]
    for _,pts in upper:
        allpts+=pts
    allpts+=cap
    for _,pts in lower:
        allpts+=pts
    allpts+=[(-x,y) for x,y in reversed(cap)]
    out=[r"\path[fill=seafoam,draw=slate,line width=.7pt] "+path(allpts)+r" -- cycle;"]
    for t,pts in upper+lower:
        col="lagoon" if t>0 else "clay"
        loc=pts[n//2]
        out += [r"\draw[line cap=round,line width=1.3pt,"+col+"] "+path(pts)+";",
                r"\filldraw[fill="+col+r",draw=white,line width=.45pt] "
                +"({:.5f},{:.5f})".format(*loc)+r" circle[radius=1.75pt];"]
    return "\n".join(out)


def main(target):
    c=sqrt(5.)
    roots=lambda v: [c-z for z in [sqrt(5+sqrt(16+v)),sqrt(5-sqrt(16+v)),
                                  -sqrt(5-sqrt(16+v)),-sqrt(5+sqrt(16+v))]]
    a,d=roots(0),roots(8)
    a[0],d[0]=d[0],a[0]
    delta=[fsum(x**j/abs(x) for x in a)-fsum(x**j/abs(x) for x in d) for j in range(6)]
    assert max(map(abs,delta[:5]))<1.e-10 and abs(delta[5]+32)<1.e-10
    doc=[r"\begin{tikzpicture}[x=1.085cm,y=1.085cm]",
         r"\definecolor{lagoon}{HTML}{006C78}",r"\definecolor{clay}{HTML}{AF482B}",
         r"\definecolor{slate}{HTML}{586575}",r"\definecolor{seafoam}{HTML}{EBF5F4}"]
    for idx,ds in enumerate((a,d),1):
        doc += [r"\begin{scope}[xshift="+("0" if idx==1 else "6.9")+r"cm]",curve(ds),
                r"\node at (0,-2.86) {$D_"+str(idx)+r"$};",r"\end{scope}"]
    doc += [r"\end{tikzpicture}"]
    with Path(target).open('x',encoding='ascii') as fh:
        fh.write("\n".join(doc)+"\n")
    print("D1",a,"D2",d)
    print("j=0..5",delta)


if __name__=="__main__":
    main(argv[1])
