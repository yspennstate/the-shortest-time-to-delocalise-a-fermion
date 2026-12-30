"""Write figs/*.tex: each file is one complete figure with its caption.

Curves given by a formula are evaluated here and written as coordinates; the wave figures integrate the line of
layer amplitudes.  Nothing here is needed for a proof.
"""
import math
import os

import numpy as np

os.makedirs("figs", exist_ok=True)
J = 1.0
y_ = 1.2
for _ in range(60):
    y_ -= (y_ * math.tanh(y_) - 1) / (math.tanh(y_) + y_ / math.cosh(y_) ** 2)
LAMBDA_L = y_ / math.cosh(y_)
d_ = math.exp(2 * y_)
rho = 1 / d_
r = math.sqrt(rho)
CMAX = 4 * LAMBDA_L * J
H_LINE = 2 * J / (math.sqrt(d_) + 1 / math.sqrt(d_))


def coords(x, y):
    return " ".join(f"({a:.5g},{b:.5g})" for a, b in zip(x, y))


def fig(name, body, caption):
    with open(f"figs/{name}.tex", "w", encoding="utf-8", newline="\n") as f:
        f.write("\\begin{figure}[htbp]\\centering\n" + body + "\n\\caption{" + caption + "}\\label{fig:" + name
                + "}\\end{figure}\n")


def axis(opts, plots, legend=None, env="axis"):
    text = "\\begin{tikzpicture}\n\\begin{" + env + "}[" + opts + "]\n"
    for style, x, y in plots:
        text += "\\addplot[" + style + "] coordinates {" + coords(x, y) + "};\n"
    if legend:
        text += "\\legend{" + legend + "}\n"
    return text + "\\end{" + env + "}\n\\end{tikzpicture}"


def H(s):
    s = np.clip(s, 1e-300, 1 - 1e-16)
    return -s * np.log(s) - (1 - s) * np.log(1 - s)


# ---- the pair and the splitting circuits
phi = np.linspace(0.003, math.pi / 2 - 0.003, 200)
phistar = math.atan(r)
fig("pairangle", axis("xlabel={rotation angle $\\varphi$ of one pair},ylabel={value},legend pos=north east",
                      [("thick,blue", phi, H(np.sin(phi) ** 2)),
                       ("thick,red", phi, 2 * np.sin(2 * phi) * np.log(1 / np.tan(phi))),
                       ("black,dashed", [phistar, phistar], [-1.4, 1.4])],
                      "entropy,its derivative in $\\varphi$,best angle"),
    "One pair rotating from the state $(1,0)$. The entropy gain per unit angle is largest at $\\varphi=0.2928$, "
    "where the weights are in the ratio $\\rho$, and turns negative past the balanced state.")

y = np.logspace(-6, 0, 200)
g = 4 * np.sqrt(y) * np.log(1 / np.sqrt(y)) / (1 + y)
fig("robust", axis("xmode=log,xlabel={weight ratio $p_b/p_a$},ylabel={$g/(2\\lambda_{\\mathrm L})$},ymin=0,ymax=1.1",
                   [("thick,blue", y, g / (2 * LAMBDA_L)), ("black,dashed", [rho, rho], [0, 1.1])]),
    "The maximum is broad: the pair rate stays above nine tenths of its best value for weight ratios from about "
    "$0.033$ to $0.20$, so the couplings need not be tuned precisely.")

th = np.linspace(0.02, math.pi / 4, 200)
ent = H(np.sin(th) ** 2)
i = int(np.argmax(ent / th))
ts = np.linspace(0, math.pi / 4, 2)
fig("chordline", axis("xlabel={angle $\\theta$ of one split},ylabel={entropy of the split},legend pos=south east,"
                      "ymin=0,ymax=0.8",
                      [("thick,blue", th, ent), ("thick,red", ts, ts * ent[i] / th[i]),
                       ("black,dashed", ts, ts * CMAX / 2)],
                      "$\\mathsf h(\\sin^2\\theta)$,steepest line from the start,slope $2\\lambda_{\\mathrm L}$"),
    "Why weak splitting stops short: repeating one split earns the slope of a line from the origin to the curve, "
    f"at best at $\\theta={th[i]:.2f}$, while a pair held at its best state earns the largest slope.")

th2 = np.linspace(0.08, math.pi / 4, 200)
const = th2 / (2 * H(np.sin(th2) ** 2))
j = int(np.argmin(const))
WEAK, BUTTERFLY = float(const[j]), float(const[-1])
fig("constant", axis("xlabel={angle $\\theta$},ylabel={time$/(\\log m/J)$},legend pos=north east,ymin=0.3,ymax=0.8",
                     [("thick,blue", th2, const), ("black,dashed", [0.08, math.pi / 4], [1 / CMAX, 1 / CMAX])],
                     "weak splitting,optimum"),
    f"The time constant of repeated splitting. Its minimum is ${const[j]:.4f}$ at $\\theta={th2[j]:.2f}$; the "
    f"right end, the butterfly, gives ${const[-1]:.4f}$; no evolution goes below ${1 / CMAX:.4f}$.")

s = math.sin(0.45) ** 2
plots = []
for k, st in ((20, "blue"), (80, "red"), (320, "black")):
    jj = np.arange(k + 1)
    lp = np.array([math.lgamma(k + 1) - math.lgamma(a + 1) - math.lgamma(k - a + 1) + a * math.log(s)
                   + (k - a) * math.log(1 - s) for a in jj])
    u = -(jj * math.log(s) + (k - jj) * math.log(1 - s)) / k
    du = math.log((1 - s) / s) / k
    keep = (u > 0.1) & (u < 0.95)
    plots.append(("thick," + st, u[keep], np.exp(lp[keep]) / du))
fig("concentrate", axis("xlabel={$-\\log p/k$},ylabel={density of weight},legend pos=north east", plots,
                        "$k=20$,$k=80$,$k=320$"),
    f"Weak splitting with $\\theta=0.45$: the weight concentrates at $-\\log p=k\\,\\mathsf h(s)$, with "
    f"$\\mathsf h(s)={H(s):.4f}$. This is why counting entropy is enough.")

# ---- the layered graph
body = "\\begin{tikzpicture}[x=26mm,y=5.2mm]\n"
sizes = [1, 3, 9]
for lv, n in enumerate(sizes):
    for a in range(n):
        body += f"\\coordinate (v{lv}-{a}) at ({lv},{a - (n - 1) / 2});\n"
for lv in (0, 1):
    for a in range(sizes[lv]):
        for b in range(sizes[lv + 1]):
            body += f"\\draw[gray!70] (v{lv}-{a})--(v{lv + 1}-{b});\n"
for lv, n in enumerate(sizes):
    for a in range(n):
        body += f"\\fill (v{lv}-{a}) circle(1.8pt);\n"
    body += f"\\node[font=\\footnotesize] at ({lv},-5.4){{layer {lv}}};\n"
body += "\\end{tikzpicture}"
fig("layers", body,
    "A layered graph, drawn with three times as many modes in each layer as in the one before. Every mode is joined to "
    "every mode of the next layer. In the proof the factor is about eleven.")

dd = np.exp(np.linspace(math.log(1.3), math.log(400), 220))
rate = np.sqrt(dd) * np.log(dd) / (dd + 1) / LAMBDA_L
ints = np.array([2, 3, 4, 5, 8, 11, 16, 32, 64, 128, 256])
fig("ratefamily", axis("xlabel={branching factor $d$},ylabel={$\\kappa_d/\\lambda_{\\mathrm L}$},ymin=0,ymax=1.1,"
                       "xtick={2,4,11,32,128},log ticks with fixed point",
                       [("thick,blue", dd, rate),
                        ("only marks,black", ints, np.sqrt(ints) * np.log(ints) / (ints + 1) / LAMBDA_L)],
                       env="semilogxaxis"),
    "The rate of the wave on a graph with branching factor $d$, as a fraction of the optimum. The maximum is at "
    "$d=1/\\rho=11.016$. Dots: whole numbers of children.")

k = np.linspace(0, 1.6, 100)
fig("dispersion", axis("xlabel={wave number $k$},ylabel={$\\omega/2h$},legend pos=north west",
                       [("thick,blue", k, np.sin(k)), ("black,dashed", k, k), ("thick,red", k, k - k ** 3 / 6)],
                       "$\\sin k$,$k$,$k-k^3/6$"),
    "A plane wave $\\phi_\\ell=e^{i(k\\ell-\\omega t)}$ of \\cref{eq:line} has $\\omega=2h\\sin k$. A packet of width "
    "$W$ has $k$ of order $1/W$, moves at speed $2h$, and changes shape only through the cubic term: the error after "
    "a distance $D$ is of order $D/W^3$.")


def bump(x, W):
    z = x / W
    return np.where(np.abs(z) < 1, np.cos(math.pi * z / 2) ** 4, 0.0) * math.sqrt(64 / (35 * W))


x = np.linspace(-13, 13, 220)
g3 = math.pi ** 3 / 2 * (np.sin(math.pi * x / 10) + 2 * np.sin(2 * math.pi * x / 10))
g3 = np.where(np.abs(x) < 10, g3, 0.0) * math.sqrt(64 / 350) / 1000
fig("bump", axis("xlabel={$x$},ylabel={value},legend pos=north east,"
                 "scaled y ticks=false,yticklabel style={/pgf/number format/fixed}",
                 [("thick,blue", x, bump(x, 10)), ("thick,red", x, 10 * g3)], "$f$,$10 f'''$"),
    "The packet $f$ for $W=10$ and ten times its third derivative, which drives the error.")


def evolve(v, T, dt=0.05):
    steps = int(T / dt) + 1
    dt = T / steps

    def rhs(w):
        out = np.zeros_like(w)
        out[1:] += w[:-1]
        out[:-1] -= w[1:]
        return out                                   # h = 1

    for _ in range(steps):
        k1 = rhs(v)
        k2 = rhs(v + 0.5 * dt * k1)
        k3 = rhs(v + 0.5 * dt * k2)
        k4 = rhs(v + dt * k3)
        v = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return v


def wave(W, D, stops=()):
    """Exact and ideal amplitudes after the packet has moved each distance in stops (and D)."""
    size = int(D + 3 * W + 40)
    n = np.arange(size)
    start = bump(n - 5.0 - W, W)
    v, at, out = start.copy(), 0.0, []
    for dist in list(stops) + [D]:
        v = evolve(v, (dist - at) / 2)
        at = dist
        out.append((dist, v.copy(), bump(n - 5.0 - W - dist, W)))
    return n, start, out


n, start, out = wave(30, 300, stops=(100, 200))
plots = [("thick,black", n[:400:2], (start ** 2)[:400:2])]
for (dist, v, _), st in zip(out, ("blue", "red", "violet")):
    plots.append(("thick," + st, n[:400:2], (v ** 2)[:400:2]))
fig("travel", axis("xlabel={layer $\\ell$},ylabel={weight $\\phi_\\ell^2$},legend pos=north east,"
                   "width=0.82\\linewidth,ymax=0.075",
                   plots, "$2ht=0$,$100$,$200$,$300$"),
    "The exact evolution of a packet of half width $W=30$ on the line. It keeps its shape and moves two layers per "
    "unit of $ht$.")

dist, v, ideal = out[-1]
pick = slice(300, 395)
fig("overlay", axis("xlabel={layer $\\ell$},ylabel={amplitude},legend pos=north east",
                    [("thick,black", n[pick], ideal[pick]), ("only marks,blue,mark size=1.2pt", n[pick], v[pick])],
                    "$\\tilde\\phi$,exact"),
    f"The same packet after $2ht=300$, against the shifted shape. The distance in norm is "
    f"${np.linalg.norm(v - ideal):.3f}$; the bound of \\cref{{lem:wave}} is ${18 * 300 / 30 ** 3:.3f}$.")

plots = []
dists = [50, 100, 200, 400, 800, 1600, 3200]
for c, st in ((2.5, "blue"), (3.0, "red"), (4.0, "black")):
    errs = []
    for D in dists:
        W = max(3, round(c * D ** (1 / 3)))
        _, _, o = wave(W, D)
        errs.append(np.linalg.norm(o[-1][1] - o[-1][2]))
    plots.append(("thick,mark=*," + st, dists, errs))
fig("errorscale", axis("xlabel={distance $D$},ylabel={$\\lVert\\phi-\\tilde\\phi\\rVert$},legend pos=north east,"
                       "ymin=0,ymax=0.65,xtick={50,200,800,3200},log ticks with fixed point",
                       plots, "$W=2.5D^{1/3}$,$W=3D^{1/3}$,$W=4D^{1/3}$", env="semilogxaxis"),
    "With a width proportional to the cube root of the distance the error does not grow (the steps come from "
    "rounding $W$ to a whole number).")

widths = [12, 16, 22, 30, 42, 60, 84]
errs = []
for W in widths:
    _, _, o = wave(W, 400)
    errs.append(np.linalg.norm(o[-1][1] - o[-1][2]))
fig("errorwidth", axis("xlabel={half width $W$},ylabel={error},legend pos=north east,"
                       "xtick={12,22,42,84},log ticks with fixed point",
                       [("thick,blue,mark=*", widths, errs),
                        ("black,dashed", widths, [18 * 400 / W ** 3 for W in widths])],
                       "computed,bound $18D/W^3$", env="loglogaxis"),
    "The error after a distance $D=400$ against the width. It falls like $W^{-3}$ and stays below the bound of "
    "\\cref{lem:wave}.")

# weights per mode and entropy on the graph with d = 1/rho
W, D = 30, 300
n, start, out = wave(W, D, stops=(100, 200))
plots = []
for (dist, v, _), st in zip(out, ("blue", "red", "black")):
    keep = v ** 2 > 1e-12
    plots.append(("only marks,mark size=0.7pt," + st, n[keep][::2],
                  (np.log10(v ** 2 + 1e-300) - n * math.log10(d_))[keep][::2]))
plots.append(("gray,dashed", [0, 380], [0, -380 * math.log10(d_)]))
fig("weights", axis("xlabel={layer $\\ell$},ylabel={$\\log_{10}$ weight of one mode},legend pos=north east",
                    plots, "$2ht=100$,$200$,$300$,$d^{-\\ell}$"),
    "The weight of a single mode in each layer. Every mode of a layer which the packet has reached carries less than "
    "$d^{-\\ell}$, so once the packet is beyond layer $\\log m/\\log d$ no $m$ modes hold much.")

times = np.linspace(0, 300 / (2 * H_LINE), 13)
W = 30
size = 460
n = np.arange(size)
v = bump(n - 5.0 - W, W)
ent, at = [], 0.0
for t in times:
    v = evolve(v, (t - at) * H_LINE)
    at = t
    p = v ** 2
    ent.append(float(-np.sum(p * np.log(p + 1e-300)) + np.sum(p * n) * math.log(d_)))
ent = np.array(ent) - ent[0]
fig("entropy", axis("xlabel={$Jt$},ylabel={entropy gained},legend pos=north west",
                    [("black,dashed", times, CMAX * times), ("only marks,blue", times, ent),
                     ("thick,orange", times, times / WEAK), ("thick,red", times, times / BUTTERFLY)],
                    "bound $4\\lambda_{\\mathrm L} Jt$,packet on the graph,weak splitting,butterfly"),
    "Entropy of the weights of the modes against time: the packet on the graph, the bound of \\cref{lem:rate}, and "
    "the leading rates of the two circuits.")

# time of the construction against its leading term
Ms = [10 ** (2 + 0.5 * a) for a in range(0, 13)]
ratio = []
for M in Ms:
    l0 = math.ceil(math.log(M) / math.log(d_)) + 3
    D = math.ceil((M + math.log(16)) / math.log(d_)) - l0
    W = math.ceil((36 * D / 0.5) ** (1 / 3))
    h = H_LINE * (1 - d_ ** (-(l0 - 2)))
    tau0 = (l0 + 2 * W) * math.pi * math.sqrt(d_ + 1) / 4
    ratio.append((tau0 + D / (2 * h)) * CMAX / M)
fig("tconv", axis("xlabel={$\\log m$},ylabel={$T\\,4\\lambda_{\\mathrm L}J/\\log m$},ymin=0.9,ymax=3.2,"
                  "xtick={1e2,1e4,1e6,1e8}",
                  [("thick,blue,mark=*", Ms, ratio), ("black,dashed", [Ms[0], Ms[-1]], [1, 1])], env="semilogxaxis"),
    "The time taken by the construction of the proof with $\\varepsilon=1/4$, with its preparation counted at the "
    "upper bound, divided by the leading term. The excess falls like $(\\log m)^{-2/3}$.")

# ---- fixed couplings
def bessel(tau, size):
    q = (np.arange(6000) + 0.5) * math.pi / 6000
    b = np.array([np.cos(k * q - tau * np.sin(q)).mean() for k in range(size + 2)])
    return b[:size] + b[2:size + 2]


plots = []
for tau, st in ((40, "blue"), (80, "red"), (160, "black")):
    v = bessel(tau, 190)
    plots.append(("thick," + st, np.arange(190), v ** 2))
fig("fixedfront", axis("xlabel={generation $\\ell$},ylabel={weight $\\phi_\\ell^2$},legend pos=north east,"
                       "width=0.82\\linewidth,ymin=0",
                       plots, "$\\tau=40$,$\\tau=80$,$\\tau=160$"),
    "A tree with fixed couplings, started at the root: a front moving at $\\ell=\\tau$, and behind it the weight "
    "that moves more slowly.")

xs = np.linspace(0, 1, 150)
G = 2 / math.pi * (np.arcsin(xs) - xs * np.sqrt(1 - xs ** 2))
v = bessel(300, 340) ** 2
cum = np.cumsum(v)
idx = np.arange(0, 340, 8)
fig("law", axis("xlabel={$x=\\ell/\\tau$},ylabel={weight behind $x\\tau$},legend pos=north west,xmin=0,xmax=1.1",
                [("thick,black", xs, G), ("only marks,blue,mark size=1.2pt", (idx + 1) / 300, cum[idx])],
                "$G(x)$,$\\tau=300$"),
    "The weight in the generations below $x\\tau$ tends to $G(x)=(2/\\pi)(\\arcsin x-x\\sqrt{1-x^2})$.")


def root(eps):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 2 / math.pi * (math.asin(mid) - mid * math.sqrt(1 - mid * mid)) < eps else (lo, mid)
    return lo


kap11 = math.sqrt(11) * math.log(11) / 12
eps = np.linspace(0.01, 0.99, 120)
fig("ueps", axis("xlabel={$\\varepsilon$},ylabel={time$/(\\log m/J)$},legend pos=north east,ymin=0.3,ymax=1.3",
                 [("thick,blue", eps, [1 / (4 * kap11 * root(e)) for e in eps]),
                  ("thick,red", [0, 1], [BUTTERFLY, BUTTERFLY]), ("thick,orange", [0, 1], [WEAK, WEAK]),
                  ("black,dashed", [0, 1], [1 / CMAX, 1 / CMAX])],
                 "tree $d=11$ with fixed couplings,butterfly,weak splitting,optimum"),
    "The price of never touching the couplings. The tree from its root beats the butterfly for $\\varepsilon$ above "
    f"${2 / math.pi * (math.asin(1 / (4 * kap11 * BUTTERFLY)) - 1 / (4 * kap11 * BUTTERFLY) * math.sqrt(1 - (1 / (4 * kap11 * BUTTERFLY)) ** 2)):.2f}$ "
    "and weak splitting for $\\varepsilon$ above "
    f"${2 / math.pi * (math.asin(1 / (4 * kap11 * WEAK)) - 1 / (4 * kap11 * WEAK) * math.sqrt(1 - (1 / (4 * kap11 * WEAK)) ** 2)):.2f}$.")


# ---- the fixed network with a weakened first coupling
def source_wave(alpha, tau, size, points=1 << 18):
    q = 2 * math.pi * np.arange(points) / points
    c = math.sqrt(alpha) * (1 + np.exp(2j * q)) / (1 - (1 - alpha) * np.exp(2j * q))
    return np.fft.ifft(c * np.exp(-1j * tau * np.sin(q))).real[:size]


plots = []
for tau, st in ((100, "blue"), (200, "red"), (400, "black")):
    v = source_wave(0.08, tau, 520) ** 2
    plots.append(("thick," + st, np.arange(1, 520), v[1:]))
fig("source", axis("xlabel={layer $\\ell$},ylabel={weight $\\phi_\\ell^2$},legend pos=north east,"
                   "width=0.82\\linewidth,ymin=0", plots, "$\\tau=100$,$\\tau=200$,$\\tau=400$"),
    "The fixed network with a weakened first coupling, $\\alpha=0.08$. The first mode empties slowly and what it "
    "sends out moves as a block just behind $\\ell=\\tau$, followed by a tail.")

ks = [6, 8, 11, 15, 20, 28, 40]
plots = []
for tau, st in ((1000, "blue"), (10000, "red"), (100000, "black")):
    alpha = 0.3 * tau ** (-1 / 3)
    v = source_wave(alpha, tau, tau + 200, points=1 << 21) ** 2
    vals = [1 - float(np.sum(v[max(1, int(tau - k * tau ** (1 / 3))):])) for k in ks]
    plots.append(("thick,mark=*," + st, ks, vals))
fig("behind", axis("xlabel={$k$},ylabel={weight below layer $\\tau-k\\tau^{1/3}$},legend pos=north east,"
                   "xtick={6,11,20,40},log ticks with fixed point",
                   plots, "$\\tau=10^3$,$\\tau=10^4$,$\\tau=10^5$", env="loglogaxis"),
    "The weight left behind the front of the fixed network, $\\alpha=0.3\\,\\tau^{-1/3}$. It stays bounded as $\\tau$ grows. The constants of \\cref{lem:behind} are not sharp enough to show this at the coefficient $0.3$.")

print("lambda", LAMBDA_L, "d", d_, "x_0.1", root(0.1), "x_0.5", root(0.5), "tconv", ratio[0], ratio[-1])
