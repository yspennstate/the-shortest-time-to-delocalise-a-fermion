"""The whole evolution of Theorem 1(b) on the layered graph, from one mode, and the fixed-coupling start.

Layers k = 0..K with N_k = ceil(d^k) modes. All states used are constant on layers, so the line of layer
amplitudes is the whole computation. Printed: the row sums, the error of the wave against the bound
18 D / W^3, the weight of the best m modes, and the time divided by log m / (4 lambda J).
Then: the same graph with fixed couplings started at one mode, against the Bessel formula.
"""
import math

import numpy as np

J = 1.0
y = 1.2
for _ in range(60):
    y -= (y * math.tanh(y) - 1) / (math.tanh(y) + y / math.cosh(y) ** 2)
lam = y / math.cosh(y)
d = math.exp(2 * y)


def line_rhs(v, g):
    out = np.zeros_like(v)
    out[1:] += g * v[:-1]
    out[:-1] -= g * v[1:]
    return out


def evolve(v, g, T, rate):
    steps = int(T * rate / 0.05) + 1
    dt = T / steps
    for _ in range(steps):
        k1 = line_rhs(v, g)
        k2 = line_rhs(v + 0.5 * dt * k1, g)
        k3 = line_rhs(v + 0.5 * dt * k2, g)
        k4 = line_rhs(v + dt * k3, g)
        v = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return v


def log_sizes(K):
    return np.array([math.log(math.ceil(d ** k)) if k < 200 else k * 2 * y for k in range(K + 1)])


def top_weight(phi, logN, logm):
    """Weight of the best m = e^logm modes: each mode of layer k carries phi_k^2 / N_k."""
    p = phi ** 2
    order = np.argsort(-(np.log(p + 1e-300) - logN))
    left, total = logm, 0.0
    m_left = 1.0                                       # fraction of m still unused
    for k in order:
        if m_left <= 0:
            break
        frac = math.exp(min(logN[k] - logm, 700.0))   # layer size over m
        if frac <= m_left:
            total, m_left = total + p[k], m_left - frac
        else:
            total, m_left = total + p[k] * m_left / frac, 0.0
    return total


def run(M, eps):
    n_s = math.ceil(math.log(M) / (2 * y)) + 3
    D = max(0, math.ceil((M + math.log(4 / eps)) / (2 * y)) - n_s)
    W = math.ceil((36 * D / math.sqrt(eps)) ** (1 / 3))
    K = n_s + D + 2 * W + 2
    delta = d ** (-(n_s - 2))
    h = 2 * J * (1 - delta) / (math.sqrt(d) + 1 / math.sqrt(d))
    logN = log_sizes(K)
    n = np.arange(K + 1)

    def f(shift):
        z = (n - n_s - shift - W) / W
        out = np.where(np.abs(z) < 1, np.cos(math.pi * z / 2) ** 4, 0.0)
        return math.sqrt(64 / (35 * W)) * out

    # row sums of the wave phase: links k >= n_s - 1 carry h
    g = np.where(np.arange(K) >= n_s - 1, h, 0.0)
    up = np.exp(0.5 * np.diff(logN))
    row = np.zeros(K + 1)
    row[:-1] += g * up
    row[1:] += g / up
    # preparation, one link at a time
    target = f(0)
    v = np.zeros(K + 1)
    v[0] = 1.0
    t0 = 0.0
    gp = 2 * J / math.sqrt(d + 1)
    rest = 1.0
    for k in range(n_s + 2 * W):
        keep = target[k]
        th = math.acos(min(1.0, keep / rest)) if rest > 1e-15 else 0.0
        v[k], v[k + 1] = rest * math.cos(th), rest * math.sin(th)
        rest = v[k + 1]
        t0 += th / gp
    T1 = D / (2 * h)
    start_err = np.linalg.norm(v - target)
    v = evolve(v, g, T1, h)
    err = np.linalg.norm(v - f(D))
    T = t0 + T1
    print("log m = %6.0f  W = %3d  layers %5d  max row sum %.12f  start err %.1e  wave err %.4f <= %.4f <= %.4f"
          % (M, W, K, row.max(), start_err, err, 18 * D / W ** 3, math.sqrt(eps) / 2))
    print("              best m weight %.2e (eps %.2f)   log(modes/m) / (log m)^(1/3) = %.2f   T / (log m / 4 lambda J) = %.4f"
          % (top_weight(v, logN, M), eps, (K * 2 * y - M) / M ** (1 / 3), T * 4 * lam * J / M))


for M in (100, 1000, 8000):
    run(M, 0.25)

print("fixed couplings from one mode: line amplitudes against 2 (k+1) J_(k+1)(tau) / tau")
for tau in (20.0, 200.0):
    K = int(tau + 60)
    v = np.zeros(K + 1)
    v[0] = 1.0
    v = evolve(v, np.ones(K), tau / 2, 1.0)
    q = (np.arange(8000) + 0.5) * math.pi / 8000
    bess = np.array([np.cos(k * q - tau * np.sin(q)).mean() for k in range(K + 3)])
    exact = bess[:K + 1] + bess[2:K + 3]
    frac = [float(np.sum(v[: int(u * tau)] ** 2)) for u in (0.3, 0.6, 0.9)]
    law = [2 / math.pi * (math.asin(u) - u * math.sqrt(1 - u * u)) for u in (0.3, 0.6, 0.9)]
    print("tau %5.0f  max diff %.1e  weight behind u*tau %s  limit law %s"
          % (tau, np.abs(v - exact).max(), np.round(frac, 4), np.round(law, 4)))
