"""A fixed network from one mode: the root coupling is weakened.

Line: phi_0' = -a phi_1, phi_1' = a phi_0 - phi_2, phi_l' = phi_{l-1} - phi_{l+1} (h = 1), alpha = a^2.
1. Integrate it and compare with the Fourier formula of the full-line solution.
2. Weight of the layers below n at tau = n + Y, with alpha = 0.3 tau^(-1/3) and Y = k tau^(1/3).
3. Layer sizes from the floor recursion: row sums and growth.
"""
import math

import numpy as np


def rhs(v, a):
    out = np.empty_like(v)
    out[0] = -a * v[1]
    out[1] = a * v[0] - v[2]
    out[2:-1] = v[1:-2] - v[3:]
    out[-1] = v[-2]
    return out


def integrate(a, T, size, dt=0.05):
    v = np.zeros(size)
    v[0] = 1.0
    steps = int(T / dt) + 1
    dt = T / steps
    for _ in range(steps):
        k1 = rhs(v, a)
        k2 = rhs(v + 0.5 * dt * k1, a)
        k3 = rhs(v + 0.5 * dt * k2, a)
        k4 = rhs(v + dt * k3, a)
        v += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return v


def fourier(alpha, tau, ells, points=1 << 16):
    q = 2 * math.pi * np.arange(points) / points
    c = math.sqrt(alpha) * (1 + np.exp(2j * q)) / (1 - (1 - alpha) * np.exp(2j * q))
    spec = c * np.exp(-1j * tau * np.sin(q))
    out = np.fft.ifft(spec)                       # (1/points) sum spec e^{+i l q}
    return out[ells % points].real


print("1. integration against the formula")
for alpha, tau in ((0.2, 30.0), (0.05, 200.0)):
    size = int(tau + 80)
    v = integrate(math.sqrt(alpha), tau / 2, size)      # tau = 2 h time
    w = fourier(alpha, tau, np.arange(size))
    w[0] /= math.sqrt(alpha)
    print("   alpha %.2f tau %4.0f  max difference %.1e   norm %.10f" % (alpha, tau, np.abs(v - w).max(), np.sum(v * v)))

print("2. weight of the layers below n = tau - k tau^(1/3), alpha = c tau^(-1/3)")
for c_, k in ((0.3, 8), (0.3, 20), (0.1, 40)):
    row = []
    for tau in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        alpha = c_ * tau ** (-1 / 3)
        n = int(tau - k * tau ** (1 / 3))
        if n < 1:
            row.append("   -  ")
            continue
        points = 1 << max(16, int(math.log2(8 * tau)) + 1)
        phi = fourier(alpha, float(tau), np.arange(0, tau + 200), points)
        ahead = float(np.sum(phi[n:] ** 2))
        row.append("%.4f" % (1 - ahead))
    print("   c = %.1f k = %2d :" % (c_, k), "  ".join(row), "   (tau = 1e3, 1e4, 1e5, 1e6)")

print("3. layer sizes, d = 1/rho")
y = 1.2
for _ in range(60):
    y -= (y * math.tanh(y) - 1) / (math.tanh(y) + y / math.cosh(y) ** 2)
d = math.exp(2 * y)
beta = math.sqrt(d) + 1 / math.sqrt(d)
N = [1, 11]
from decimal import Decimal, getcontext

getcontext().prec = 60
B = Decimal(beta)
for _ in range(10):
    x = B * Decimal(N[-1]).sqrt() - Decimal(N[-2]).sqrt()
    N.append(int(x * x))
rows = [(math.sqrt(N[l + 1]) + math.sqrt(N[l - 1])) / math.sqrt(N[l]) / beta for l in range(1, len(N) - 1)]
print("   N =", N[:6])
print("   largest row sum / 2J = %.12f   N_l / d^l from %.4f to %.4f"
      % (max(rows), min(N[l] / d ** l for l in range(len(N))), max(N[l] / d ** l for l in range(len(N)))))
