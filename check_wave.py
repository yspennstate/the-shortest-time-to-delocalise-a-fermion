"""The layered graph: layers of N_n modes, neighbouring layers coupled completely and equally.

1. On a small graph the states that are constant on each layer form a line with one hopping h, and every
   row sum of |A| is at most 2J.
2. On the line phi_n' = h (phi_{n-1} - phi_{n+1}) a smooth packet of width W keeps its shape while moving 2h
   layers per unit time, with error of order (distance) / W^3.
3. The growth rate 2 h log d of log m is 4 J y / cosh y at d = exp(2y).
"""
import math

import numpy as np

J = 1.0
y = 1.2
for _ in range(60):                       # y tanh y = 1
    y -= (y * math.tanh(y) - 1) / (math.tanh(y) + y / math.cosh(y) ** 2)
lam = y / math.cosh(y)
d = math.exp(2 * y)
h = 2 * J * math.sqrt(d) / (d + 1)
print("y = %.6f  d = %.4f = 1/rho  h/J = %.6f  2 h log d = %.8f  4 lambda J = %.8f" % (y, d, h / J, 2 * h * math.log(d), 4 * lam * J))
print("integer d = 11: relative shortfall %.2e" % (1 - 4 * math.sqrt(11) * math.log(11) / 12 / (4 * lam)))

# 1. the full graph, small layer sizes
N = [3, 7, 19, 41, 90]
start = np.cumsum([0] + N)
A = np.zeros((start[-1], start[-1]))
g = 0.37
for k in range(len(N) - 1):
    c = g / math.sqrt(N[k] * N[k + 1])
    A[start[k + 1]:start[k + 2], start[k]:start[k + 1]] = c
    A[start[k]:start[k + 1], start[k + 1]:start[k + 2]] = -c
U = np.zeros((start[-1], len(N)))
for k in range(len(N)):
    U[start[k]:start[k + 1], k] = 1 / math.sqrt(N[k])
line = g * (np.eye(len(N), k=-1) - np.eye(len(N), k=1))
print("full graph: |A U - U line| = %.1e" % np.abs(A @ U - U @ line).max())


# 2. the wave on the line
def run(W, distance):
    sites = int(distance + 8 * W) + 60
    n = np.arange(sites)

    def bump(x):
        z = (x - 2 * W) / W
        out = np.zeros_like(x, dtype=float)
        inside = np.abs(z) < 1
        out[inside] = np.cos(math.pi * z[inside] / 2) ** 4
        return out

    phi = bump(n.astype(float))
    norm = np.linalg.norm(phi)
    phi /= norm
    T = distance / (2 * h)
    steps = int(T * h / 0.05) + 1
    dt = T / steps

    def rhs(v):
        out = np.empty_like(v)
        out[0] = -v[1]
        out[-1] = v[-2]
        out[1:-1] = v[:-2] - v[2:]
        return h * out

    for _ in range(steps):
        k1 = rhs(phi)
        k2 = rhs(phi + 0.5 * dt * k1)
        k3 = rhs(phi + 0.5 * dt * k2)
        k4 = rhs(phi + dt * k3)
        phi += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    err = np.linalg.norm(phi - bump(n - distance) / norm)
    behind = float(np.sum(phi[:int(distance + W)] ** 2))
    return err, behind, float(np.linalg.norm(phi))


print(" distance     W = c distance^(1/3)     error      weight short of distance + W     norm")
for c in (2.0, 4.0):
    for distance in (100, 800, 6400):
        W = c * distance ** (1 / 3)
        err, behind, nm = run(W, distance)
        print("%9d  c = %.0f  W = %6.1f   %.5f   %.2e   %.8f" % (distance, c, W, err, behind, nm))
