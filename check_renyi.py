"""Checks for the Renyi rate bound: the identity, the constant, and random evolutions.

S_a(p) = log(sum p^a)/(1-a), p = psi^2, psi' = A psi, A real antisymmetric, row sums of |A| at most 2J.
Claim: |dS_a/dt| <= 4 J Lambda(k), k = |1/a - 1|, Lambda(k) = max_y sinh(k y)/(k cosh y), for a > 1/2.
"""
import numpy as np

rng = np.random.default_rng(5)


def Lam(k):
    y = np.linspace(1e-6, 60.0, 600001)
    if k == 0:
        return float(np.max(y / np.cosh(y)))
    return float(np.max(np.sinh(k * y) / (k * np.cosh(y))))


# 1. identity (1-w) g_w(r) / w = 2 sinh(k y) / (k cosh y), y = (1-w) log(1/r), k = w/(1-w)
worst = 0.0
for w in (-3.0, -0.7, -0.1, 0.05, 0.25, 0.4, 0.49):
    r = rng.uniform(1e-3, 1.0, 2000)
    g = 2 * r * (r ** (-2 * w) - 1) / (1 + r ** (2 - 2 * w))
    k, y = w / (1 - w), (1 - w) * np.log(1 / r)
    lhs, rhs = (1 - w) * g / w, 2 * np.sinh(k * y) / (k * np.cosh(y))
    worst = max(worst, float(np.max(np.abs(lhs - rhs) / (1 + np.abs(rhs)))))
print("identity, largest relative difference: %.2e" % worst)

# 2. the constant
lam = Lam(0)
print("lambda_L = %.8f" % lam)
for k in (0.01, 0.1, 0.2, 1 / 3):
    print("k = %.3f  Lambda/lambda_L = %.6f  <= 1 + 4k^2 = %.6f  (excess/k^2 = %.3f)"
          % (k, Lam(k) / lam, 1 + 4 * k * k, (Lam(k) / lam - 1) / k ** 2))
print("Lambda(1) = %.6f" % Lam(1.0))


# 3. random couplings and states: the measured rate never exceeds the bound
def rate(A, psi, a):
    p = psi ** 2
    dp = 2 * psi * (A @ psi)
    if a == 1:
        return float(-np.sum(dp * np.log(p)))
    return float(a * np.sum(dp * p ** (a - 1)) / ((1 - a) * np.sum(p ** a)))


J = 1.0
for a in (0.55, 0.75, 1.0, 1.5, 3.0, 10.0):
    bound = 4 * J * Lam(abs(1 / a - 1))
    best = 0.0
    for trial in range(4000):
        n = int(rng.integers(2, 12))
        A = rng.standard_normal((n, n)) * (rng.random((n, n)) < rng.uniform(0.15, 1.0))
        A = A - A.T
        top = np.abs(A).sum(axis=1).max()
        if top == 0:
            continue
        A *= 2 * J / top
        psi = rng.standard_normal(n) * np.exp(-rng.exponential(1.5, n))
        psi /= np.linalg.norm(psi)
        if np.min(np.abs(psi)) < 1e-12:
            continue
        best = max(best, abs(rate(A, psi, a)))
    # the extreme pattern: disjoint pairs, all at the best ratio
    y = np.linspace(1e-6, 60.0, 600001)
    k = abs(1 / a - 1)
    f = y / np.cosh(y) if k == 0 else np.sinh(k * y) / (k * np.cosh(y))
    w = 1 - a
    s = y[np.argmax(f)] / a
    r = np.exp(-s)
    pair = np.array([1.0, r]) / np.sqrt(1 + r * r)
    A2 = np.array([[0.0, -2 * J], [2 * J, 0.0]])
    print("order %5.2f  bound %.5f  largest random %.5f  one tuned pair %.5f"
          % (a, bound, best, abs(rate(A2, pair, a))))
    assert best <= bound + 1e-9 and abs(rate(A2, pair, a)) <= bound + 1e-9
