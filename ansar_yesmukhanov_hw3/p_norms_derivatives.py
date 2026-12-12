"""HW3 programming exercise: norms and numerical derivatives.
Run: python p_norms_derivatives.py   (saves hw3_norms.png and hw3_fd_errors.png)"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- (a) norms
print("=== (a) unit circles of the l1, l2, linf norms ===")
th = np.linspace(0, 2 * np.pi, 2000)
fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.plot(np.cos(th), np.sin(th), label=r"$\|x\|_2=1$")
s = np.linspace(-1, 1, 400)
ax.plot(np.r_[s, s[::-1]], np.r_[1 - np.abs(s), -(1 - np.abs(s[::-1]))], label=r"$\|x\|_1=1$")
sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]])
ax.plot(sq[:, 0], sq[:, 1], label=r"$\|x\|_\infty=1$")
ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=.3)
fig.savefig("hw3_norms.png", dpi=150, bbox_inches="tight"); plt.close(fig)

N = 10_000
theta = 2 * np.pi * np.arange(N) / N                       # equally spaced in [0, 2pi)
U = np.stack([np.cos(theta), np.sin(theta)], axis=1)
n1 = np.linalg.norm(U, 1, axis=1)
ninf = np.linalg.norm(U, np.inf, axis=1)
print(f"||u||_1  : min = {n1.min():.6f} (best constant 1),       max = {n1.max():.6f} (best constant sqrt2 = {np.sqrt(2):.6f})")
print(f"||u||_inf: min = {ninf.min():.6f} (best constant 1/sqrt2 = {1/np.sqrt(2):.6f}), max = {ninf.max():.6f} (best constant 1)")

# ------------------------------------------------- (b) numerical Jacobian
def numerical_jacobian(F, x, h=1e-6):
    """Central-difference Jacobian of F: R^n -> R^m at x, column by column."""
    x = np.asarray(x, dtype=float)
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x); e[j] = h
        cols.append((np.asarray(F(x + e)) - np.asarray(F(x - e))) / (2 * h))
    return np.stack(cols, axis=-1).reshape(np.asarray(F(x)).size, x.size)

print("\n=== (b) numerical_jacobian vs analytic Jacobians (5 random points each) ===")
sigma = lambda z: 1 / (1 + np.exp(-z))
# Problem 7(a)
F = lambda v: np.array([v[0] + v[1] ** 2, v[0] * v[1]])
DF = lambda v: np.array([[1, 2 * v[1]], [v[1], v[0]]])
err_a = max(np.abs(numerical_jacobian(F, p) - DF(p)).max() for p in rng.normal(size=(5, 2)))
# Problem 7(c): sigmoid layer
W = np.array([[1., 2.], [-1., 1.]]); b = np.array([-3., 0.])
f = lambda v: sigma(W @ v + b)
Df = lambda v: np.diag(sigma(W @ v + b) * (1 - sigma(W @ v + b))) @ W
err_c = max(np.abs(numerical_jacobian(f, p) - Df(p)).max() for p in rng.normal(size=(5, 2)))
# Problem 8(c): gradient of the squared error of a logistic model
def L(w, x, y):  return (sigma(w @ x) - y) ** 2
def gradL(w, x, y):
    p = sigma(w @ x); return 2 * (p - y) * p * (1 - p) * x
errs = []
for _ in range(5):
    w, x = rng.normal(size=2), rng.normal(size=2); y = 1.0
    J = numerical_jacobian(lambda v: np.array([L(v, x, y)]), w)   # 1 x 2
    errs.append(np.abs(J.ravel() - gradL(w, x, y)).max())
err_g = max(errs)
print(f"Problem 7(a): largest abs error = {err_a:.2e}")
print(f"Problem 7(c): largest abs error = {err_c:.2e}")
print(f"Problem 8(c): largest abs error = {err_g:.2e}")
print("check of the hand values: Df(1,1) =\n", Df(np.array([1., 1.])), "\n det =", np.linalg.det(Df(np.array([1., 1.]))), "(3/16 =", 3 / 16, ")")
print("check of 8(c) hand value:", gradL(np.array([1, -.5]), np.array([1., 2.]), 1.0), "(expected [-0.25 -0.5])")

# --------------------------------------- (c) forward vs central differences
print("\n=== (c) finite-difference errors for u(x)=x^3 at x=1 ===")
u = lambda x: x ** 3
hs = 10.0 ** -np.arange(1, 13)
fwd = np.abs((u(1 + hs) - u(1)) / hs - 3)
cen = np.abs((u(1 + hs) - u(1 - hs)) / (2 * hs) - 3)
for h, a, c in zip(hs, fwd, cen):
    print(f"h = {h:.0e}   forward error = {a:.3e}   central error = {c:.3e}")
# slopes in the truncation regime h = 1e-1 .. 1e-5
m = slice(0, 5)
sf = np.polyfit(np.log10(hs[m]), np.log10(fwd[m]), 1)[0]
sc = np.polyfit(np.log10(hs[m]), np.log10(cen[m]), 1)[0]
print(f"fitted slopes for h in [1e-5, 1e-1]: forward {sf:.2f} (theory 1), central {sc:.2f} (theory 2)")
print("minimum forward error at h =", hs[fwd.argmin()], "; minimum central error at h =", hs[cen.argmin()])
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(hs, fwd, "o-", label="forward")
ax.loglog(hs, cen, "s-", label="central")
ax.loglog(hs, hs, "k--", lw=.7, label=r"$\propto h$")
ax.loglog(hs, hs ** 2, "k:", lw=.7, label=r"$\propto h^2$")
ax.set_xlabel("h"); ax.set_ylabel("absolute error"); ax.legend(); ax.grid(alpha=.3, which="both")
fig.savefig("hw3_fd_errors.png", dpi=150, bbox_inches="tight"); plt.close(fig)
