import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def part_a():
    t = np.linspace(0, 2 * np.pi, 1000)
    plt.figure(figsize=(5, 5))
    plt.plot(np.cos(t), np.sin(t), label="l2")
    plt.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], label="l1")
    plt.plot([1, 1, -1, -1, 1], [-1, 1, 1, -1, -1], label="l_inf")
    plt.gca().set_aspect("equal")
    plt.legend()
    plt.savefig("norms.png")
    plt.close()

    theta = np.arange(10000) * 2 * np.pi / 10000
    u = np.column_stack([np.cos(theta), np.sin(theta)])
    n1 = np.abs(u).sum(axis=1)
    ninf = np.abs(u).max(axis=1)

    print("l1 norm:", n1.min(), n1.max(), "expected 1 and", np.sqrt(2))
    print("l_inf norm:", ninf.min(), ninf.max(), "expected", 1 / np.sqrt(2), "and 1")


def numerical_jacobian(F, x, h=1e-6):
    x = np.array(x, dtype=float)
    m = len(np.atleast_1d(F(x)))
    J = np.zeros((m, len(x)))
    for j in range(len(x)):
        e = np.zeros(len(x))
        e[j] = h
        J[:, j] = (np.atleast_1d(F(x + e)) - np.atleast_1d(F(x - e))) / (2 * h)
    return J


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


def F7a(v):
    x, y = v
    return np.array([x + y**2, x * y])


def DF7a(v):
    x, y = v
    return np.array([[1, 2 * y], [y, x]])


W = np.array([[1.0, 2.0], [-1.0, 1.0]])
b = np.array([-3.0, 0.0])


def f7c(x):
    return sigmoid(W @ x + b)


def Df7c(x):
    s = sigmoid(W @ x + b)
    return np.diag(s * (1 - s)) @ W


def L8c(w, x, y):
    return (sigmoid(w @ x) - y) ** 2


def grad8c(w, x, y):
    p = sigmoid(w @ x)
    return 2 * (p - y) * p * (1 - p) * x


def part_b():
    err = 0
    for _ in range(5):
        p = rng.normal(size=2)
        err = max(err, np.abs(numerical_jacobian(F7a, p) - DF7a(p)).max())
    print("7(a) max error:", err)

    err = 0
    for _ in range(5):
        p = rng.normal(size=2)
        err = max(err, np.abs(numerical_jacobian(f7c, p) - Df7c(p)).max())
    print("7(c) max error:", err)

    err = 0
    for _ in range(5):
        w = rng.normal(size=2)
        x = rng.normal(size=2)
        num = numerical_jacobian(lambda v: L8c(v, x, 1.0), w)[0]
        err = max(err, np.abs(num - grad8c(w, x, 1.0)).max())
    print("8(c) max error:", err)

    print("grad at w=(1,-0.5), x=(1,2):", grad8c(np.array([1, -0.5]), np.array([1.0, 2.0]), 1.0))


def part_c():
    u = lambda x: x**3
    hs = 10.0 ** -np.arange(1, 13)
    fwd = np.abs((u(1 + hs) - u(1)) / hs - 3)
    cen = np.abs((u(1 + hs) - u(1 - hs)) / (2 * hs) - 3)

    for h, a, c in zip(hs, fwd, cen):
        print(h, a, c)

    plt.figure()
    plt.loglog(hs, fwd, "o-", label="forward")
    plt.loglog(hs, cen, "s-", label="central")
    plt.xlabel("h")
    plt.ylabel("error")
    plt.legend()
    plt.savefig("fd_errors.png")
    plt.close()


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()