import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def inverse(A, tol=1e-14):
    """Gauss-Jordan: row reduce (A | I) and return the right block."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    M = np.hstack([A, np.eye(n)])
    for c in range(n):
        k = c + int(np.argmax(np.abs(M[c:, c])))  # partial pivoting
        if abs(M[k, c]) < tol:
            raise np.linalg.LinAlgError("matrix is singular")
        if k != c:
            M[[c, k]] = M[[k, c]]
        M[c] = M[c] / M[c, c]
        for i in range(n):
            if i != c:
                M[i] = M[i] - M[i, c] * M[c]
    return M[:, n:]


def dual_basis(P):
    """Rows r_1..r_n of P^{-1}: r_i b_j = delta_ij for the columns b_j of P."""
    return inverse(P)


def vandermonde(nodes):
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    V = np.zeros((n, n))
    for k in range(n):
        for j in range(n):
            V[k, j] = nodes[k] ** j
    return V


def lagrange_coeffs(nodes):
    """Columns = coefficient vectors of L_0..L_d in the monomial basis (= V^{-1})."""
    return inverse(vandermonde(nodes))


def horner(c, s):
    out = np.zeros_like(s, dtype=float)
    for coef in c[::-1]:
        out = out * s + coef
    return out


def interpolate(f, nodes):
    """Return p(t) = sum_k f(t_k) L_k(t).

    Nodes are rescaled to [-1, 1] first: the monomial Vandermonde matrix is
    far better conditioned there, and the polynomial is the same.
    """
    nodes = np.asarray(nodes, dtype=float)
    centre = (nodes.max() + nodes.min()) / 2
    half = (nodes.max() - nodes.min()) / 2
    C = lagrange_coeffs((nodes - centre) / half)
    coeffs = C @ f(nodes)
    return lambda t: horner(coeffs, (np.asarray(t, dtype=float) - centre) / half)


if __name__ == "__main__":
    # --- dual basis of a random invertible matrix ---
    P = rng.normal(size=(5, 5))
    R = dual_basis(P)
    G = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            G[i, j] = np.sum(R[i] * P[:, j])  # r_i b_j
    print("r_i b_j == identity:", np.allclose(G, np.eye(5)))
    x = rng.normal(size=5)
    rec = np.zeros(5)
    for i in range(5):
        rec += np.sum(R[i] * x) * P[:, i]  # (r_i x) b_i
    print("x == sum (r_i x) b_i:", np.allclose(rec, x))

    # --- Lagrange polynomials for the nodes -1, 0, 1 ---
    C = lagrange_coeffs([-1, 0, 1])
    print("\ncolumns of V^{-1} for nodes -1, 0, 1 (coefficients of 1, x, x^2):")
    print(np.round(C, 6))
    expected = np.array([[0, 1, 0], [-0.5, 0, 0.5], [0.5, -1, 0.5]])
    print("L_-1 = (x^2 - x)/2, L_0 = 1 - x^2, L_1 = (x^2 + x)/2:", np.allclose(C, expected))

    # --- interpolation ---
    t = np.linspace(-1, 1, 400)
    f1 = lambda s: np.sin(3 * s)
    p1 = interpolate(f1, np.linspace(-1, 1, 9))
    err1 = np.max(np.abs(p1(t) - f1(t)))
    print(f"\nsin(3t), 9 nodes on [-1,1]: max error = {err1:.2e}")

    t2 = np.linspace(-5, 5, 1000)
    f2 = lambda s: 1 / (1 + s ** 2)
    p2 = interpolate(f2, np.linspace(-5, 5, 21))
    err2 = np.max(np.abs(p2(t2) - f2(t2)))
    print(f"1/(1+t^2), 21 nodes on [-5,5]: max error = {err2:.2f} (f is at most 1)")
    print("max |p| =", np.max(np.abs(p2(t2))))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(t, f1(t), label="f = sin(3t)")
    axs[0].plot(t, p1(t), "--", label="interpolant")
    axs[0].plot(np.linspace(-1, 1, 9), f1(np.linspace(-1, 1, 9)), "ko", ms=4)
    axs[0].set_title("9 equally spaced nodes")
    axs[0].legend()
    axs[1].plot(t2, f2(t2), label="f = 1/(1+t^2)")
    axs[1].plot(t2, p2(t2), "--", label="interpolant")
    axs[1].plot(np.linspace(-5, 5, 21), f2(np.linspace(-5, 5, 21)), "ko", ms=4)
    axs[1].set_ylim(-2, 2)
    axs[1].set_title("21 equally spaced nodes: Runge's phenomenon")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig("p12_interpolation.png", dpi=110)
    print("saved p12_interpolation.png")
