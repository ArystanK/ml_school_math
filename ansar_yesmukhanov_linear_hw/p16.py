import time
import numpy as np

rng = np.random.default_rng(0)


def lu(A):
    """A = L @ U, no row swaps. Raises if a pivot is exactly zero."""
    U = np.array(A, dtype=float)
    n = U.shape[0]
    L = np.eye(n)
    for k in range(n - 1):
        if U[k, k] == 0:
            raise ZeroDivisionError("zero pivot: row swaps are needed")
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]       # multiplier
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]  # Schur complement step
    return L, np.triu(U)


def lu_pivot(A):
    """PA = LU with partial pivoting; returns P, L, U."""
    U = np.array(A, dtype=float)
    n = U.shape[0]
    L = np.zeros((n, n))
    P = np.eye(n)
    for k in range(n):
        j = k + int(np.argmax(np.abs(U[k:, k])))
        if j != k:
            U[[k, j]] = U[[j, k]]
            P[[k, j]] = P[[j, k]]
            L[[k, j], :k] = L[[j, k], :k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
    return P, L + np.eye(n), np.triu(U)


def solve_lu(L, U, b):
    """Solve L U x = b: forward substitution, then back substitution."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - L[i, :i] @ y[:i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def inverse_lu(A):
    """Inverse by solving A x = e_i for every column, using one LU."""
    L, U = lu(A)
    n = A.shape[0]
    return np.column_stack([solve_lu(L, U, np.eye(n)[:, i]) for i in range(n)])


def sherman_morrison(Ainv, u, v):
    """(A + u v^T)^{-1} from A^{-1}."""
    Au = Ainv @ u
    vA = v @ Ainv
    return Ainv - np.outer(Au, vA) / (1 + v @ Au)


if __name__ == "__main__":
    # --- LU on the example from the notes ---
    A = np.array([[2, 1, 1], [4, 3, 3], [8, 7, 9]])
    L, U = lu(A)
    print("L =\n", L, "\nU =\n", U)
    print("matches the notes:", np.allclose(L, [[1, 0, 0], [2, 1, 0], [4, 3, 1]])
          and np.allclose(U, [[2, 1, 1], [0, 1, 1], [0, 0, 2]]))
    print("solution of A x = (5, 13, 31):", solve_lu(L, U, np.array([5, 13, 31.0])))

    M = rng.normal(size=(6, 6))
    L, U = lu(M)
    print("L @ U == A for a random 6x6:", np.allclose(L @ U, M))

    # --- solver vs np.linalg.solve ---
    ok = True
    for _ in range(20):
        M = rng.normal(size=(8, 8)); b = rng.normal(size=8)
        L, U = lu(M)
        ok &= np.allclose(solve_lu(L, U, b), np.linalg.solve(M, b))
    print("solve_lu agrees with np.linalg.solve (20 random systems):", ok)

    # --- the bad pivot ---
    A = np.array([[1e-17, 1.0], [1.0, 1.0]]); b = np.array([1.0, 2.0])
    L, U = lu(A)
    print("\nA = [[1e-17, 1], [1, 1]], b = (1, 2)")
    print("no pivoting       :", solve_lu(L, U, b))
    P, Lp, Up = lu_pivot(A)
    print("partial pivoting  :", solve_lu(Lp, Up, P @ b))
    print("np.linalg.solve   :", np.linalg.solve(A, b))

    # --- Sherman-Morrison: add 100 rows one at a time ---
    X = rng.normal(size=(200, 50))
    new = rng.normal(size=(100, 50))

    t0 = time.perf_counter()
    Minv = inverse_lu(X.T @ X)
    for r in new:
        Minv = sherman_morrison(Minv, r, r)  # X^T X changes by r r^T
    t_sm = time.perf_counter() - t0

    X_final = np.vstack([X, new])
    t0 = time.perf_counter()
    Minv_scratch = inverse_lu(X_final.T @ X_final)
    t_scratch_once = time.perf_counter() - t0

    t0 = time.perf_counter()
    for k in range(1, 101):
        Xk = np.vstack([X, new[:k]])
        inverse_lu(Xk.T @ Xk)
    t_scratch_every = time.perf_counter() - t0

    print("\nSherman-Morrison result equals inverse from scratch:", np.allclose(Minv, Minv_scratch))
    print("max |difference|:", np.abs(Minv - Minv_scratch).max())
    print(f"one inverse from scratch (final matrix only): {t_scratch_once*1e3:8.1f} ms")
    print(f"100 updates by Sherman-Morrison (incl. 1st inverse): {t_sm*1e3:8.1f} ms")
    print(f"recomputing from scratch after every new row (100x): {t_scratch_every*1e3:8.1f} ms")
