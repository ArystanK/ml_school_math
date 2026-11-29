import numpy as np

rng = np.random.default_rng(0)


def rref(A, tol=1e-10):
    """Return (R, pivots): the RREF of A and the list of pivot columns."""
    R = np.array(A, dtype=float)  # work on a copy of A
    m, n = R.shape
    pivots = []
    r = 0  # row where the next pivot will be placed
    for c in range(n):
        if r == m:
            break
        # partial pivoting: largest entry in column c among rows r, r+1, ...
        k = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[k, c]) < tol:
            R[r:, c] = 0.0  # no pivot in this column; clean rounding noise
            continue
        if k != r:
            R[[r, k]] = R[[k, r]]
        R[r] = R[r] / R[r, c]
        for i in range(m):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        pivots.append(c)
        r += 1
    return R, pivots


def rank(A, tol=1e-10):
    return len(rref(A, tol)[1])


def null_space_basis(A, tol=1e-10):
    """One basis vector per free variable (as in the proof of rank-nullity)."""
    R, pivots = rref(A, tol)
    n = R.shape[1]
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for f in free:
        v = np.zeros(n)
        v[f] = 1.0
        for i, p in enumerate(pivots):
            v[p] = -R[i, f]
        basis.append(v)
    return basis


def col_space_basis(A, tol=1e-10):
    """Pivot columns of the ORIGINAL matrix A."""
    A = np.array(A, dtype=float)
    _, pivots = rref(A, tol)
    return [A[:, p] for p in pivots]


if __name__ == "__main__":
    A = np.array([[1, 2, -1], [3, -1, 4]])
    R, piv = rref(A)
    print("RREF of the 2x3 example:\n", R, "\npivots:", piv)
    print("matches:", np.allclose(R, [[1, 0, 1], [0, 1, -1]]) and piv == [0, 1])

    F = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    R, piv = rref(F)
    print("RREF of F:\n", R, "\npivots:", piv)
    print("matches:", np.allclose(R, [[1, 0, -1], [0, 1, 2], [0, 0, 0]]))

    # 20 random 5x7 matrices
    ok_null = ok_rank_nullity = ok_rank = True
    for _ in range(20):
        M = rng.normal(size=(5, 7))
        N = null_space_basis(M)
        ok_null &= all(np.allclose(M @ v, 0) for v in N)
        ok_rank_nullity &= rank(M) + len(N) == 7
        ok_rank &= rank(M) == np.linalg.matrix_rank(M)
    print("A @ v ~ 0 for null space basis:", ok_null)
    print("rank + nullity == 7:", ok_rank_nullity)
    print("rank agrees with np.linalg.matrix_rank:", ok_rank)

    # a 6x8 matrix of rank 4
    B = rng.normal(size=(6, 4)) @ rng.normal(size=(4, 8))
    N = null_space_basis(B)
    C = col_space_basis(B)
    print("rank-4 matrix: rank =", rank(B), "| null space dim =", len(N),
          "| col space basis size =", len(C))
    print("null vectors are in the kernel:", all(np.allclose(B @ v, 0) for v in N))
    print("pivot columns have rank 4:", np.linalg.matrix_rank(np.column_stack(C)) == 4)
