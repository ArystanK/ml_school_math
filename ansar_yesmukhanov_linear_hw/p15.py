import time
import numpy as np

rng = np.random.default_rng(0)


def rank_one(u, v, w):
    return np.einsum("i,j,k->ijk", u, v, w)


if __name__ == "__main__":
    # --- reshaping and unfoldings ---
    T = np.arange(24).reshape(2, 3, 4)
    flat = T.reshape(-1)
    ok = all(T[i, j, k] == flat[12 * i + 4 * j + k]
             for i in range(2) for j in range(3) for k in range(4))
    print("T[i,j,k] == T.reshape(-1)[12i + 4j + k]:", ok)
    U1 = T.reshape(2, 12)
    U2 = T.transpose(1, 0, 2).reshape(3, 8)
    U3 = T.transpose(2, 0, 1).reshape(4, 6)
    print("unfolding 2x12:", U1.shape, "rank", np.linalg.matrix_rank(U1))
    print("unfolding 3x8 :", U2.shape, "rank", np.linalg.matrix_rank(U2))
    print("unfolding 4x6 :", U3.shape, "rank", np.linalg.matrix_rank(U3))

    # --- the operations of the einsum table ---
    A = rng.normal(size=(4, 5)); B = rng.normal(size=(5, 3))
    M = rng.normal(size=(4, 4)); x = rng.normal(size=4); y = rng.normal(size=4)
    print("\nmatrix product :", np.allclose(np.einsum("ij,jk->ik", A, B), A @ B))
    print("trace          :", np.isclose(np.einsum("ii->", M), np.trace(M)))
    print("dot product    :", np.isclose(np.einsum("i,i->", x, y), x @ y))
    print("outer product  :", np.allclose(np.einsum("i,j->ij", x, y), np.outer(x, y)))
    print("transpose      :", np.allclose(np.einsum("ij->ji", A), A.T))
    print("bilinear form  :", np.isclose(np.einsum("i,ij,j->", x, M, y), x @ M @ y))

    # --- batch of 100 matrices ---
    As = rng.normal(size=(100, 4, 4)); Bs = rng.normal(size=(100, 4, 4))
    t0 = time.perf_counter()
    tr_e = np.einsum("bii->b", As)
    pr_e = np.einsum("bij,bjk->bik", As, Bs)
    t_ein = time.perf_counter() - t0
    t0 = time.perf_counter()
    tr_l = np.array([np.trace(As[b]) for b in range(100)])
    pr_l = np.array([As[b] @ Bs[b] for b in range(100)])
    t_loop = time.perf_counter() - t0
    print("\nbatched traces equal :", np.allclose(tr_e, tr_l))
    print("batched products equal:", np.allclose(pr_e, pr_l))
    print(f"einsum: {t_ein*1e3:.3f} ms, python loop: {t_loop*1e3:.3f} ms")

    # --- Kronecker product ---
    A = rng.normal(size=(3, 4)); B = rng.normal(size=(2, 5)); X = rng.normal(size=(4, 5))
    lhs = (A @ X @ B.T).reshape(-1)
    rhs = np.kron(A, B) @ X.reshape(-1)
    print("\n(A X B^T).reshape(-1) == kron(A,B) @ X.reshape(-1):", np.allclose(lhs, rhs))
    n = 100
    print("entries stored by kron(A, B) for 100x100 A, B:", (n * n) * (n * n))
    print("entries of A, B, X, A X B^T stored directly   :", 4 * n * n)
    print("multiplications: via kron (10^4 x 10^4 matrix times vector) =", (n * n) ** 2,
          "; directly (two 100x100 products) =", 2 * n ** 3)

    # --- rank-one tensors ---
    u, v, w = rng.normal(size=3), rng.normal(size=4), rng.normal(size=5)
    R1 = rank_one(u, v, w)
    uv = np.outer(u, v)
    print("\nrank_one shape:", R1.shape)
    print("slice T[:, :, k] == w[k] * u v^T for all k:",
          all(np.allclose(R1[:, :, k], w[k] * uv) for k in range(5)))
