import numpy as np
import matplotlib

matplotlib.use("Agg")  # save to files instead of opening windows
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def pca_eig(X):
    """Principal directions (columns, decreasing order) and variances from the covariance matrix."""
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / len(X)
    lam, Q = np.linalg.eigh(S)  # increasing order
    return lam[::-1], Q[:, ::-1]


def pca_svd(X):
    """The same from the SVD of the centered data: lambda_i = sigma_i^2 / N."""
    Xc = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return s ** 2 / len(X), Vt.T


def align_signs(Q, ref):
    """Flip the columns of Q so that each one points the same way as the column of ref."""
    return Q * np.sign(np.sum(Q * ref, axis=0))


if __name__ == "__main__":
    N = 500
    C = np.array([[3.0, 1.5], [1.5, 1.0]])  # covariance matrix
    X = rng.multivariate_normal([2, -1], C, size=N)
    mean = X.mean(axis=0)
    Xc = X - mean

    # 1. eigenvectors of the covariance matrix vs right singular vectors
    lam, Q = pca_eig(X)
    lam_svd, V = pca_svd(X)
    V = align_signs(V, Q)
    print("eigenvalues of S:      ", lam)
    print("sigma_i^2 / N:         ", lam_svd)
    print("eigenvectors == right singular vectors (up to sign):", np.allclose(Q, V))
    print("lambda_i == sigma_i^2 / N:", np.allclose(lam, lam_svd))
    lam_C, Q_C = np.linalg.eigh(C)
    lam_C, Q_C = lam_C[::-1], align_signs(Q_C[:, ::-1], Q)
    print("eigenvalues of the true C:", lam_C)
    print("principal directions of the data:\n", Q)
    print("eigenvectors of C:\n", Q_C)
    print("max |difference| of directions: %.4f" % np.abs(Q - Q_C).max())

    # 2. data with the principal directions, scaled by sqrt(lambda_i)
    plt.figure(figsize=(5.5, 5))
    plt.scatter(X[:, 0], X[:, 1], s=8, alpha=0.4)
    for i, color in enumerate(["tab:red", "tab:green"]):
        d = np.sqrt(lam[i]) * Q[:, i]
        plt.arrow(*mean, *d, color=color, width=0.03, length_includes_head=True)
    plt.axis("equal")
    plt.title("Data and principal directions (scaled by $\\sqrt{\\lambda_i}$)")
    plt.tight_layout()
    plt.savefig("p11_data_pc.png", dpi=120)
    plt.close()
    print("\nproportion of variance explained by PC1: %.4f" % (lam[0] / lam.sum()))

    # 3. projection on the first principal component, reconstruction error
    q1 = Q[:, 0]
    scores = Xc @ q1  # coordinates along q1
    Xrec = mean + np.outer(scores, q1)
    err = np.mean(np.sum((X - Xrec) ** 2, axis=1))
    print("average reconstruction error: %.6f, lambda_2: %.6f" % (err, lam[1]))
    print("error == lambda_2:", np.isclose(err, lam[1]))
    plt.figure(figsize=(5.5, 5))
    plt.scatter(X[:, 0], X[:, 1], s=8, alpha=0.25, label="data")
    plt.scatter(Xrec[:, 0], Xrec[:, 1], s=8, color="tab:red", label="projection on PC1")
    plt.axis("equal")
    plt.legend()
    plt.tight_layout()
    plt.savefig("p11_projection.png", dpi=120)
    plt.close()

    # 4. 500 points close to a 2-dimensional subspace of R^10
    Y = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
    Y = Y + 0.05 * rng.normal(size=(500, 10))  # small noise
    lam10, _ = pca_eig(Y)
    print("\neigenvalues of the 10-dimensional covariance matrix:\n", np.round(lam10, 5))
    print("variance explained by the first two components: %.5f" % (lam10[:2].sum() / lam10.sum()))
    plt.figure(figsize=(6, 4))
    plt.semilogy(np.arange(1, 11), lam10, "o-")
    plt.xlabel("i")
    plt.ylabel("eigenvalue $\\lambda_i$")
    plt.title("Eigenvalues of the covariance matrix (R^10 data)")
    plt.tight_layout()
    plt.savefig("p11_eigenvalues.png", dpi=120)
    plt.close()
