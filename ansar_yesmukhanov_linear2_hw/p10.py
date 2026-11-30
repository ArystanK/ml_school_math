import numpy as np
import matplotlib

matplotlib.use("Agg")  # save to files instead of opening windows
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def make_image(m=200, n=300, noise=0.05):
    """sin(x) cos(y) + x/10 on an m x n grid, plus some noise."""
    x = np.linspace(0, 2 * np.pi, n)
    y = np.linspace(0, 2 * np.pi, m)
    X, Y = np.meshgrid(x, y)
    return np.sin(X) * np.cos(Y) + X / 10 + noise * rng.normal(size=(m, n))


def rank_k(U, s, Vt, k):
    """Best rank-k approximation A_k = sum of the first k terms sigma_i u_i v_i^T."""
    return (U[:, :k] * s[:k]) @ Vt[:k]


if __name__ == "__main__":
    A = make_image()
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    # singular values on a logarithmic scale
    plt.figure(figsize=(6, 4))
    plt.semilogy(np.arange(1, len(s) + 1), s, ".-")
    plt.xlabel("i")
    plt.ylabel("singular value $\\sigma_i$")
    plt.title("Singular values of the image")
    plt.tight_layout()
    plt.savefig("p10_singular_values.png", dpi=120)
    plt.close()
    print("first singular values:", np.round(s[:6], 3))
    print("sigma_4 / sigma_1 = %.4f, sigma_50 / sigma_1 = %.4f" % (s[3] / s[0], s[49] / s[0]))

    # rank-k approximations
    ks = [1, 5, 20, 50]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    axes[0].imshow(A, cmap="gray")
    axes[0].set_title("original")
    print("\n  k   ||A - A_k||_F   sqrt(sum of tail sigma^2)   storage ratio")
    for ax, k in zip(axes[1:], ks):
        Ak = rank_k(U, s, Vt, k)
        err = np.linalg.norm(A - Ak)
        tail = np.sqrt(np.sum(s[k:] ** 2))
        ratio = k * (m + n + 1) / (m * n)
        print(f"{k:3d}   {err:13.6f}   {tail:24.6f}   {ratio:13.4f}")
        ax.imshow(Ak, cmap="gray")
        ax.set_title(f"k = {k}")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("p10_approximations.png", dpi=120)
    plt.close()

    # spectral norm and Frobenius norm via singular values
    print("\n||A||_2 = %.6f, sigma_1 = %.6f" % (np.linalg.norm(A, 2), s[0]))
    print("||A||_F^2 = %.6f, sum sigma_i^2 = %.6f" % (np.linalg.norm(A) ** 2, np.sum(s ** 2)))
    print("||A||_2 == sigma_1:", np.isclose(np.linalg.norm(A, 2), s[0]))
    print("||A||_F^2 == sum sigma_i^2:", np.isclose(np.linalg.norm(A) ** 2, np.sum(s ** 2)))
