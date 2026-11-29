import numpy as np
import matplotlib

matplotlib.use("Agg")  # save to files instead of opening windows
import matplotlib.pyplot as plt

# letter F, corners as given in the exercise
F_SHAPE = np.array([
    (0.2, 0.1), (0.4, 0.1), (0.4, 0.45), (0.65, 0.45), (0.65, 0.6),
    (0.4, 0.6), (0.4, 0.75), (0.8, 0.75), (0.8, 0.9), (0.2, 0.9),
])
SQUARE = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=float)


def grid_lines():
    """Grid lines inside the unit square, each as an array of 2 points."""
    lines = []
    for t in (0.25, 0.5, 0.75):
        lines.append(np.array([(t, 0), (t, 1)]))
        lines.append(np.array([(0, t), (1, t)]))
    return lines


def signed_area(P):
    """Shoelace formula; positive for counterclockwise corners."""
    k = len(P)
    s = 0.0
    for i in range(k):
        x1, y1 = P[i]
        x2, y2 = P[(i + 1) % k]
        s += x1 * y2 - x2 * y1
    return s / 2


def _draw(ax, A, title):
    ax.fill(*SQUARE.T, color="tab:blue", alpha=0.15)
    for g in grid_lines():
        ax.plot(*g.T, color="tab:blue", lw=0.8)
    ax.plot(*np.vstack([SQUARE, SQUARE[:1]]).T, color="tab:blue", lw=1.5)
    ax.fill(*F_SHAPE.T, color="tab:orange", alpha=0.8)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_title(title, fontsize=9)


def plot_transformation(A, axes=None, title=""):
    """Draw the unit square, a grid and the letter F, before and after A.

    A shape is an array P with one point per row, so its image is P @ A.T.
    """
    A = np.array(A, dtype=float)
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    else:
        fig = axes[0].figure
    ax0, ax1 = axes
    _draw(ax0, np.eye(2), "before")
    # after: transform everything
    ax1.fill(*(SQUARE @ A.T).T, color="tab:blue", alpha=0.15)
    for g in grid_lines():
        ax1.plot(*(g @ A.T).T, color="tab:blue", lw=0.8)
    sq = np.vstack([SQUARE, SQUARE[:1]]) @ A.T
    ax1.plot(*sq.T, color="tab:blue", lw=1.5)
    ax1.fill(*(F_SHAPE @ A.T).T, color="tab:orange", alpha=0.8)
    # images of e1 and e2
    ax1.annotate("", xy=A[:, 0], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="red"))
    ax1.annotate("", xy=A[:, 1], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="green"))
    ax1.set_aspect("equal")
    ax1.grid(alpha=0.3)
    ax1.axhline(0, color="k", lw=0.5)
    ax1.axvline(0, color="k", lw=0.5)
    ax1.set_title(f"after: {title}", fontsize=9)
    # same limits for both panels so they are comparable
    pts = np.vstack([SQUARE, SQUARE @ A.T, F_SHAPE @ A.T, F_SHAPE])
    lo = min(-0.2, pts.min() - 0.2)
    hi = max(1.2, pts.max() + 0.2)
    for ax in (ax0, ax1):
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    return fig


if __name__ == "__main__":
    mats = {
        "(a) stretch": np.array([[2, 0], [0, 1]]),
        "(b) rotation by 90 deg": np.array([[0, -1], [1, 0]]),
        "(c) reflection in x-axis": np.array([[1, 0], [0, -1]]),
        "(d) shear": np.array([[1, 1], [0, 1]]),
        "(e) singular [[1,2],[2,4]]": np.array([[1, 2], [2, 4]]),
        "(f) [[3,1],[1,2]]": np.array([[3, 1], [1, 2]]),
    }

    fig, axs = plt.subplots(len(mats), 2, figsize=(7, 3.4 * len(mats)))
    for (name, A), axes in zip(mats.items(), axs):
        plot_transformation(A, axes=axes, title=name)
    fig.tight_layout()
    fig.savefig("p06_gallery.png", dpi=110)
    print("saved p06_gallery.png")

    print("\nsigned area of the image of the unit square vs det(A):")
    for name, A in mats.items():
        area = signed_area(SQUARE @ A.T)
        det = np.linalg.det(A)
        print(f"{name:28s} area = {area:7.3f}   det = {det:7.3f}   equal: {np.isclose(area, det)}")
