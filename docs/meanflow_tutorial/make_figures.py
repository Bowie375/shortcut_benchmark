"""Create the tutorial's original, vector-format teaching illustrations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    out = Path(__file__).with_name("figures")
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    blue, teal, orange, purple = "#244B70", "#007F79", "#D57026", "#8B5796"

    fig, ax = plt.subplots(figsize=(6.5, 3.5), constrained_layout=True)
    tau = np.linspace(0, 1, 300)
    angle = np.pi / 2 * (tau - 1)
    ax.plot(np.cos(angle), np.sin(angle), color=blue, lw=2.3, label="Exact ODE trajectory")
    ax.annotate("", xy=(0, -1), xytext=(1, 0),
                arrowprops={"arrowstyle": "->", "color": teal, "lw": 2.2})
    ax.annotate("", xy=(1, -np.pi / 2), xytext=(1, 0),
                arrowprops={"arrowstyle": "->", "color": purple, "lw": 1.7, "linestyle": "--"})
    ax.scatter([1, 0, 1], [0, -1, -np.pi / 2], c=[orange, teal, purple], zorder=4, s=30)
    ax.text(1.04, 0.01, r"$z_1=(1,0)$", va="bottom")
    ax.text(0.06, -1.11, r"$z_0=(0,-1)$", ha="left", va="top")
    ax.text(1.04, -np.pi / 2, "One Euler step", va="center")
    ax.text(0.23, -0.27, "Exact displacement\nfrom average velocity", color=teal, ha="center")
    ax.text(1.03, -0.65, "Backward\ntangent step", color=purple)
    ax.set(xlabel=r"$z^{(1)}$", ylabel=r"$z^{(2)}$", xlim=(-0.4, 1.7), ylim=(-1.75, 0.25))
    ax.set_aspect("equal")
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(out / "velocity_geometry.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), constrained_layout=True)
    t = np.linspace(0, 1, 400)
    std = np.sqrt(4 * (1 - t)**2 + t**2)
    axes[0].plot(t, std, color=blue, lw=2, label="Exact marginal ODE")
    axes[0].plot(t, t, color=purple, ls="--", lw=1.6, label="One Euler step")
    axes[0].plot([0, 1], [2, 1], color=teal, ls=":", lw=2, label="MeanFlow endpoint jump")
    axes[0].scatter([0, 1, 0], [2, 1, 0], c=[teal, orange, purple], zorder=5, s=20)
    axes[0].set(xlabel=r"$t$ (generation: 1 to 0)", ylabel=r"State for $z_1=1$", ylim=(-0.12, 2.35))
    axes[0].legend(frameon=False, fontsize=7.6, loc="upper right")
    x = np.linspace(-6, 6, 500)
    def normal(values, sigma):
        return np.exp(-0.5 * (values / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
    axes[1].plot(x, normal(x, 1), color=orange, label=r"Prior: $\mathcal{N}(0,1)$")
    axes[1].plot(x, normal(x, 2), color=teal, lw=2, label=r"Target / exact map: $\mathcal{N}(0,4)$")
    axes[1].axvline(0, color=purple, ls="--", ymax=0.85)
    axes[1].annotate("Euler: all outputs at zero", (0, 0.31), (0.5, 0.36), fontsize=7.7,
                     arrowprops={"arrowstyle": "->", "color": purple})
    axes[1].set(xlabel="Image coordinate (scalar example)", ylabel="Density", ylim=(0, 0.47))
    axes[1].legend(frameon=False, fontsize=7.2, loc="upper left")
    fig.savefig(out / "gaussian_example.pdf")
    plt.close(fig)

    rng = np.random.default_rng(7)
    n = 500_000
    times = 1 / (1 + np.exp(-rng.normal(-2, 2, (2, n))))
    original_gap = np.abs(times[0] - times[1])
    bounds = np.array([1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0])
    project_gap = rng.choice(bounds, n) * rng.uniform(0.5, 1, n)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), constrained_layout=True)
    edges = np.linspace(-4, 0, 100)
    for gap, label, color in [(original_gap, "Original CIFAR sampler", blue),
                              (project_gap, "Project: equal-probability bins", teal)]:
        hist, _ = np.histogram(np.log10(gap), bins=edges)
        density = hist / n / np.diff(edges)
        axes[0].plot(10**((edges[:-1] + edges[1:]) / 2), density, label=label, color=color)
    axes[0].axvline(1 / 32, color="0.4", ls=":", lw=1)
    axes[0].axvline(1 / 64, color=purple, ls="--", lw=1)
    axes[0].text(1 / 64 * 0.95, 1.38, "64-NFE gap", rotation=90, ha="right", va="top", fontsize=7)
    axes[0].set(xscale="log", xlabel=r"Nonzero gap $h=t-r$", ylabel=r"Probability density per $\log_{10}h$",
                xlim=(1e-4, 1), ylim=(0, 1.6))
    axes[0].legend(frameon=False, fontsize=7.3, loc="upper left")
    axes[1].hist(np.maximum(times[0], times[1]), bins=50, density=True, histtype="step",
                 color=blue, lw=1.7, label="Original: ordered maximum")
    axes[1].axhline(1, color=teal, lw=1.7, label="Project: uniform")
    axes[1].set(xlabel=r"Time $t$ for diagonal ($r=t$) examples", ylabel="Density", xlim=(0, 1))
    axes[1].legend(frameon=False, fontsize=7.4)
    fig.savefig(out / "time_sampling.pdf")
    plt.close(fig)

    # Pedagogical curriculum, not a reconstruction of the measured project gates.
    x = np.linspace(0, 1, 101)
    uniform = np.full((5, len(x)), 0.2)
    staged = np.empty_like(uniform)
    for i, progress in enumerate(x):
        level = min(4, int(progress * 5))
        staged[:, i] = 0.04
        staged[:level + 1, i] += 0.8 / (level + 1)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), constrained_layout=True)
    for ax, weights, title in zip(axes, [uniform, staged], ["Fixed distribution", "Illustrative staged curriculum"]):
        im = ax.imshow(weights, origin="lower", aspect="auto", vmin=0, vmax=0.84,
                       extent=[0, 1, -0.5, 4.5], cmap="YlGnBu")
        ax.set(xlabel="Fraction of training completed", title=title,
               yticks=range(5), yticklabels=["Shortest", "Short", "Medium", "Long", "Longest"])
    fig.colorbar(im, ax=axes, shrink=0.82, label="Sampling probability")
    fig.savefig(out / "curriculum_illustration.pdf")
    plt.close(fig)
    print(f"Wrote four original vector figures to {out}")


if __name__ == "__main__":
    main()
