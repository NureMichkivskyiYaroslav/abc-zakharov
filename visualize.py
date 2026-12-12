from __future__ import annotations

import argparse

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm

from abc_opt import HIGH, LOW, Params, abc, zakharov


def record(prm):
    frames = []

    def cb(t, x, best_x, best_f):
        frames.append((t, x.copy(), best_x.copy(), best_f))

    abc(prm, callback=cb)
    return frames


def build(frames, prm):
    fig, (ax, ax_c) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    g = np.linspace(LOW, HIGH, 300)
    X, Y = np.meshgrid(g, g)
    Z = zakharov(np.stack([X.ravel(), Y.ravel()], axis=1)).reshape(X.shape)
    hm = ax.pcolormesh(X, Y, Z + 1e-3, norm=LogNorm(), cmap="viridis", shading="auto")
    ax.contour(X, Y, Z, levels=np.logspace(-1, 4, 11), colors="white", linewidths=0.4, alpha=.6)
    fig.colorbar(hm, ax=ax, fraction=0.046, label="f(x1, x2)")
    ax.plot(0, 0, "w*", ms=14, mec="black", label="мінімум (0, 0)")
    ax.set_xlim(LOW, HIGH)
    ax.set_ylim(LOW, HIGH)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    path, = ax.plot([], [], "-", c="red", lw=1.2, label="траєкторія найкращого джерела")
    dots, = ax.plot([], [], "o", c="orange", mec="black", ms=6, label="джерела їжі")
    gb, = ax.plot([], [], "X", c="red", mec="white", ms=12, label="найкраще джерело")
    ax.legend(loc="upper right", fontsize=8)

    its = [f[0] for f in frames]
    hist = [max(f[3], 1e-30) for f in frames]
    ax_c.set_yscale("log")
    ax_c.set_xlim(0, its[-1])
    ax_c.set_ylim(min(hist) / 3, max(hist) * 3)
    ax_c.set_xlabel("ітерація")
    ax_c.set_ylabel("f (best-so-far)")
    ax_c.set_title("Збіжність")
    ax_c.grid(alpha=.3, which="both")
    line, = ax_c.plot([], [], lw=2)
    title = fig.suptitle("")
    best_path = np.array([f[2] for f in frames])

    def update(k):
        t, x, bx, bf = frames[k]
        dots.set_data(x[:, 0], x[:, 1])
        gb.set_data([bx[0]], [bx[1]])
        path.set_data(best_path[:k + 1, 0], best_path[:k + 1, 1])
        line.set_data(its[:k + 1], hist[:k + 1])
        ax.set_title(f"Ітерація {t}")
        title.set_text(f"ABC, функція Захарова (d = 2), SN = {prm.sources}: "
                       f"f = {bf:.3e}, x = ({bx[0]:.4f}, {bx[1]:.4f})")
        return dots,

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, update


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--gif")
    ap.add_argument("--png")
    ap.add_argument("--frame", type=int, default=-1)
    ap.add_argument("--interval", type=int, default=200)
    a = ap.parse_args()

    if a.gif or a.png:
        matplotlib.use("Agg")
    prm = Params(dim=2, sources=a.sources, max_iters=a.iterations, seed=a.seed)
    frames = record(prm)
    fig, update = build(frames, prm)
    if a.png:
        update(a.frame if a.frame >= 0 else len(frames) - 1)
        fig.savefig(a.png, dpi=110)
        return
    anim = FuncAnimation(fig, update, frames=len(frames), interval=a.interval, repeat=False)
    if a.gif:
        anim.save(a.gif, writer=PillowWriter(fps=max(1, 1000 // a.interval)), dpi=70)
    else:
        plt.show()


if __name__ == "__main__":
    main()
