from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from dataclasses import replace
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from abc_opt import Params, abc

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = range(20)
CAP = 20000
BASE = Params(max_iters=10000)

CRITERIA = [
    ("2000 ітерацій", replace(BASE, max_iters=2000)),
    ("5000 ітерацій", replace(BASE, max_iters=5000)),
    ("10000 ітерацій", BASE),
    ("20000 ітерацій", replace(BASE, max_iters=20000)),
    ("200000 обчислень f", replace(BASE, max_iters=None, max_evals=200000)),
    ("без покращення 25 іт.", replace(BASE, max_iters=CAP, stall_iters=25)),
    ("без покращення 50 іт.", replace(BASE, max_iters=CAP, stall_iters=50)),
    ("без покращення 100 іт.", replace(BASE, max_iters=CAP, stall_iters=100)),
    ("комбінований", replace(BASE, max_iters=10000, stall_iters=50, target=1e-6)),
]


def run_one(prm):
    return abc(prm)


def series(label, prm):
    with Pool(5) as pool:
        runs = pool.map(run_one, [replace(prm, seed=s) for s in SEEDS])
    b = np.array([r.best_f for r in runs])
    it = [r.iterations for r in runs]
    row = {
        "label": label,
        "best": float(b.min()),
        "mean": float(b.mean()),
        "std": float(b.std()),
        "worst": float(b.max()),
        "iters": float(np.mean(it)),
        "iters_min": int(min(it)),
        "iters_max": int(max(it)),
        "evals": float(np.mean([r.evaluations for r in runs])),
        "sec": float(np.mean([r.seconds for r in runs])),
        "reasons": {k: sum(r.stop_reason == k for r in runs) for k in {r.stop_reason for r in runs}},
    }
    print(f"{label:26s} best {row['best']:.3g} mean {row['mean']:.3g}±{row['std']:.3g} "
          f"iters {row['iters']:.0f} ({row['iters_min']}-{row['iters_max']}) {row['sec']:.2f}s {row['reasons']}",
          flush=True)
    return row, runs


def exp_base():
    row, runs = series("база", BASE)
    seed = int(np.argmin([r.best_f for r in runs]))
    best = runs[seed]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s, r in enumerate(runs):
        if s != seed:
            ax.plot(np.arange(1, len(r.history) + 1), r.history, lw=0.8, alpha=.45)
    ax.plot(np.arange(1, len(best.history) + 1), best.history, c="black", lw=2, label=f"seed {seed} (найкращий запуск)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ітерація + 1")
    ax.set_ylabel("f (best-so-far)")
    ax.set_title(f"Класичний ABC, функція Захарова (d = {BASE.dim}), {len(runs)} запусків")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "base.png", dpi=130)
    plt.close(fig)
    return {
        "row": row,
        "runs": [{"seed": s, "best_f": r.best_f, "f0": r.history[0], "f100": r.history[100],
                  "f1000": r.history[1000]} for s, r in zip(SEEDS, runs)],
        "best_seed": seed,
        "best_x": best.best_x.tolist(),
        "best_f": best.best_f,
    }


def exp_stop():
    rows = [series(label, prm)[0] for label, prm in CRITERIA]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    marks = [("без покращення 25 іт.", "o"), ("без покращення 50 іт.", "s")]
    for s, c in zip((0, 1, 2), ("C0", "C1", "C2")):
        full = abc(replace(BASE, seed=s, max_iters=CAP))
        ax.plot(np.arange(100, len(full.history)), full.history[100:], c=c, lw=1.2, label=f"seed {s}")
        for label, m in marks:
            prm = dict(CRITERIA)[label]
            r = abc(replace(prm, seed=s))
            if r.stop_reason == "stall":
                ax.plot(r.iterations, r.best_f, m, c=c, mec="black", ms=8)
    for label, m in marks:
        ax.plot([], [], m, c="white", mec="black", label=f"зупинка: {label}")
    for t in (2000, 5000, 10000):
        ax.axvline(t, c="gray", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("ітерація (показано з 100-ї)")
    ax.set_ylabel("f (best-so-far)")
    ax.set_title("Моменти зупинки (пунктир: 2000, 5000, 10000 ітерацій)")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "stop.png", dpi=130)
    plt.close(fig)
    return rows


def main():
    which = sys.argv[1:] or ["base", "stop"]
    path = OUT / "report_data.json"
    data = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    data["setup"] = {"sources": BASE.sources, "limit": BASE.sources * BASE.dim, "dim": BASE.dim,
                     "iterations": BASE.max_iters, "runs": len(SEEDS), "cap": CAP}
    for name in which:
        print(f"== {name}", flush=True)
        data[name] = {"base": exp_base, "stop": exp_stop}[name]()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
