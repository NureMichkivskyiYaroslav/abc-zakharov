from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

LOW, HIGH = -5.0, 10.0
DIM = 25


def zakharov(x):
    x = np.atleast_2d(x)
    i = np.arange(1, x.shape[1] + 1)
    s = (0.5 * i * x).sum(axis=1)
    return (x ** 2).sum(axis=1) + s ** 2 + s ** 4


@dataclass
class Params:
    dim: int = DIM
    sources: int = 20
    limit: int | None = None
    max_iters: int | None = 5000
    max_evals: int | None = None
    stall_iters: int | None = None
    target: float | None = None
    seed: int = 0


@dataclass
class Result:
    best_x: np.ndarray
    best_f: float
    iterations: int
    evaluations: int
    seconds: float
    history: list = field(default_factory=list)
    stop_reason: str = ""


def fitness(fx):
    return np.where(fx >= 0, 1.0 / (1.0 + fx), 1.0 + np.abs(fx))


def abc(prm: Params, f=zakharov, callback=None) -> Result:
    rng = np.random.default_rng(prm.seed)
    sn, d = prm.sources, prm.dim
    limit = prm.limit or sn * d
    t0 = time.perf_counter()

    x = rng.uniform(LOW, HIGH, (sn, d))
    fx = f(x)
    trials = np.zeros(sn, dtype=int)
    evals = sn
    g = int(np.argmin(fx))
    best_x, best_f = x[g].copy(), float(fx[g])
    history = [best_f]
    last_gain = 0
    if callback:
        callback(0, x, best_x, best_f)

    def try_move(i):
        nonlocal evals
        k = rng.integers(sn - 1)
        k += k >= i
        j = rng.integers(d)
        v = x[i].copy()
        v[j] = np.clip(x[i, j] + rng.uniform(-1, 1) * (x[i, j] - x[k, j]), LOW, HIGH)
        fv = float(f(v)[0])
        evals += 1
        if fv < fx[i]:
            x[i], fx[i], trials[i] = v, fv, 0
        else:
            trials[i] += 1

    reason, t = "max_iters", 0
    while True:
        t += 1
        for i in range(sn):
            try_move(i)

        fit = fitness(fx)
        p = fit / fit.sum()
        for i in rng.choice(sn, size=sn, p=p):
            try_move(i)

        s = int(np.argmax(trials))
        if trials[s] > limit:
            x[s] = rng.uniform(LOW, HIGH, d)
            fx[s] = f(x[s])[0]
            trials[s] = 0
            evals += 1

        g = int(np.argmin(fx))
        if fx[g] < best_f:
            last_gain = t
            best_x, best_f = x[g].copy(), float(fx[g])
        history.append(best_f)
        if callback:
            callback(t, x, best_x, best_f)

        if prm.target is not None and best_f <= prm.target:
            reason = "target"
            break
        if prm.stall_iters is not None and t - last_gain >= prm.stall_iters:
            reason = "stall"
            break
        if prm.max_evals is not None and evals >= prm.max_evals:
            reason = "max_evals"
            break
        if prm.max_iters is not None and t >= prm.max_iters:
            reason = "max_iters"
            break

    return Result(best_x, best_f, t, evals, time.perf_counter() - t0, history, reason)
