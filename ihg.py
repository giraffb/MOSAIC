import numpy as np
import pandas as pd
from scipy.integrate import trapezoid


def evaluate(model, baseline, steps=20, draws=512, seed=20261213):
    b = model.input_vector(baseline)
    if steps < 2 or draws < 2:
        raise ValueError("steps and draws must be >=2")
    h, k, _ = model.score(b[None, :])
    grid = np.linspace(0, 1, steps + 1)
    eligible = (
        (b >= 0.01)
        & (model.lo <= b)
        & (b <= model.hi)
        & ((model.hi - model.lo) > 1e-12)
    )
    audit = pd.DataFrame(
        dict(
            species=model.names, baseline=b, lo=model.lo, hi=model.hi, eligible=eligible
        )
    )
    if not eligible.any():
        raise ValueError("No eligible species")
    rows = []
    curves = []
    for j in np.flatnonzero(eligible):
        for d in (1, -1):
            if d == 1 and 2 * b[j] > 100:
                raise ValueError("Double abundance exceeds 100%")
            y = []
            for t in grid:
                a = b[j] * (1 + d * t)
                v = model.simulate(b, int(k[0]), [(j, a)], draws=draws, seed=seed)
                diff = model.score(v)[0] - h[0]
                y.append(diff)
                curves.append(
                    (
                        model.names[j],
                        d,
                        t,
                        a,
                        diff.mean(),
                        diff.std(ddof=1) / np.sqrt(draws),
                        not (model.lo[j] <= a <= model.hi[j]),
                        (v.sum(1) > 100.001).mean(),
                    )
                )
            y = np.array(y)
            if not np.allclose(y[0], 0, atol=1e-6):
                raise ValueError("Baseline mismatch")
            area = trapezoid(y, grid, axis=0)
            z = y.mean(axis=1)
            rows.append(
                (
                    model.names[j],
                    d,
                    b[j],
                    area.mean(),
                    area.std(ddof=1) / np.sqrt(draws),
                    z[-1],
                    z.max(),
                    grid[z.argmax()],
                    (z[1:] > 0).mean(),
                    trapezoid(z[:-1], grid[:-1]) / grid[-2],
                )
            )
    rank = pd.DataFrame(
        rows,
        columns="species direction baseline IHG MCSE endpoint peak peak_t positive_fraction IHG_without_last_interval".split(),
    )
    rank = rank.sort_values(
        ["direction", "IHG", "species"], ascending=[False, False, True]
    )
    rank["rank"] = rank.groupby("direction").cumcount() + 1
    return (
        rank,
        pd.DataFrame(
            curves,
            columns="species direction t abundance delta_H MCSE extrapolation fraction_total_gt100".split(),
        ),
        audit,
    )
