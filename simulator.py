from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, log_ndtr, ndtri_exp
import networkx as nx

ROOT = Path(__file__).resolve().parent


class FrozenSimulator:
    def __init__(
        self,
        model_dir=ROOT / "model",
        bounds=ROOT / "model" / "training_bounds.csv",
        seed=20261213,
        fold=1.5,
    ):
        model_dir = Path(model_dir).resolve()
        from predict import FrozenK2

        torch.set_num_threads(1)
        self.m = FrozenK2(
            torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True)
        ).eval()
        self.names = json.loads(
            (model_dir / "manifest.json").read_text(encoding="utf-8")
        )["species"]
        with np.load(model_dir / "preprocessing.npz") as p:
            self.scale, self.mu, self.sd = [
                p[k].astype(float) for k in ("scale", "mean", "sd")
            ]
        df = pd.read_csv(bounds).set_index("species").loc[self.names]
        self.lo = df.q05_percent.to_numpy()
        self.hi = df.q95_percent.to_numpy()
        self.ix = self.m.indexes.numpy()
        self.mask = self.m.mask.numpy().astype(bool)
        self.pa = [self.ix[j, self.mask[j]] for j in range(90)]
        self.dw = self.m.detect_weight.numpy().astype(float)
        self.di = self.m.detect_intercept.numpy().astype(float)
        self.pw = self.m.positive_weight.numpy().astype(float)
        self.pi = self.m.positive_intercept.numpy().astype(float)
        self.ps = self.m.log_scale.clamp(-2, 1.5).exp().numpy().astype(float)
        self.pm = self.m.positive_mean.numpy().astype(float)
        self.pd = self.m.positive_sd.numpy().astype(float)
        self.upper = self.m.upper.numpy().astype(float)
        self.G = nx.DiGraph()
        self.G.add_nodes_from(range(90))
        self.G.add_edges_from((int(i), j) for j in range(90) for i in self.pa[j])
        self.order = list(nx.topological_sort(self.G))
        self.seed = int(seed)
        self.fold = float(fold)
        if not np.isfinite(self.fold) or self.fold <= 1:
            raise ValueError("fold must be >1")

    def transform(self, b):
        return (np.log1p(b / self.scale) - self.mu) / self.sd

    def input_vector(self, profile):
        b = np.asarray(profile, dtype=float)
        if (
            b.shape != (90,)
            or not np.isfinite(b).all()
            or (b < 0).any()
            or (b > 100).any()
            or b.sum() > 100.001
        ):
            raise ValueError(
                "Expected 90 finite relative abundances in percent, sum <=100"
            )
        if not b.any():
            raise ValueError("All-zero profile not supported for modulation")
        return b

    @torch.no_grad()
    def score(self, v):
        v = np.atleast_2d(v)
        h = []
        k = []
        ll = []
        for start in range(0, len(v), 256):
            raw = torch.tensor(v[start : start + 256], dtype=torch.float32)
            x = torch.tensor(
                self.transform(v[start : start + 256]), dtype=torch.float32
            )
            q, _, features = self.m.network(x, raw)
            mode = q.argmax(1)
            z = self.m.health(features).squeeze(-1)
            h.extend(z.gather(1, mode[:, None]).squeeze(1).numpy())
            k.extend(mode.numpy())
            ll.extend(self.m.components(x, raw)[0].mean(2).numpy())
        return np.array(h), np.array(k), np.array(ll)

    def simulate(self, b, k, actions, method="dag", draws=512, seed=None):
        if method not in ("direct", "onehop", "dag"):
            raise ValueError("Invalid method")
        if draws < 1:
            raise ValueError("draws must be positive")
        v = np.tile(b, (draws, 1))
        direct = set()
        for j, value in actions:
            if (
                j in direct
                or not 0 <= j < 90
                or not np.isfinite(value)
                or not 0 <= value <= 100
            ):
                raise ValueError("Invalid or duplicate intervention")
            v[:, j] = value
            direct.add(j)
        if not direct or method == "direct":
            return v
        x = self.transform(v)
        initial = x.copy()
        xb = self.transform(b)
        l0 = self.di[k] + np.sum(xb[self.ix] * self.dw[k] * self.mask, axis=1)
        loc0 = self.pi[k] + np.sum(xb[self.ix] * self.pw[k] * self.mask, axis=1)
        p0 = expit(l0)
        s = self.ps[k]
        rng = np.random.default_rng(self.seed if seed is None else seed)
        u = rng.random((draws, 90))
        ud = np.where(b > 0, (1 - p0) + u * p0, u * (1 - p0))
        logu = np.log(np.maximum(rng.random((draws, 90)), 1e-300))
        present = b > 0
        z = (np.log(np.maximum(b, 1e-30)) - self.pm) / self.pd
        logu[:, present] = np.minimum(
            log_ndtr((z[present] - loc0[present]) / s[present])
            - log_ndtr((self.upper[present] - loc0[present]) / s[present]),
            -1e-12,
        )
        for j in self.order:
            if j in direct or not len(self.pa[j]):
                continue
            delta = (initial if method == "onehop" else x)[:, self.pa[j]] - xb[
                self.pa[j]
            ]
            changed = np.any(np.abs(delta) > 1e-10, axis=1)
            if not changed.any():
                continue
            pr = expit(l0[j] + delta @ self.dw[k, j, self.mask[j]])
            loc = loc0[j] + delta @ self.pw[k, j, self.mask[j]]
            zz = loc + s[j] * ndtri_exp(
                np.minimum(logu[:, j] + log_ndtr((self.upper[j] - loc) / s[j]), -1e-12)
            )
            val = np.exp(np.clip(zz * self.pd[j] + self.pm[j], -60, np.log(100)))
            val = np.where(
                ud[:, j] > 1 - pr,
                np.clip(
                    val,
                    min(self.lo[j], b[j]) if b[j] > 0 else self.lo[j],
                    max(self.hi[j], b[j]),
                ),
                0.0,
            )
            v[:, j] = np.where(changed, val, v[:, j])
            x[:, j] = (np.log1p(v[:, j] / self.scale[j]) - self.mu[j]) / self.sd[j]
        return v

    def allowed(self, b, directions=None):
        ds = (
            np.full(90, np.nan)
            if directions is None
            else np.asarray(directions, dtype=float)
        )
        out = []
        for j in range(90):
            if not (0.01 <= b[j] and self.lo[j] <= b[j] <= self.hi[j]):
                continue
            for d in (-1, 1) if directions is None else (ds[j],):
                if d not in (-1, 1):
                    continue
                v = float(np.clip(b[j] * self.fold**d, self.lo[j], self.hi[j]))
                if abs(v - b[j]) > 1e-12:
                    out.append(((j, v),))
        return out

    def evaluate(
        self,
        b,
        k,
        h0,
        ll0,
        actions,
        method="dag",
        draws=512,
        seed=None,
        return_species=True,
    ):
        v = self.simulate(b, k, actions, method, draws, seed)
        valid = (
            np.isfinite(v).all(axis=1)
            & (v.sum(axis=1) <= 100.001)
            & (v >= 0).all(axis=1)
        )
        vf = float(valid.mean())
        v = v[valid]
        result = dict(
            n_targets=len(actions),
            targets=[
                dict(
                    species=self.names[j],
                    baseline=float(b[j]),
                    target=float(x),
                    direction=1 if x > b[j] else -1,
                    fold=float(x / b[j]) if b[j] > 0 else None,
                )
                for j, x in actions
            ],
            valid_fraction=vf,
        )
        if len(v) == 0:
            return {**result, "objective": None, "status": "infeasible"}, None
        if actions:
            h, mo, ll = self.score(v)
            gain = h - h0
            risk = np.maximum(ll0 - ll[:, k], 0).mean()
        else:
            h = np.full(len(v), h0)
            mo = np.full(len(v), k)
            gain = np.zeros(len(v))
            risk = 0.0
        obj = float(gain.mean() - 0.05 * len(actions) - 0.25 * risk - 0.15 * gain.std())
        result.update(
            status="ok" if vf >= 0.9 else "infeasible",
            objective=obj if vf >= 0.9 else None,
            mean_H=float(h.mean()),
            mean_delta_H=float(gain.mean()),
            delta_H_p05=float(np.quantile(gain, 0.05)),
            delta_H_p95=float(np.quantile(gain, 0.95)),
            fraction_positive_gain=float((gain > 0).mean()),
            H_p05=float(np.quantile(h, 0.05)),
            H_p95=float(np.quantile(h, 0.95)),
            fraction_H_positive=float((h > 0).mean()),
            mode2_fraction=float((mo == 1).mean()),
            risk=float(risk),
            gain_sd=float(gain.std()),
        )
        if not return_species:
            return result, None
        species = pd.DataFrame(
            dict(
                species=self.names,
                baseline_percent=b,
                predicted_mean_percent=v.mean(0),
                predicted_p05_percent=np.quantile(v, 0.05, axis=0),
                predicted_p95_percent=np.quantile(v, 0.95, axis=0),
                predicted_detection_probability=(v > 0).mean(0),
                predicted_standardized_change=(
                    self.transform(v) - self.transform(b)
                ).mean(0),
                direct_anchor=[j in dict(actions) for j in range(90)],
            )
        )
        return result, species

    def baseline(self, b):
        h, k, ll = self.score(b[None])
        return int(k[0]), float(h[0]), float(ll[0, k[0]])

    def evaluate_many(self, b, k, h0, ll0, candidates, method, draws, seed):
        """Batch candidate screening with the same latent uniforms for each action set.
        Returns only objective metrics, without per-species tables.
        """
        results = []
        R = 1 if method == "direct" else draws
        xb = self.transform(b)
        l0 = self.di[k] + np.sum(xb[self.ix] * self.dw[k] * self.mask, axis=1)
        loc0 = self.pi[k] + np.sum(xb[self.ix] * self.pw[k] * self.mask, axis=1)
        p0 = expit(l0)
        ss = self.ps[k]
        rg = np.random.default_rng(seed)
        u = rg.random((R, 90))
        ud = np.where(b > 0, 1 - p0 + u * p0, u * (1 - p0))
        uq = np.log(np.maximum(rg.random((R, 90)), 1e-300))
        present = b > 0
        z = (np.log(np.maximum(b, 1e-30)) - self.pm) / self.pd
        uq[:, present] = np.minimum(
            log_ndtr((z[present] - loc0[present]) / ss[present])
            - log_ndtr((self.upper[present] - loc0[present]) / ss[present]),
            -1e-12,
        )
        lower = np.where(present, np.minimum(self.lo, b), self.lo)
        upper = np.maximum(self.hi, b)
        chunk = max(1, min(128, 4096 // R))
        for start in range(0, len(candidates), chunk):
            acs = candidates[start : start + chunk]
            n = len(acs)
            v = np.broadcast_to(b, (n, R, 90)).copy()
            direct = np.zeros((n, 90), bool)
            for i, ac in enumerate(acs):
                for j, val in ac:
                    v[i, :, j] = val
                    direct[i, j] = True
            if method != "direct":
                x = self.transform(v)
                initial = x.copy() if method == "onehop" else x
                for j in self.order:
                    pa = self.pa[j]
                    if not len(pa):
                        continue
                    delta = initial[:, :, pa] - xb[pa]
                    change = np.any(abs(delta) > 1e-10, axis=2) & ~direct[:, j, None]
                    if not change.any():
                        continue
                    ii, rr = np.nonzero(change)
                    d = delta[ii, rr]
                    pr = expit(l0[j] + d @ self.dw[k, j, self.mask[j]])
                    loc = loc0[j] + d @ self.pw[k, j, self.mask[j]]
                    zz = loc + ss[j] * ndtri_exp(
                        np.minimum(
                            uq[rr, j] + log_ndtr((self.upper[j] - loc) / ss[j]), -1e-12
                        )
                    )
                    val = np.exp(
                        np.clip(zz * self.pd[j] + self.pm[j], -60, np.log(100))
                    )
                    val = np.where(
                        ud[rr, j] > 1 - pr, np.clip(val, lower[j], upper[j]), 0.0
                    )
                    v[ii, rr, j] = val
                    x[ii, rr, j] = (
                        np.log1p(val / self.scale[j]) - self.mu[j]
                    ) / self.sd[j]
            valid = (v.sum(2) <= 100.001) & np.isfinite(v).all(2) & (v >= 0).all(2)
            # Use the original frozen-model scorer, not re-estimated coefficients.
            h = np.zeros((n, R))
            risk = np.zeros((n, R))
            if valid.any():
                hv, _, ll = self.score(v[valid])
                h[valid] = hv - h0
                risk[valid] = np.maximum(ll0 - ll[:, k], 0)
            for i, ac in enumerate(acs):
                vf = float(valid[i].mean())
                d = h[i, valid[i]]
                rs = risk[i, valid[i]]
                obj = (
                    float(d.mean() - 0.05 * len(ac) - 0.25 * rs.mean() - 0.15 * d.std())
                    if vf >= 0.9
                    else None
                )
                if not ac:
                    obj = 0.0
                results.append(
                    dict(
                        objective=obj,
                        valid_fraction=vf,
                        mean_delta_H=float(d.mean()) if len(d) else None,
                    )
                )
        return results
