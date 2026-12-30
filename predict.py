"""Frozen K2 inference only. H is pre-sigmoid logit; inputs are percentages."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn


class FrozenK2(nn.Module):
    def __init__(self, s):
        nn.Module.__init__(self)
        self.states = 2
        self.dimension = 90
        for n in [
            "indexes",
            "mask",
            "positive_mean",
            "positive_sd",
            "upper",
            "detect_intercept",
            "positive_intercept",
            "log_scale",
            "prior_logits",
        ]:
            self.register_buffer(n, s[n])
        for n in ["detect_weight", "positive_weight"]:
            self.register_buffer(
                n,
                s[f"parametrizations.{n}.original"]
                + s[f"parametrizations.{n}.0.common"][None],
            )
        self.health = nn.Linear(270, 1)
        self.health.load_state_dict(
            {n[7:]: v for n, v in s.items() if n.startswith("health.")}
        )
        self.eval()

    def components(self, x, raw):
        px = x[:, self.indexes]
        detect = self.detect_intercept[None] + torch.einsum(
            "ndm,kdm->nkd", px, self.detect_weight * self.mask
        )
        loc = self.positive_intercept[None] + torch.einsum(
            "ndm,kdm->nkd", px, self.positive_weight * self.mask
        )
        scale = self.log_scale.clamp(-2, 1.5).exp()[None]
        present = raw > 0
        z = (raw.clamp_min(1e-30).log() - self.positive_mean) / self.positive_sd
        standardized = (z[:, None, :] - loc) / scale
        normal_logpdf = (
            -0.5 * standardized.square() - scale.log() - 0.5 * np.log(2 * np.pi)
        )
        normalizer = torch.special.log_ndtr((self.upper[None, None, :] - loc) / scale)
        # Include log-abundance Jacobian; zeros are masked, not positive observations.
        positive_ll = (
            normal_logpdf
            - normalizer
            - raw.clamp_min(1e-30).log()[:, None, :]
            - self.positive_sd.log()
        )
        bernoulli = -torch.nn.functional.binary_cross_entropy_with_logits(
            detect, present[:, None, :].expand_as(detect).float(), reduction="none"
        )
        node_ll = bernoulli + torch.where(
            present[:, None, :], positive_ll, torch.zeros_like(positive_ll)
        )
        return node_ll, detect, loc, scale

    def network(self, x, raw, features=True):
        node_ll, detect, loc, scale = self.components(x, raw)
        prior = self.prior_logits.log_softmax(0)
        evidence = node_ll.sum(2)
        q = (evidence + prior).softmax(1)
        nll = -torch.logsumexp(node_ll.sum(2) + prior, dim=1).mean() / self.dimension
        if not features:
            return q, nll, None
        present = raw > 0
        occurrence = torch.nn.functional.binary_cross_entropy_with_logits(
            detect, present[:, None, :].expand_as(detect).float(), reduction="none"
        )
        z = (raw.clamp_min(1e-30).log() - self.positive_mean) / self.positive_sd
        logcdf = torch.special.log_ndtr(
            (z[:, None, :] - loc) / scale
        ) - torch.special.log_ndtr((self.upper[None, None, :] - loc) / scale)
        cdf = logcdf.exp().clamp(0, 1)
        tail = (2 * torch.minimum(cdf, 1 - cdf)).clamp_min(1e-6)
        positive = torch.where(present[:, None, :], -tail.log(), torch.zeros_like(tail))
        # log1p limits scale differences while retaining differentiability.
        h = torch.cat(
            [
                x.clamp(-5, 5)[:, None, :].expand(-1, self.states, -1),
                occurrence.log1p(),
                positive.log1p(),
            ],
            dim=2,
        )
        return q, nll, h


def predict(frame, folder=None):
    folder = Path(folder) if folder else Path(__file__).resolve().parent / "model"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    names = manifest["species"]
    if not frame.columns.is_unique:
        raise ValueError("Duplicate input columns")
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing measured species columns; no automatic zero fill: {missing}"
        )
    raw = frame[names].to_numpy(dtype=float)
    if not np.isfinite(raw).all() or (raw < 0).any() or (raw > 100).any():
        raise ValueError("Input must contain finite species percentages in [0,100]")
    if (raw.sum(axis=1) > 100 + 1e-3).any():
        raise ValueError("Modeled species sum exceeds 100 percent")
    cols = [
        "H",
        "health_probability",
        "healthy_prediction",
        "mode",
        "q1",
        "q2",
        "soft_logit",
        "soft_probability",
        "all_model_species_zero",
    ]
    if len(raw) == 0:
        return pd.DataFrame(index=frame.index, columns=cols)
    with np.load(folder / "preprocessing.npz") as t:
        x = (np.log1p(raw / t["scale"]) - t["mean"]) / t["sd"]
    m = FrozenK2(
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    )
    parts = []
    with torch.no_grad():
        for start in range(0, len(raw), 256):
            a = torch.tensor(raw[start : start + 256], dtype=torch.float32)
            xx = torch.tensor(x[start : start + 256], dtype=torch.float32)
            q, _, h = m.network(xx, a)
            z = m.health(h).squeeze(-1)
            mode = q.argmax(1)
            H = z.gather(1, mode[:, None]).squeeze(1)
            p = H.sigmoid()
            parts.append(
                np.column_stack(
                    [
                        H.numpy(),
                        p.numpy(),
                        (H >= 0).numpy(),
                        mode.numpy() + 1,
                        q.numpy(),
                        (q * z).sum(1).numpy(),
                        (q * z.sigmoid()).sum(1).numpy(),
                        (a.sum(1) == 0).numpy(),
                    ]
                )
            )
    result = pd.DataFrame(np.concatenate(parts), index=frame.index, columns=cols)
    result["mode"] = result["mode"].astype(int)
    result["healthy_prediction"] = result.healthy_prediction.astype(bool)
    result["all_model_species_zero"] = result.all_model_species_zero.astype(bool)
    return result
