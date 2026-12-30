"""Compare the packaged model against the manuscript sample scores."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import rankdata
from predict import predict
from optimize import Mosaic

ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(1)
    data = ROOT / "data"
    manifest = json.loads((ROOT / "model/manifest.json").read_text())
    assert (
        hashlib.sha256((ROOT / "model/weights.pt").read_bytes()).hexdigest()
        == manifest["weights_sha256"]
    )
    species = pd.read_csv(data / "species.csv")
    assert len(species) == species.species.nunique() == 498
    assert set(species.loc[species.core, "species"]) == set(manifest["species"])
    network = Mosaic()
    assert network.G.number_of_edges() == 684
    splits = {}
    for label, n in [
        ("train", 10285),
        ("validation", 1454),
        ("palleja", 57),
        ("goll", 83),
        ("tanes", 427),
        ("fermentation", 14),
    ]:
        folder = data / label
        x = pd.read_csv(folder / "abundance.csv.gz", index_col=0)
        meta = pd.read_csv(folder / "metadata.csv", index_col=0)
        assert x.columns.tolist() == species.species.tolist() and x.shape == (n, 498)
        assert x.index.is_unique and x.index.equals(meta.index)
        assert (
            np.isfinite(x.values).all()
            and (x >= 0).all().all()
            and x.sum(axis=1).max() <= 100.001
        )
        result = predict(x)
        diff = (result.H - meta.H).abs()
        print(
            label,
            n,
            "max |H - reference|",
            diff.max(),
            "mode mismatches",
            (result["mode"] != meta["mode"]).sum(),
            flush=True,
        )
        np.testing.assert_allclose(result.H, meta.H, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(result["mode"], meta["mode"])
        np.testing.assert_allclose(
            result.health_probability, expit(result.H), atol=1e-7
        )
        if label in ("train", "validation"):
            splits[label] = set(meta.cohort_id)
        if label == "validation":
            pos = meta.is_healthy.eq(1).values
            k = pos.sum()
            auc = (rankdata(result.H)[pos].sum() - k * (k + 1) / 2) / (k * (n - k))
            print("External AUC", auc)
            assert round(auc, 3) == 0.841
        if label == "fermentation":
            assert meta.at["T0", "substrate"] == "Pre-fermentation baseline"
            assert meta.at["T0", "delta_H"] == 0
            np.testing.assert_allclose(
                result.H - result.H["T0"], meta.delta_H, atol=2e-5
            )
            assert round(meta.delta_H["GLC"], 3) == 0.149
    assert (
        len(splits["train"]) == 63
        and len(splits["validation"]) == 8
        and not splits["train"] & splits["validation"]
    )


if __name__ == "__main__":
    main()
