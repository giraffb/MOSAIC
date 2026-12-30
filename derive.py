"""Regenerate derived parameters from the frozen model and training set."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from optimize import Mosaic

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    model = Mosaic()
    names = model.names
    train = ROOT / "data/train"
    data = pd.read_csv(train / "abundance.csv.gz", index_col=0)
    meta = pd.read_csv(train / "metadata.csv", index_col=0)
    raw = data.loc[meta.index[meta.is_healthy == 1], names].to_numpy()
    batches = []
    for start in range(0, len(raw), 256):
        v = raw[start : start + 256]
        q, _, features = model.m.network(
            torch.tensor(model.transform(v), dtype=torch.float32),
            torch.tensor(v, dtype=torch.float32),
        )
        batches.append(features[torch.arange(len(v)), q.argmax(1)].double().numpy())
    mean = np.concatenate(batches).mean(axis=0)
    h0 = mean @ model.m.health.weight.detach().numpy()[0] + model.m.health.bias.item()
    np.testing.assert_allclose(
        h0, meta.loc[meta.is_healthy == 1, "H"].mean(), atol=1e-6
    )
    ref = pd.DataFrame(mean.reshape(3, -1).T, columns=["A", "log1p_D", "log1p_P"])
    ref.insert(0, "species", names)
    ref.to_csv(ROOT / "model/healthy_reference.csv", index=False)
    edges = []
    for target, parents in enumerate(model.pa):
        for slot in np.flatnonzero(model.mask[target]):
            source = model.ix[target, slot]
            edges.append(
                (
                    names[source],
                    names[target],
                    *model.dw[:, target, slot],
                    *model.pw[:, target, slot],
                )
            )
    pd.DataFrame(
        edges,
        columns=[
            "source",
            "target",
            "detection_M1",
            "detection_M2",
            "positive_M1",
            "positive_M2",
        ],
    ).to_csv(ROOT / "model/edges.csv", index=False)
    print(len(raw), "healthy samples, H0 =", h0)


if __name__ == "__main__":
    main()
