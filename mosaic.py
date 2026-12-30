"""Score abundance profiles and simulate changes to core species."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from predict import predict
from optimize import Mosaic
from ihg import evaluate

ROOT = Path(__file__).resolve().parent


def read_profiles(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle))
    if len(set(header)) != len(header) or not header or header[0] != "sample_id":
        raise ValueError("Use unique columns with sample_id first")
    frame = pd.read_csv(
        path, dtype={"sample_id": str}, keep_default_na=False
    ).set_index("sample_id")
    if (
        frame.empty
        or not frame.index.is_unique
        or (frame.index.str.strip() == "").any()
    ):
        raise ValueError("Each row needs a unique sample_id")
    return frame


def explain(model, baseline):
    raw = torch.tensor(baseline[None], dtype=torch.float32)
    x = torch.tensor(model.transform(baseline)[None], dtype=torch.float32)
    with torch.no_grad():
        q, _, features = model.m.network(x, raw)
        k = int(q.argmax(1).item())
        f = features[0, k].reshape(3, -1)
        contributions = f * model.m.health.weight.reshape(3, -1)
        out = pd.DataFrame(
            {
                "species": model.names,
                "percent": baseline,
                "A": f[0].numpy(),
                "D": f[1].expm1().numpy(),
                "P": f[2].expm1().numpy(),
            }
        )
        for name, values in zip(("A", "D", "P"), contributions):
            out["term_" + name] = values.numpy()
        reference = (
            pd.read_csv(ROOT / "model/healthy_reference.csv", index_col=0)
            .loc[model.names]
            .to_numpy()
            .T
        )
        weights = model.m.health.weight.detach().numpy().reshape(3, -1)
        bias = model.m.health.bias.item()
        h0 = float((reference * weights).sum() + bias)
        centered = (f.numpy() - reference) * weights
        for name, values in zip(("A", "D", "P"), centered):
            out["C_" + name] = values
        return out, bias, h0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["score", "explain", "ihg", "single", "joint"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--sample", help="sample_id for a single profile")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--reference", help="sample_id to subtract when scoring a batch"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = read_profiles(args.input)
    if args.sample is not None:
        if args.sample not in data.index:
            parser.error("Unknown sample_id")
        data = data.loc[[args.sample]]
    if args.task != "score" and len(data) != 1:
        parser.error("Select one row with --sample")
    if args.reference and (args.task != "score" or args.reference not in data.index):
        parser.error("Choose a reference row from the scoring batch")
    scores = predict(data)
    if args.reference:
        scores["delta_H"] = scores.H - scores.loc[args.reference, "H"]
    files = {"scores": scores.reset_index()}
    info = {"task": args.task, "reference": args.reference}
    if args.task != "score":
        model = Mosaic()
        x = model.input_vector(data[model.names].iloc[0])
        info.update(sample_id=str(data.index[0]), seed=model.seed)
        if args.task == "explain":
            files["terms"], info["intercept"], info["H0"] = explain(model, x)
            centered = files["terms"].filter(like="C_").to_numpy().sum() + info["H0"]
            np.testing.assert_allclose(centered, scores.H.iloc[0], atol=2e-5)
            total = (
                files["terms"].filter(like="term_").to_numpy().sum() + info["intercept"]
            )
            np.testing.assert_allclose(total, scores.H.iloc[0], atol=2e-5)
        elif args.task == "ihg":
            files["ranking"], files["curves"], files["eligibility"] = evaluate(model, x)
        else:
            cfg = json.loads((ROOT / "model/paper_config.json").read_text())
            cfg["strategy"] = args.task
            info["result"], details = model.optimize(x, config=cfg)
            if details is not None:
                files["response"] = details
    text = json.dumps(info, indent=2, default=lambda x: x.tolist(), allow_nan=False)
    args.out.mkdir(exist_ok=False, parents=True)
    for name, frame in files.items():
        frame.to_csv(args.out / (name + ".csv"), index=False)
    (args.out / "run.json").write_text(text + "\n", encoding="utf8")
    print(f"{len(scores)} sample(s) written to {args.out}")


if __name__ == "__main__":
    main()
