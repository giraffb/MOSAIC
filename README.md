# MOSAIC

**Microbiome Optimization through State Assessment and Inferred Causal Networks**

MOSAIC is a model for assessing gut microbial communities and exploring how predicted community states change when the abundance of selected species is altered. It uses two latent modes and models species-level detection and positive abundance separately.

This repository provides the frozen model, the data used in the study, and scripts for scoring profiles, inspecting score components, and simulating abundance changes. The examples run on a CPU.

## Requirements

- Python 3.11
- Dependencies listed in `requirements.txt`

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Score a set of samples

The example below scores the pre-fermentation baseline (T0) and 13 profiles collected after 24 h. For each substrate and the glucose positive control, ΔH is H at 24 h minus H at T0.

```bash
python mosaic.py score data/fermentation/abundance.csv.gz \
  --reference T0 \
  --out results/fermentation
```

The main results are written to `results/fermentation/scores.csv`. The table includes:

- `H`: the model's health index, calculated as a pre-sigmoid logit;
- `health_probability`: the sigmoid transform of `H`;
- `mode`: the assigned model mode;
- posterior probabilities for the two modes;
- `delta_H`: the difference between `H` and the selected reference sample, when `--reference` is supplied.

The example produces the following scores:

| Sample | H | ΔH |
| --- | ---: | ---: |
| Pre-fermentation baseline (T0) | −0.027918 | 0 |
| Glucose | 0.120650 | 0.148568 |
| Inulin | 0.539357 | 0.567275 |
| Fructooligosaccharides | 0.528690 | 0.556609 |

Each run writes to a new output directory. Choose a different directory name for each run.

## Use your own abundance profiles

Input files can be CSV or gzipped CSV. Each row represents one sample, and the first column must be `sample_id`. The remaining columns should use the species names listed in [`data/species.csv`](data/species.csv).

Provide relative abundances as percentages, not proportions: for example, `0.25` means 0.25%. Keep the original percentages when selecting or subsetting species; do not renormalize the selected columns. The scoring script selects the 90 core species by name and checks that all are present.

```bash
python mosaic.py score profiles.csv --out results/cohort
```

`H` is the linear predictor for the assigned mode, before the sigmoid transformation. A value of `H = 0` corresponds to a transformed probability of 0.5. The model also reports the posterior probabilities of both modes. Optional soft averages are reported separately from the hard-assignment score.

## Inspect a sample

Use `explain` to inspect the terms contributing to a sample's score:

```bash
python mosaic.py explain data/fermentation/abundance.csv.gz \
  --sample T0 \
  --out results/t0_terms
```

The resulting `terms.csv` contains three components for each core species:

- `A`: transformed abundance;
- `D`: the negative log probability of the observed detection state under the model;
- `P`: a tail-based measure of how unusual the abundance is when the species is detected. It is zero when the species is not detected.

The model uses `A`, `log(1 + D)` and `log(1 + P)` to calculate `H`. `term_A`, `term_D` and `term_P` show each component's contribution to the score. `C_A`, `C_D` and `C_P` show the corresponding contributions relative to the healthy reference.

The reference value `H₀ = 0.6833004` is the mean score of the 7,117 healthy training samples. The reference and intercept used in a run are recorded in `run.json`.

## Simulate abundance changes

The repository includes three ways to explore changes to a sample:

```bash
python mosaic.py ihg data/fermentation/abundance.csv.gz \
  --sample T0 --out results/t0_ihg

python mosaic.py single data/fermentation/abundance.csv.gz \
  --sample T0 --out results/t0_single

python mosaic.py joint data/fermentation/abundance.csv.gz \
  --sample T0 --out results/t0_joint
```

- `ihg` evaluates each eligible species along an abundance path, from its baseline value to either zero or twice that value. It integrates the predicted change in `H` along the path using the trapezoidal rule. Results include `ranking.csv`, `curves.csv` and `eligibility.csv`.
- `single` searches for a change to one target species.
- `joint` searches for changes to a set of target species.

The `single` and `joint` searches use the settings in [`model/paper_config.json`](model/paper_config.json) and the abundance ranges in [`model/training_bounds.csv`](model/training_bounds.csv). The objective includes the predicted change in `H`, the size and number of target changes, community risk and uncertainty. A search may return no change.

The simulator propagates changes through the fitted network and scores the resulting profiles. The selected targets and mean predicted change are recorded in `run.json`; detailed response results are written to `response.csv` when available.

These outputs are model simulations. They should not be interpreted as measured biological responses or as evidence that a proposed intervention will produce the predicted effect in an experiment or in a person.

## Verify the release

Run:

```bash
python verify.py
```

The script checks the model-weight checksum, species order, cohort split, saved sample scores and mode assignments. It also reports the pooled AUC for the independent validation set. In the packaged release, this value is 0.841011.

To regenerate the healthy reference and edge coefficient tables from the frozen model and training data, run:

```bash
python derive.py
```

This writes `model/healthy_reference.csv` and `model/edges.csv`.

## Repository contents

| Path | Description |
| --- | --- |
| `predict.py` | Frozen model inference and score calculation |
| `simulator.py` | Network-based simulation of abundance changes |
| `ihg.py` | Integrated health-gain calculation |
| `optimize.py` | Single-target and joint-target search |
| `mosaic.py` | Command-line interface |
| `derive.py` | Regeneration of derived model tables |
| `verify.py` | Release verification |
| `model/weights.pt` | Frozen model weights |
| `model/manifest.json` | Model metadata and checksums |
| `model/edges.csv` | Directed edges and fitted coefficients for both modes |
| `data/` | Study profiles, metadata and cohort information |

See [`data/README.md`](data/README.md) for details of the included datasets and sample selection.
