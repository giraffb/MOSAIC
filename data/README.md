# Study data

Each sample-level directory contains an `abundance.csv.gz` table and a `metadata.csv` file keyed by `sample_id`. The 498 species columns follow the training set order. [species.csv](species.csv) identifies the 90 species used by MOSAIC. Relative abundances are percentages of the original profile, so rows may sum to less than 100.

| Directory | Samples | Study design |
| --- | ---: | --- |
| [train](train) | 10,285 | 63 training cohorts |
| [validation](validation) | 1,454 | 8 independent external cohorts |
| [palleja](palleja) | 57 | Antibiotic exposure and recovery |
| [goll](goll) | 83 | Fecal microbiota transplantation, including 17 donor samples |
| [tanes](tanes) | 427 | Diet, antibiotics and bowel cleansing |
| [fermentation](fermentation) | 14 | Pre-fermentation baseline, 12 substrates and glucose at 24 h |

## Cross-sectional studies

[cohorts.csv](cohorts.csv) links study labels to project accessions where available. The training and validation sets have no cohort in common. The label `is_healthy` is 1 for healthy samples and 0 for cases. Combined disease labels are separated by semicolons. The `primary_record` flag retains the first record per known participant and records with no participant identifier. Use it for the deduplicated analyses only. Training scores are fitted values.

## Longitudinal studies

Participant codes are local to each cohort. Use `visit_code` and the available time fields for ordering visits. The `figure5` flag identifies samples plotted in the manuscript. The `primary_longitudinal` flag identifies participant samples in the main longitudinal dataset. These flags differ for donors and for analyses restricted to responders.

- [Palleja et al., 2018](https://doi.org/10.1038/s41564-018-0257-9) followed healthy adults after antibiotic exposure.
- [Goll et al., 2020](https://doi.org/10.1080/19490976.2020.1794263) included donors, responders and nonresponders. The figure uses 17 donor samples and 42 samples from responders.
- [Tanes et al., 2021](https://doi.org/10.1016/j.chom.2020.12.012) compared dietary groups during a combined perturbation. The main analysis used 410 profiles. The other 17 were included in the sensitivity analysis.

[relocation_summary.csv](relocation_summary.csv) reports visit-level results for 47 volunteers across two moves. It contains sample counts, H quartiles, mode frequencies and paired comparisons. Individual records are private.

## Fermentation

T0 is the pooled inoculum sampled before fermentation (0 h). The remaining 13 profiles were collected after 24 h of fermentation with 12 substrates or glucose (GLC, positive control). In [metadata.csv](fermentation/metadata.csv), `delta_H` is the difference between each profile’s H and H at T0. The T0 row therefore has a value of 0. This comparison measures change from baseline and includes changes associated with incubation.
