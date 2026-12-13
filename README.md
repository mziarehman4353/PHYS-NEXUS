# PHYS-NEXUS

**Discrimination–reliability decoupling in particle collision machine learning**

Can a model rank simulated jets more accurately while assigning worse probabilities? PHYS-NEXUS studies this question under constituent removal and transfer from TopTagging to HLS4ML.

[Reviewer guide](docs/REVIEWER_GUIDE.md) ? [Claim registry](audit/claim_registry.csv) ? [Figure index](figures/README.md) ? [Data sources](docs/DATA_SOURCES.md) ? [Evidence status](docs/EVIDENCE_STATUS.md)

## A result to check first

In the external analysis of 13 unique conditions, the DeepSet tail objective improved ranking slightly over empirical risk minimization (ERM), while both probability scores worsened. These are raw predictions before Platt scaling.

| DeepSet objective | AUROC ? | Log loss ? | Brier score ? |
|---|---:|---:|---:|
| ERM | 0.869796 | 0.845401 | 0.221951 |
| Tail | 0.871604 | 0.889130 | 0.235033 |

Compare the `raw` rows for `64_deepset_erm_0.0` and `64_deepset_tail_0.5` in the [M9A results table](figures/archived_batch_3/unique13_recomputed.csv). This comparison applies to the fitted models and evaluation conditions below.

> **Figure caution** ? The eight [design previews](figures/design_previews/) contain unsupported annotations. Use the archived tables for numerical checks.

## Study at a glance

| Dimension | Description |
|---|---|
| Source corpus | TopTagging simulated jets, harmonized binary task |
| External corpus | HLS4ML simulated jets, harmonized top vs light-quark/gluon task |
| Frozen external population | 161,447 simulated jets |
| Final panel | 10 configurations × 5 fitted seeds = 50 model instances |
| Evaluation | AUROC, average precision, logarithmic loss, Brier score, calibration diagnostics |
| Perturbations | Random removal, preferential low-transverse-momentum removal, azimuthal-sector removal |
| Statistical inference | 2,000 event-paired bootstrap draws, conditional on retained fitted checkpoints |

## Research files

| Path | Content and reviewer focus |
|---|---|
| [`notebooks/01_PHYS_NEXUS_Foundational_Investigation.ipynb`](notebooks/01_PHYS_NEXUS_Foundational_Investigation.ipynb) | M0C–M1G: acquisition, feasibility, synthetic diagnostics, early integration attempts. |
| [`notebooks/02_PHYS_NEXUS_Empirical_Learning.ipynb`](notebooks/02_PHYS_NEXUS_Empirical_Learning.ipynb) | M2A–M4C: representation and learning comparisons, calibration, integrity correction. |
| [`notebooks/03_PHYS_NEXUS_Robustness_and_Controls.ipynb`](notebooks/03_PHYS_NEXUS_Robustness_and_Controls.ipynb) | M4D–M5E: structured perturbations, selective risk, consistency controls, physically motivated attention. |
| [`notebooks/04_PHYS_NEXUS_Frozen_Evaluation.ipynb`](notebooks/04_PHYS_NEXUS_Frozen_Evaluation.ipynb) | M6A–M8A: scientific eligibility, frozen models, cross-corpus predictions, paired inference. |
| [`figures/design_previews/`](figures/design_previews/) | Original eight visual compositions as provided; design previews only pending scientific verification. |
| [`audit/`](audit/) | Bounded M8B calibration/claim audit and M9A reconciliation artifacts. |
| [`docs/`](docs/) | Verification boundaries and reproducibility notes. |

## Verify the download

From the repository root, run `python verify.py` with Python 3.9 or newer. The script checks byte counts and SHA-256 hashes against the [manifest](ASSET_MANIFEST.json) without executing research code. The four primary notebooks retain saved outputs. Manuscript and supplementary documents are outside this package.

## Scientific boundaries

The experiments use **simulated data** and synthetic constituent-removal operators. Exact representation matching does not establish generator-ancestry independence. The proposed physical-attention controls did not establish mechanism superiority. Pretrained EVENET checkpoints were not successfully run and are **not** compared head-to-head. Statistical contrasts were developed retrospectively after external outcomes were available and remain conditional on the fitted models. This repository does not claim detector-level experimental validation, direct physics discovery, or a novel state-of-the-art algorithm.

We acknowledge the intellectual contribution of [EVENET](https://doi.org/10.1038/s42256-026-01322-9), alongside the source datasets [TopTagging](https://doi.org/10.5281/zenodo.2603256) and [HLS4ML](https://doi.org/10.5281/zenodo.3601436); this work is independent and does not imply official affiliation or endorsement.

## Access and anonymity

**A personal GitHub account, profile, commits or repository ownership remain identifiable even when files are scrubbed.** For double-anonymized review, use an independently anonymized repository/mirror rather than a personal GitHub URL. The release should remain private until figure and claim-level audits and review requirements are satisfied.

## Reproduction

Use the environments documented by each milestone; these historical experiments span different library versions and need not run end-to-end in a single fresh environment. Large upstream HDF5 datasets and pretrained checkpoints are not redistributed. Where available, reuse preserved artifacts only after matching their recorded integrity fingerprints; otherwise obtain the original resources directly from the source repositories.

**Rights:** third-party dataset and software licensing is governed by the original maintainers. No blanket licensing rights are asserted for external resources.

See [publication scope](docs/PUBLICATION_SCOPE.md) for archived figures and historical coverage.
