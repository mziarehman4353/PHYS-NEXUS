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

## Reproduction

Use the environments documented by each milestone; these historical experiments span different library versions and need not run end-to-end in a single fresh environment. Large upstream HDF5 datasets and pretrained checkpoints are not redistributed. Where available, reuse preserved artifacts only after matching their recorded integrity fingerprints; otherwise obtain the original resources directly from the source repositories.

**Rights:** third-party dataset and software licensing is governed by the original maintainers. No blanket licensing rights are asserted for external resources.

See [publication scope](docs/PUBLICATION_SCOPE.md) for archived figures and historical coverage.
