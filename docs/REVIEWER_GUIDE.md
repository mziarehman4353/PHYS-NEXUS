# Reviewer guide and evidence map

**Purpose.** Inspect the scientific workflow without conflating exploration, frozen evaluation, and post-hoc interpretation. The primary notebooks retain saved outputs. Review the files in place before running any cells, as historical paths and dependencies vary.

## Trace a claim

1. Open the [claim registry](../audit/claim_registry.csv), extracted unchanged from [M9A](../audit/M9A_evidence_reconciliation.zip). Check which conclusions were rejected or remain open.
2. In the [13-condition table](../figures/archived_batch_3/unique13_recomputed.csv), subtract raw DeepSet ERM from raw DeepSet tail using unrounded values. AUROC rises by 0.001808 and log loss rises by 0.043728. Higher log loss means worse probability estimates.
3. Compare raw and Platt rows within each family. Inspect [calibration bins](../figures/archived_batch_3/calibration_bins.csv), [paired sensitivity](../figures/archived_batch_3/paired_sensitivity.csv) and the [M8B audit](../audit/M8B_calibration_claim_audit.zip) for aggregation choices.
4. Review Part IV for model eligibility and event pairing. The intervals condition on the retained fits. They do not measure variation from rerunning training.

## Follow the investigation

**Part I — M0C–M1G.** Assess acquisition integrity, feasibility experiments, sensitivity to misspecified structural assumptions, synthetic observation incompleteness and the unsuccessful pretrained-checkpoint inference attempts. These exploratory tests do not prove method superiority.

**Part II — M2A–M4C.** Assess compact particle/classical models, feature harmonization, model-vs-objective controls, label budgets, probability calibration and quarantine of exact representation collisions. Check that the learning procedures do not use reserved external labels for tuning.

**Part III — M4D–M5E.** Assess three constituent-removal operators, selective risk and error-detection diagnostics, training-view exposure matching, consistency variants and aligned/misaligned physical-attention controls. Negative results are preserved.

**Part IV — M6A–M8A.** Check eligibility, four-vector numerical diagnostics, historical-experiment exclusion, frozen model list, source calibration, reserved source and external tests, paired statistics, and checkpoint/protocol continuity.

**Supplemental evidence.** The `audit/` directory includes M8B source-calibration and aggregation diagnostic records plus the M9A evidence reconciliation lock. These are separate from the four primary merged notebooks, which stop at M8A.

**Important limitations.** The manuscript remains under scientific and visual audit. The eight supplied figure PNGs are author-design previews, not validated numerical renderings. The main manuscript also contains embedded figures and numerical statements that should be checked against the archived results before submission. Model checkpoints, raw jets and large prediction archives have not been republished here.
