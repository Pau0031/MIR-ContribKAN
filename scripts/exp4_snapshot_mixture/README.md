# exp4 — Reaction-mixture and solvent-interference stress test

This directory evaluates the released five-fold base ensemble directly on the
28 in-situ FTIR snapshots from the reaction-monitoring case study, before and
after MCR-ALS removal of the methanol contribution.

This is the **direct mixture stress test** (negative result for raw mixtures), not
the earlier proof-of-concept pipeline that feeds only the four MCR-resolved pure
component spectra to the model.

## Protocol

- Model: released five-fold ensemble in `models/`; no retraining, no threshold
  changes. Evaluation uses the **full** logits (base + Contribution-KAN).
- Input 1: 28 raw snapshots, including MeOH, precursor/intermediate/product
  overlap, baseline drift and noise.
- Input 2: 28 solvent-removed solute-mixture spectra from MCR-ALS (three
  solutes remain mixed).
- Dominant-solute reference:
  - scans 0-4: m-DNB (nitro >=2, amine 0)
  - scans 5-9: m-NA (nitro 1, amine 1)
  - scans 10-27: m-PDA (nitro 0, amine 2)
- The 28 time-resolved FTIR spectra come from a single reaction experiment.

## Notes on Table R5A

- "Nitro group detection (scans 0–9)" is counted with
  `pred_nitro_3class > 0` (class 1 or 2), matching the manuscript table. The
  independent binary `nitro` head would instead give raw 0/10 and solute 8/10;
  it is not the definition used in Table R5A.
- "Detection of two amine groups (scans 10–27)" uses
  `pred_amines_4class == 2`.
- The MCR MeOH contribution is **88.97%** of the total integrated raw
  absorbance (89.6% mean per scan, range 81.97–99.77%).

## Inputs

The experimental spectra are in [data/exp_ftir_snapshots.csv](../../data/exp_ftir_snapshots.csv).
Copy this file to `scripts/exp_process/` alongside the reference file
`digitized_results.json`. Run the MCR-ALS notebook from that directory before
starting the prediction script. Both steps use the same spectra.

| file | purpose |
|---|---|
| `exp_ftir_snapshots.csv` | 28 in-situ FTIR spectra from the reaction experiment |
| `resolved_solute_spectra.csv` | solute-mixture spectra reconstructed by MCR-ALS after methanol removal |
| `resolved_component_spectra.csv` | optional pure-component sanity check |
| `kinetic_profiles.csv` | optional; if absent the fixed scan ranges above are used |
| `contrib_MeOH.csv`, `contrib_mDNB.csv`, `contrib_mNA.csv`, `contrib_mPDA.csv` | optional; MeOH integral fraction |

The MCR-ALS step is in `scripts/exp_process/MCR-PLS and Predict.ipynb`. The
notebook reads `exp_ftir_snapshots.csv` and `digitized_results.json` and writes
the MCR-ALS outputs (`resolved_solute_spectra.csv`, `resolved_component_spectra.csv`,
`contrib_*.csv`, etc.) into the same folder.

## Command

```bash
python scripts/exp4_snapshot_mixture/predict_snapshot_mixture.py \
  --run-dir models \
  --data-dir scripts/exp_process \
  --out-dir results/exp4_snapshot_mixture
```

## Table R5A

| Evaluation metric | Raw mixture spectra | MCR-ALS solvent-removed spectra |
|---|---:|---:|
| Aromatic ring detection | 0/28 | 28/28 |
| Nitro group detection (scans 0–9) | 0/10 | 9/10 |
| Nitro multiplicity agreement | 18/28 | 26/28 |
| Amine multiplicity agreement | 7/28 | 26/28 |
| Detection of two amine groups (scans 10–27) | 0/18 | 18/18 |

The 28 raw spectra are dominated by MeOH; direct inference fails. After MCR-ALS
solvent removal the model tracks the dominant solute despite overlapping solute
absorption. The result supports the MCR-ALS-then-predict workflow and documents
the limitation of applying a pure-compound-trained model directly to
solvent-dominated mixtures.

## Outputs

```
results/exp4_snapshot_mixture/
  Table_R5A_snapshot_mixture.csv
  snapshot_predictions_wide.csv
  snapshot_trajectory_key_tasks.csv
  snapshot_key_task_summary.csv
  snapshot_probabilities_long.csv
  snapshot_all_task_predictions.npz
  snapshot_solvent_contribution.csv
  snapshot_report_metrics.json
  snapshot_pure_component_sanity.csv          # if pure components supplied
  snapshot_pure_component_predictions.csv     # if pure components supplied
```
