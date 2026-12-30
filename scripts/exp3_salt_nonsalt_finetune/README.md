# exp3 — Salt / Non-salt fine-tuning of the five base folds

This directory contains the paper's Salt/Non-salt fine-tuning experiment.

## Protocol

- Chemical-form audit: **Salt n = 369**, **Non-salt n = 349**. The 109 unresolved
  records and the 3 special records are not part of either group.
- For each group, 200 spectra are selected at random for fine-tuning; the
  remaining spectra are the independent test set:
  - Salt test: **169** spectra
  - Non-salt test: **149** spectra
- Split seed: **42**. The same 200 spectra are used for all five base folds.
- Initialization: released five-fold base ensemble (`models/fold_1.pt` ...
  `fold_5.pt`); no model is trained from scratch.
- Full-parameter fine-tuning, SNV input (`sample_zscore`: per-spectrum
  `(x-mean)/std`), batch size 32, 20 epochs, weight decay 0.05, Poly1 loss,
  balanced class weights. No validation split and no early stopping; the final
  epoch is saved. Held-out test metrics are logged only for diagnostics.
- Learning rates reported in the manuscript:
  **0.0005, 0.00065, 0.0008, 0.0011**.
- Evaluation uses the **full** model logits (base head + Contribution-KAN), not
  the base-only validation logits.

## Inputs

The defaults are:

| file | default path |
|---|---|
| five base folds | `models/fold_1.pt` ... `fold_5.pt` |
| base manifest | `models/manifest.json` |
| SWGDRUG ATR spectra | `data/swgdrug_all830.parquet` |
| chemical-form audit | `data/swgdrug_830_form_audit.csv` |
| SWGDRUG name / SMILES / label index | `data/swgdrug_830_index.csv` |

Use `--base-dir`, `--swg` and `--audit` to point to other locations.
The [audit CSV](../../data/swgdrug_830_form_audit.csv) contains the study's
chemical-form assignments and 21 functional-group counts, with one row per
retained spectrum. It contains no spectral intensities.

Obtain the JCAMP files directly from the [SWGDRUG IR Spectral Library, version 3.1](https://swgdrug.org/ir.htm)
(May 15, 2024). Use the SWGDRUG processing notebook to interpolate the spectra
to 552–3842 cm⁻¹ at 2 cm⁻¹ intervals. Prepare the local Parquet file with
`sample_id` and `spectrum` (1,646 values in ascending wavenumber order).
Keep the 830 retained records in the audit's `row_id` order. Six names occur
twice, so preserve both occurrences and avoid a many-to-many join on name.
The fine-tuning script checks the order of `sample_id` against the audit.

## Commands

```bash
# all four learning rates, both groups, five folds
bash scripts/exp3_salt_nonsalt_finetune/run_lr_sweep.sh

# collect the manuscript table directly from the run outputs
python scripts/exp3_salt_nonsalt_finetune/collect_table_r5b.py \
  --results-root results/exp3_salt_nonsalt_finetune
```

The companion index table `data/swgdrug_830_index.csv` contains all 830 released ATR
records with columns `swgdrug_name`, `smiles`, `label` (`salt` / `no_salt` /
`unknown`). `unknown` combines the 109 unresolved and 3 special records. There
are 824 unique names; six names occur twice with the same SMILES and label
(two different spectra each).

A single run (for example lr = 0.00065) can be launched with:

```bash
python scripts/exp3_salt_nonsalt_finetune/finetune_salt_nonsalt.py \
  --lr 0.00065 \
  --out-root results/exp3_salt_nonsalt_finetune/lr0.00065
```

## Table R5B (reference values from the manuscript)

| Group | lr | Binary support F1 | 5×4 F1 | 5×4 QWK |
|---|---|---:|---:|---:|
| Salt | no_finetune | 74.96 | 44.59 | 0.401 |
| Salt | fine 0.0005 | 87.50 | 64.37 | 0.638 |
| Salt | fine 0.00065 | 88.22 | 65.65 | 0.665 |
| Salt | fine 0.0008 | 88.25 | 64.29 | 0.661 |
| Salt | fine 0.0011 | 87.54 | 65.54 | 0.656 |
| Non-salt | base | 91.13 | 77.53 | 0.836 |
| Non-salt | fine 0.0005 | 91.63 | 84.44 | 0.850 |
| Non-salt | fine 0.00065 | 91.61 | 83.70 | 0.844 |
| Non-salt | fine 0.0008 | 91.91 | 78.64 | 0.826 |
| Non-salt | fine 0.0011 | 90.98 | 74.62 | 0.797 |

The manuscript's stable optimum is near **0.00065 for Salt** and **0.0005 for
Non-salt**. `run_lr_sweep.sh` deliberately runs all four values; it does not
preselect a learning rate from the test set.

## Outputs

```
results/exp3_salt_nonsalt_finetune/
  lr0.0005/{salt,non_salt}/...
  lr0.00065/{salt,non_salt}/...
  lr0.0008/{salt,non_salt}/...
  lr0.0011/{salt,non_salt}/...
  comparison_salt_nonsalt.csv
  Table_R5B_finetune.csv
```

Each group directory contains `split_200.csv`, `train_log.csv`,
`base_*_metrics.csv`, `fine_*_metrics.csv`, `comparison.csv`, `manifest.json`,
and the five fine-tuned checkpoints `fold_1.pt` ... `fold_5.pt`.

## Files

- `finetune_salt_nonsalt.py` — main fine-tuning script
- `run_lr_sweep.sh` — runs the four manuscript learning rates
- `collect_table_r5b.py` — formats the swept metrics into the Table R5B layout
