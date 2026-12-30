#!/usr/bin/env python
"""Fine-tune the released five-fold base ensemble on SWGDRUG Salt / Non-salt groups.

Paper protocol
--------------
* Chemical-form audit: Salt n=369, Non-salt n=349 (109 unresolved and 3 special
  records are excluded from both groups; 369 + 349 = 718 analysed spectra).
* From each group, 200 spectra are randomly selected for fine-tuning; the
  remaining spectra are the independent test set (Salt 169, Non-salt 149).
* Split seed is 42.  The same 200 spectra are used for all five base folds.
* Every base fold is fine-tuned with full parameters, SNV input (sample_zscore),
  batch size 32, 20 epochs, weight decay 0.05, Poly1 loss, balanced class
  weights, no validation split and no early stopping.  The final (20th) epoch is
  saved; test metrics are recorded only for diagnostics/monitoring.
* Learning rates reported in the paper: 0.0005, 0.00065, 0.0008, 0.0011.
  The per-run output is written to:
      results/exp3_salt_nonsalt_finetune/lr<lr>/{salt,non_salt}/fold_{1..5}.pt
  The main comparison/collect step is `collect_table_r5b.py`.

Prediction uses the full model logits (base head + Contribution-KAN branch), not
the base-only validation logits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import train  # noqa: E402
from ckan_specnet.core import Config, ModelConfig, TaskCatalog, device_of, seed_everything  # noqa: E402
from ckan_specnet.data import Preprocessor, build_targets, make_loader, take  # noqa: E402
from ckan_specnet.eval import load_fold_model, task_metrics  # noqa: E402

TASKS = TaskCatalog.build()
GROUPS = (("salt", "Salt"), ("non_salt", "Non-salt"))
PAPER_LRS = (0.0005, 0.00065, 0.0008, 0.0011)

# Paper protocol, deliberately kept as constants.
SPLIT_SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
WEIGHT_DECAY = 0.05
N_TRAIN = 200


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", type=Path, default=ROOT / "models",
                   help="directory with released base fold_1.pt ... fold_5.pt and manifest.json")
    p.add_argument("--swg", type=Path,
                   default=ROOT / "data" / "swgdrug_all830.parquet",
                   help="SWGDRUG ATR 830 spectra parquet")
    p.add_argument("--audit", type=Path,
                   default=ROOT / "data" / "swgdrug_830_form_audit.csv",
                   help="chemical-form audit CSV (Salt / Non-salt / Unresolved / Special)")
    p.add_argument("--out-root", type=Path,
                   default=ROOT / "results" / "exp3_salt_nonsalt_finetune")
    p.add_argument("--lr", type=float, default=0.00065,
                   help="fine-tune learning rate; paper sweep uses 0.0005, 0.00065, 0.0008, 0.0011")
    p.add_argument("--folds", type=str, default="1,2,3,4,5")
    p.add_argument("--groups", type=str, default="salt,non_salt")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    return p.parse_args()


@torch.inference_mode()
def predict_full(model, loader, device):
    """Return y_true and softmax probabilities using full (base + KAN) logits."""
    y_true, y_prob = {t: [] for t in TASKS.all}, {t: [] for t in TASKS.all}
    model.eval()
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            x, y = batch
        else:
            x, y = batch, None
        x = x.to(device, non_blocking=True)
        outputs = model(x, logit_mode="full")
        for task in TASKS.all:
            prob = F.softmax(outputs[task], dim=1).detach().cpu().numpy()
            y_prob[task].append(prob)
            if y is not None:
                y_true[task].append(y[task].numpy())
    y_prob = {t: np.vstack(v) for t, v in y_prob.items()}
    if not y_true[TASKS.all[0]]:
        return None, y_prob
    return {t: np.concatenate(v) for t, v in y_true.items()}, y_prob


def metric_pack(y_true, y_pred):
    """Macro metrics for support-filtered and all binary tasks + five 4-class tasks."""
    metrics, _ = task_metrics(y_true, y_pred, TASKS)
    rows = {row["task"]: row for row in metrics.to_dicts()}
    binary = list(TASKS.binary)
    eligible = []
    for t in binary:
        yt = np.asarray(y_true[t])
        if int((yt == 1).sum()) >= 10 and int((yt == 0).sum()) >= 10:
            eligible.append(t)
    q_tasks = [f"{t}_4class" for t in TASKS.quaternary]

    def mean(task_list, col):
        vals = [rows[t][col] for t in task_list if np.isfinite(rows[t][col])]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "n_test": int(len(next(iter(y_true.values())))),
        "n_binary_tasks_all": len(binary),
        "n_binary_tasks_support": len(eligible),
        "binary_f1_all21": mean(binary, "f1"),
        "binary_acc_all21": mean(binary, "accuracy"),
        "binary_f1_support": mean(eligible, "f1"),
        "binary_acc_support": mean(eligible, "accuracy"),
        "multiplicity_f1_5x4": mean(q_tasks, "f1"),
        "multiplicity_acc_5x4": mean(q_tasks, "accuracy"),
        "multiplicity_qwk_5x4": mean(q_tasks, "qwk"),
    }


def ensemble_probs(prob_list):
    return {task: np.mean([p[task] for p in prob_list], axis=0) for task in prob_list[0]}


def evaluate_probs(y_true, y_prob):
    y_pred = {task: p.argmax(axis=1) for task, p in y_prob.items()}
    return metric_pack(y_true, y_pred), y_pred


def main() -> None:
    args = parse_args()
    lr = float(args.lr)
    folds = [int(x) for x in args.folds.split(",") if x]
    selected_groups = {x.strip() for x in args.groups.split(",") if x.strip()}
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    audit = pl.read_csv(args.audit).to_pandas()
    swg = pl.read_parquet(args.swg).to_pandas()
    assert list(swg["sample_id"].astype(str)) == list(audit["sample_id"].astype(str)), \
        "SWGDRUG parquet and audit CSV are not row-aligned"
    x = np.vstack([np.asarray(v, float) for v in swg["spectrum"]])
    y = build_targets(audit, TASKS)
    preprocessor = Preprocessor("sample_zscore")

    all_comparison_rows, all_manifests = [], {}
    for group_idx, (group_slug, group_form) in enumerate(GROUPS):
        if group_slug not in selected_groups:
            continue
        group_out = out_root / group_slug
        group_out.mkdir(parents=True, exist_ok=True)
        idx = audit.index[audit["chemical_form"].eq(group_form)].to_numpy()
        rng = np.random.default_rng(SPLIT_SEED)
        train_idx = np.sort(rng.choice(idx, size=N_TRAIN, replace=False))
        test_idx = np.setdiff1d(idx, train_idx)
        assert len(train_idx) == N_TRAIN and not np.intersect1d(train_idx, test_idx).size

        split_df = audit.loc[idx, ["row_id", "sample_id", "compound_name", "chemical_form"]].copy()
        split_df["split"] = np.where(split_df.index.isin(train_idx), "finetune_train", "test")
        split_df.to_csv(group_out / "split_200.csv", index=False)

        y_train, y_test = take(y, train_idx), take(y, test_idx)
        train_loader = make_loader(
            x=x[train_idx], y=y_train, preprocessor=preprocessor,
            batch_size=args.batch_size, shuffle=True, num_workers=0, device=device_of(),
        )
        test_loader = make_loader(
            x=x[test_idx], y=y_test, preprocessor=preprocessor,
            batch_size=1024, shuffle=False, num_workers=0, device=device_of(),
        )
        losses = train.make_losses(
            y_train, device_of(), loss_name="poly1", epsilon=1.0,
            ce_weight=0.0, ce_use_class_weight=False, class_weight_mode="balanced",
        )

        # ---- released base ensemble on this fixed test split ----
        base_probs, base_fold_rows = [], []
        base_y_true = None
        for fold in folds:
            seed_everything(SPLIT_SEED + 1000 * (group_idx + 1) + fold)
            model, _ = load_fold_model(args.base_dir / f"fold_{fold}.pt", TASKS)
            model.to(device_of())
            yt, prob = predict_full(model, test_loader, device_of())
            if base_y_true is None:
                base_y_true = yt
            base_probs.append(prob)
            pack, _ = evaluate_probs(yt, prob)
            base_fold_rows.append({"group": group_slug, "model": "base", "fold": fold, **pack})
            model.to("cpu")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        base_ens_prob = ensemble_probs(base_probs)
        base_ens_pack, base_ens_pred = evaluate_probs(base_y_true, base_ens_prob)
        base_per_task, _ = task_metrics(base_y_true, base_ens_pred, TASKS)
        base_ens_pack.update({"group": group_slug, "n_train": N_TRAIN, "n_test": len(test_idx)})
        pd.DataFrame(base_fold_rows).to_csv(group_out / "base_fold_metrics.csv", index=False)
        base_per_task.to_pandas().to_csv(group_out / "base_per_task_metrics.csv", index=False)
        pd.DataFrame([base_ens_pack]).to_csv(group_out / "base_ensemble_metrics.csv", index=False)

        # ---- fine-tune every base fold ----
        cfg = Config(
            save_dir=group_out, normalize="sample_zscore",
            batch_size=args.batch_size, epochs=args.epochs, patience=0,
            lr=lr, weight_decay=args.weight_decay, save_fp16=False, compile_model=False,
        )
        fine_probs, fine_fold_rows, train_log_rows = [], [], []
        fine_y_true = None
        yt = prob = final_pack = None
        for fold in folds:
            seed_everything(SPLIT_SEED + 1000 * (group_idx + 1) + 100 + fold)
            model, ckpt = load_fold_model(args.base_dir / f"fold_{fold}.pt", TASKS)
            model.to(device_of())
            model_cfg = ModelConfig(**ckpt["model_config"])
            optimizer = train.build_optimizer(train.unwrap_model(model), lr, args.weight_decay)

            for epoch in range(1, args.epochs + 1):
                t0 = time.time()
                stats = train.train_epoch(model, train_loader, optimizer, losses, device_of())
                yt, prob = predict_full(model, test_loader, device_of())
                final_pack, _ = evaluate_probs(yt, prob)
                if fine_y_true is None:
                    fine_y_true = yt
                train_log_rows.append({
                    "group": group_slug, "fold": fold, "epoch": epoch,
                    "train_loss": stats["loss"], "train_loss_poly": stats["poly"],
                    "train_loss_ce": stats["ce"], "train_reg_loss": stats["reg_loss"],
                    "grad_norm": stats["grad_norm"], "lr": lr,
                    "test_binary_f1_all21": final_pack["binary_f1_all21"],
                    "test_binary_f1_support": final_pack["binary_f1_support"],
                    "test_multiplicity_f1": final_pack["multiplicity_f1_5x4"],
                    "test_multiplicity_qwk": final_pack["multiplicity_qwk_5x4"],
                    "epoch_seconds": time.time() - t0,
                })
                print(
                    f"{group_slug} fold={fold} ep={epoch:02d} "
                    f"train={stats['loss']:.4f} binF1={final_pack['binary_f1_support']:.2f} "
                    f"4xF1={final_pack['multiplicity_f1_5x4']:.2f}", flush=True,
                )

            fine_probs.append(prob)
            fine_fold_rows.append({"group": group_slug, "model": "finetuned", "fold": fold, **final_pack})
            ckpt_path = train.save_fold_checkpoint(
                model=model, fold=fold - 1,
                best_score=float(final_pack["binary_f1_support"]),
                run_dir=group_out, input_size=int(x.shape[1]),
                model_cfg=model_cfg, cfg=cfg,
            )
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            saved["fine_tune"] = {
                "group": group_slug, "fold": fold,
                "source_checkpoint": str(args.base_dir / f"fold_{fold}.pt"),
                "n_train": N_TRAIN, "n_test": len(test_idx), "split_seed": SPLIT_SEED,
                "normalization": "SNV (sample_zscore: (x-mean)/std)",
                "lr": lr, "epochs": args.epochs, "batch_size": args.batch_size,
                "weight_decay": args.weight_decay, "loss": "poly1",
                "final_epoch": args.epochs, "test_used_for_selection": False,
                "final_test_binary_f1_support": float(final_pack["binary_f1_support"]),
            }
            torch.save(saved, ckpt_path)
            model.to("cpu")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fine_ens_prob = ensemble_probs(fine_probs)
        fine_ens_pack, fine_ens_pred = evaluate_probs(fine_y_true, fine_ens_prob)
        fine_per_task, _ = task_metrics(fine_y_true, fine_ens_pred, TASKS)
        fine_ens_pack.update({"group": group_slug, "n_train": N_TRAIN, "n_test": len(test_idx)})
        pd.DataFrame(fine_fold_rows).to_csv(group_out / "fine_fold_metrics.csv", index=False)
        fine_per_task.to_pandas().to_csv(group_out / "fine_per_task_metrics.csv", index=False)
        pd.DataFrame([fine_ens_pack]).to_csv(group_out / "fine_ensemble_metrics.csv", index=False)
        pd.DataFrame(train_log_rows).to_csv(group_out / "train_log.csv", index=False)

        comparison_rows = [
            {"group": group_slug, "model": "base_5fold", **base_ens_pack},
            {"group": group_slug, "model": "finetuned_5fold", **fine_ens_pack},
        ]
        all_comparison_rows.extend(comparison_rows)
        pd.DataFrame(comparison_rows).to_csv(group_out / "comparison.csv", index=False)

        manifest = {
            "group": group_slug, "chemical_form": group_form,
            "base_dir": str(args.base_dir), "out_dir": str(group_out),
            "n_total": int(len(idx)), "n_train": N_TRAIN, "n_test": int(len(test_idx)),
            "split_seed": SPLIT_SEED, "split_file": "split_200.csv",
            "normalization": "SNV (sample_zscore: (x-mean)/std)",
            "preprocessor": "sample_zscore", "lr": lr, "epochs": args.epochs,
            "batch_size": args.batch_size, "weight_decay": args.weight_decay,
            "loss": "poly1", "test_used_for_selection": False,
            "note": "Full logits (base + Contribution-KAN); final epoch saved; no validation split.",
            "base_folds": [f"fold_{f}.pt" for f in folds],
            "fine_folds": [f"fold_{f}.pt" for f in folds],
            "base_ensemble_metrics": base_ens_pack,
            "finetuned_ensemble_metrics": fine_ens_pack,
            "base_fold_metrics": base_fold_rows,
            "finetuned_fold_metrics": fine_fold_rows,
        }
        (group_out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        all_manifests[group_slug] = manifest

    pd.DataFrame(all_comparison_rows).to_csv(out_root / "comparison_salt_nonsalt.csv", index=False)
    (out_root / "manifest.json").write_text(json.dumps(all_manifests, indent=2, ensure_ascii=False))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
