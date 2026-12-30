#!/usr/bin/env python
"""Direct stress test of the base ensemble on the 28 in-situ FTIR snapshots.

Inputs
------
1. raw snapshots: exp_ftir_snapshots.csv (MeOH + m-DNB/m-NA/m-PDA + baseline/noise)
2. MCR-ALS solvent-removed solute mixtures: resolved_solute_spectra.csv
   (still three overlapping solutes; this is the diagnostic input)
3. optional resolved pure components: resolved_component_spectra.csv (sanity check)

Reference trajectory (as stated in the manuscript):
    scans 0-4  -> m-DNB (nitro >=2, amine 0)
    scans 5-9  -> m-NA  (nitro 1,    amine 1)
    scans 10-27 -> m-PDA (nitro 0,   amine 2)

The model is the released five-fold ensemble in ``models/`` (no retraining, no
threshold changes).  Predictions use the full logits (base + Contribution-KAN).
The 28 time-resolved FTIR spectra come from a single reaction experiment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ckan_specnet.core import Config, clear_cuda, configure_torch_runtime, device_of  # noqa: E402
from ckan_specnet.data import Preprocessor, make_loader  # noqa: E402
from ckan_specnet.eval import (  # noqa: E402
    load_fold_model,
    load_fold_preprocessors,
    load_manifest,
    tasks_from_manifest,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=ROOT / "models",
                   help="released five-fold base ensemble directory")
    p.add_argument("--data-dir", type=Path, default=ROOT / "scripts" / "exp_process",
                   help="directory containing exp_ftir_snapshots.csv and MCR-ALS outputs")
    p.add_argument("--out-dir", type=Path,
                   default=ROOT / "results" / "exp4_snapshot_mixture")
    p.add_argument("--batch-size", type=int, default=1024)
    return p.parse_args()


@torch.inference_mode()
def predict_ensemble_full(run_dir: Path, manifest: dict, x: np.ndarray,
                          tasks, cfg: Config, device: torch.device) -> dict:
    """Five-fold soft voting on full logits (base head + Contribution-KAN)."""
    fold_files = manifest["ensemble"]["fold_files"]
    preprocessors = load_fold_preprocessors(run_dir, manifest)
    prob_sum = {task: None for task in tasks.all}
    for i, (fold_file, preprocessor) in enumerate(zip(fold_files, preprocessors), start=1):
        fold_path = Path(run_dir) / fold_file
        print(f"Predicting fold {i}/{len(fold_files)}: {fold_path.name}", flush=True)
        model, _ = load_fold_model(fold_path, tasks)
        model.to(device)
        loader = make_loader(
            x=x, y=None, preprocessor=preprocessor, batch_size=cfg.batch_size,
            shuffle=False, num_workers=cfg.num_workers, device=device,
        )
        probs = {task: [] for task in tasks.all}
        for batch in loader:
            xb = batch[0] if isinstance(batch, (tuple, list)) else batch
            outputs = model(xb.to(device, non_blocking=True), logit_mode="full")
            for task in tasks.all:
                probs[task].append(F.softmax(outputs[task], dim=1).detach().cpu().numpy())
        for task in tasks.all:
            arr = np.vstack(probs[task]).astype(np.float64)
            prob_sum[task] = arr if prob_sum[task] is None else prob_sum[task] + arr
        model.to("cpu")
        del model
        clear_cuda()
    ensemble_prob = {task: prob_sum[task] / len(fold_files) for task in tasks.all}
    return {
        "y_pred": {task: prob.argmax(axis=1) for task, prob in ensemble_prob.items()},
        "prob": ensemble_prob,
    }


def load_time_spectra(path: Path):
    df = pd.read_csv(path)
    time = df.iloc[:, 0].to_numpy(dtype=float)
    x = df.iloc[:, 1:].to_numpy(dtype=np.float32)
    return time, x, df


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = data_dir / "exp_ftir_snapshots.csv"
    solute_path = data_dir / "resolved_solute_spectra.csv"
    pure_path = data_dir / "resolved_component_spectra.csv"
    kinetic_path = data_dir / "kinetic_profiles.csv"
    for p in (raw_path, solute_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing required input: {p}")

    time_raw, x_raw, raw_df = load_time_spectra(raw_path)
    time_solute, x_solute, solute_df = load_time_spectra(solute_path)
    assert np.allclose(time_raw, time_solute)
    n_scans = len(time_raw)

    # Reference trajectory.  Use the supplied kinetic profiles when present; otherwise
    # use the scan ranges defined in the manuscript (the Table R5A reference).
    if kinetic_path.is_file():
        kin = pd.read_csv(kinetic_path)
        assert len(kin) == n_scans and np.allclose(kin["time_min"].to_numpy(), time_raw, atol=1e-6)
        dominant_idx = kin[["c_mDNB", "c_mNA", "c_mPDA"]].to_numpy().argmax(axis=1)
        frac_mDNB = kin["c_mDNB"].to_numpy(dtype=float)
        frac_mNA = kin["c_mNA"].to_numpy(dtype=float)
        frac_mPDA = kin["c_mPDA"].to_numpy(dtype=float)
    else:
        dominant_idx = np.array([0] * 5 + [1] * 5 + [2] * 18)
        frac_mDNB = np.full(n_scans, np.nan)
        frac_mNA = np.full(n_scans, np.nan)
        frac_mPDA = np.full(n_scans, np.nan)
        print(f"[warn] {kinetic_path} not found; using fixed scan ranges 0-4/5-9/10-27", flush=True)

    dominant_name = np.array(["mDNB", "mNA", "mPDA"])[dominant_idx]
    expected_nitro = np.array([2, 1, 0])[dominant_idx]
    expected_amines = np.array([0, 1, 2])[dominant_idx]
    expected_nitro_presence = np.array([1, 1, 0])[dominant_idx]
    expected_amines_presence = np.array([0, 1, 1])[dominant_idx]

    configure_torch_runtime()
    device = device_of()
    manifest = load_manifest(args.run_dir)
    tasks = tasks_from_manifest(manifest)
    cfg = Config(batch_size=args.batch_size, num_workers=0)

    print("Running full base ensemble: 28 raw snapshots ...", flush=True)
    pred_raw = predict_ensemble_full(args.run_dir, manifest, x_raw, tasks, cfg, device)
    print("Running full base ensemble: 28 MCR-ALS solvent-removed solute mixtures ...", flush=True)
    pred_solute = predict_ensemble_full(args.run_dir, manifest, x_solute, tasks, cfg, device)

    pred_pure = None
    species = []
    if pure_path.is_file():
        pure = pd.read_csv(pure_path)
        species = pure["species"].astype(str).tolist()
        x_pure = pure.iloc[:, 1:].to_numpy(dtype=np.float32)
        print("Running full base ensemble: resolved pure component sanity check ...", flush=True)
        pred_pure = predict_ensemble_full(args.run_dir, manifest, x_pure, tasks, cfg, device)

    KEY_TASKS = [
        "nitro_3class", "amines_4class", "aromatics", "alcohols", "nitro", "amines",
        "esters", "ketones", "alkyl_halides", "aldehydes", "amides", "nitriles",
    ]
    NEG_TASKS = ["esters", "ketones", "alkyl_halides", "aldehydes", "amides", "nitriles"]

    # ---------------- per-scan trajectory ----------------
    traj_rows = []
    for condition, pred in [("raw", pred_raw), ("solute", pred_solute)]:
        for i in range(n_scans):
            row = {
                "condition": condition, "scan": i, "time_min": float(time_raw[i]),
                "dominant_solute": dominant_name[i],
                "frac_mDNB": float(frac_mDNB[i]), "frac_mNA": float(frac_mNA[i]),
                "frac_mPDA": float(frac_mPDA[i]),
                "expected_nitro_3class": int(expected_nitro[i]),
                "expected_amines_4class": int(expected_amines[i]),
                "expected_nitro_presence": int(expected_nitro_presence[i]),
                "expected_amines_presence": int(expected_amines_presence[i]),
                "expected_aromatics": 1,
                "expected_alcohols": 1 if condition == "raw" else 0,
            }
            for task in KEY_TASKS:
                row[f"pred_{task}"] = int(pred["y_pred"][task][i])
                p = pred["prob"][task][i]
                row[f"maxprob_{task}"] = float(np.max(p))
                if task in ("nitro_3class", "amines_4class"):
                    for k in range(p.shape[0]):
                        row[f"prob_{task}_{k}"] = float(p[k])
                elif task in ("aromatics", "alcohols", "nitro", "amines"):
                    row[f"prob_{task}_1"] = float(p[1])
            row["max_negative_presence_prob"] = float(max(pred["prob"][t][i][1] for t in NEG_TASKS))
            row["correct_nitro_3class"] = int(row["pred_nitro_3class"] == row["expected_nitro_3class"])
            row["correct_amines_4class"] = int(row["pred_amines_4class"] == row["expected_amines_4class"])
            row["correct_aromatics"] = int(row["pred_aromatics"] == 1)
            row["correct_alcohols"] = int(row["pred_alcohols"] == row["expected_alcohols"])
            row["correct_nitro_presence"] = int(row["pred_nitro"] == row["expected_nitro_presence"])
            row["correct_amines_presence"] = int(row["pred_amines"] == row["expected_amines_presence"])
            row["correct_negative_controls"] = int(all(row[f"pred_{t}"] == 0 for t in NEG_TASKS))
            traj_rows.append(row)
    traj = pd.DataFrame(traj_rows)
    traj.to_csv(out_dir / "snapshot_trajectory_key_tasks.csv", index=False)
    wide = traj[[
        "condition", "scan", "time_min", "dominant_solute", "frac_mDNB", "frac_mNA", "frac_mPDA",
        "expected_nitro_3class", "expected_amines_4class", "expected_nitro_presence",
        "expected_amines_presence", "expected_aromatics", "expected_alcohols",
        "pred_nitro_3class", "pred_amines_4class", "pred_aromatics", "pred_alcohols",
        "pred_nitro", "pred_amines", "pred_esters", "pred_ketones", "pred_alkyl_halides",
        "pred_aldehydes", "pred_amides", "pred_nitriles", "max_negative_presence_prob",
        "correct_nitro_3class", "correct_amines_4class", "correct_aromatics",
        "correct_alcohols", "correct_nitro_presence", "correct_amines_presence",
        "correct_negative_controls",
    ]].copy()
    wide.to_csv(out_dir / "snapshot_predictions_wide.csv", index=False)

    # ---------------- per-task summary and long probabilities ----------------
    summary_rows = []
    for condition, pred in [("raw", pred_raw), ("solute", pred_solute)]:
        for task in KEY_TASKS:
            yp = pred["y_pred"][task].astype(int)
            if task == "nitro_3class":
                expected = expected_nitro
            elif task == "amines_4class":
                expected = expected_amines
            elif task == "nitro":
                expected = expected_nitro_presence
            elif task == "amines":
                expected = expected_amines_presence
            elif task == "aromatics":
                expected = np.ones(n_scans, dtype=int)
            elif task == "alcohols":
                expected = np.ones(n_scans, dtype=int) if condition == "raw" else np.zeros(n_scans, dtype=int)
            else:
                expected = np.zeros(n_scans, dtype=int)
            correct = yp == expected
            modal = pd.Series(yp).mode().iloc[0]
            summary_rows.append({
                "condition": condition, "task": task, "n": n_scans,
                "n_correct": int(correct.sum()),
                "accuracy_pct": float(correct.mean() * 100),
                "mean_abs_error": float(np.abs(yp - expected).mean()),
                "n_unique_pred": int(pd.Series(yp).nunique()),
                "state_changes": int((yp[1:] != yp[:-1]).sum()),
                "modal_class": int(modal),
                "modal_fraction_pct": float((yp == modal).mean() * 100),
                "mean_max_prob": float(np.mean([np.max(pred["prob"][task][i]) for i in range(n_scans)])),
                "prediction_sequence": " ".join(map(str, yp.tolist())),
            })
    pd.DataFrame(summary_rows).to_csv(out_dir / "snapshot_key_task_summary.csv", index=False)

    prob_rows = []
    for condition, pred in [("raw", pred_raw), ("solute", pred_solute)]:
        for task in KEY_TASKS:
            p = pred["prob"][task]
            for i in range(p.shape[0]):
                for k in range(p.shape[1]):
                    prob_rows.append({
                        "condition": condition, "scan": i, "time_min": float(time_raw[i]),
                        "task": task, "class_id": k, "probability": float(p[i, k]),
                    })
    pd.DataFrame(prob_rows).to_csv(out_dir / "snapshot_probabilities_long.csv", index=False)

    # ---------------- Table R5A ----------------
    def counts(condition: str):
        d = traj[traj["condition"].eq(condition)].sort_values("scan")
        first10 = d.iloc[:10]
        late18 = d.iloc[10:]
        return {
            "aromatic_ring_detection": (int((d["pred_aromatics"] == 1).sum()), int(len(d))),
            "nitro_detection_0_9": (int((first10["pred_nitro_3class"] > 0).sum()), int(len(first10))),
            "nitro_multiplicity_agreement": (int(d["correct_nitro_3class"].sum()), int(len(d))),
            "amine_multiplicity_agreement": (int(d["correct_amines_4class"].sum()), int(len(d))),
            "two_amines_10_27": (int((late18["pred_amines_4class"] == 2).sum()), int(len(late18))),
        }

    r_raw, r_solute = counts("raw"), counts("solute")
    table_rows = [
        ("Aromatic ring detection", "aromatic_ring_detection"),
        ("Nitro group detection (scans 0–9)", "nitro_detection_0_9"),
        ("Nitro multiplicity agreement", "nitro_multiplicity_agreement"),
        ("Amine multiplicity agreement", "amine_multiplicity_agreement"),
        ("Detection of two amine groups (scans 10–27)", "two_amines_10_27"),
    ]
    def frac(pair):
        return f"{pair[0]}/{pair[1]}"
    table = pd.DataFrame(
        [{"Evaluation metric": label, "Raw mixture spectra": frac(r_raw[key]),
          "MCR-ALS solvent-removed spectra": frac(r_solute[key])} for label, key in table_rows]
    )
    table.to_csv(out_dir / "Table_R5A_snapshot_mixture.csv", index=False)

    # ---------------- optional pure-component sanity check ----------------
    if pred_pure is not None:
        pure_rows, pure_pred_rows = [], []
        expected_map = {
            "mDNB": {"nitro_3class": 2, "amines_4class": 0, "aromatics": 1, "alcohols": 0, "nitro": 1, "amines": 0},
            "mNA": {"nitro_3class": 1, "amines_4class": 1, "aromatics": 1, "alcohols": 0, "nitro": 1, "amines": 1},
            "mPDA": {"nitro_3class": 0, "amines_4class": 2, "aromatics": 1, "alcohols": 0, "nitro": 0, "amines": 1},
            "MeOH": {"nitro_3class": 0, "amines_4class": 0, "aromatics": 0, "alcohols": 1, "nitro": 0, "amines": 0},
        }
        for j, sp in enumerate(species):
            for task in ["nitro_3class", "amines_4class", "aromatics", "alcohols", "nitro", "amines"]:
                yp = int(pred_pure["y_pred"][task][j]); p = pred_pure["prob"][task][j]
                pure_pred_rows.append({"species": sp, "task": task, "pred": yp, "prob": float(p[yp]),
                                       "prob_all": ";".join(f"{v:.6f}" for v in p)})
            for task, exp in expected_map[sp].items():
                pure_rows.append({"species": sp, "task": task, "expected": exp,
                                  "pred": int(pred_pure["y_pred"][task][j]),
                                  "correct": int(int(pred_pure["y_pred"][task][j]) == exp),
                                  "max_prob": float(np.max(pred_pure["prob"][task][j]))})
        pure_summary = pd.DataFrame(pure_rows)
        pure_summary.to_csv(out_dir / "snapshot_pure_component_sanity.csv", index=False)
        pd.DataFrame(pure_pred_rows).to_csv(out_dir / "snapshot_pure_component_predictions.csv", index=False)

    # ---------------- solvent contribution ----------------
    rawv = raw_df.iloc[:, 1:].to_numpy(dtype=float)
    solv = solute_df.iloc[:, 1:].to_numpy(dtype=float)
    contrib_paths = {name: data_dir / f"contrib_{name}.csv" for name in ["MeOH", "mDNB", "mNA", "mPDA"]}
    if all(p.is_file() for p in contrib_paths.values()):
        contrib = {name: pd.read_csv(p).iloc[:, 1:].to_numpy(dtype=float) for name, p in contrib_paths.items()}
        contrib_meoh = contrib["MeOH"]
        contrib_sum = sum(contrib.values())
        solvent_summary = {
            "n_scans": int(n_scans),
            "meoh_integral_fraction_of_raw_total": float(contrib_meoh.sum() / rawv.sum()),
            "meoh_integral_fraction_of_component_sum": float(contrib_meoh.sum() / contrib_sum.sum()),
            "solute_integral_fraction_of_raw_total": float(solv.sum() / rawv.sum()),
            "meoh_peak_max": float(contrib_meoh.max()),
            "raw_peak_max": float(rawv.max()),
            "solute_peak_max": float(solv.max()),
            "per_scan_meoh_fraction_mean": float((contrib_meoh.sum(axis=1) / rawv.sum(axis=1)).mean()),
            "per_scan_meoh_fraction_min": float((contrib_meoh.sum(axis=1) / rawv.sum(axis=1)).min()),
            "per_scan_meoh_fraction_max": float((contrib_meoh.sum(axis=1) / rawv.sum(axis=1)).max()),
        }
        pd.DataFrame([solvent_summary]).to_csv(out_dir / "snapshot_solvent_contribution.csv", index=False)
    else:
        solvent_summary = None
        print("[warn] contrib_*.csv not found; solvent contribution summary skipped", flush=True)

    # ---------------- all-task probabilities + report ----------------
    npz = {}
    for condition, pred in [("raw", pred_raw), ("solute", pred_solute)] + ([("pure", pred_pure)] if pred_pure is not None else []):
        for task in tasks.all:
            npz[f"{condition}__{task}__prob"] = pred["prob"][task].astype(np.float32)
            npz[f"{condition}__{task}__pred"] = pred["y_pred"][task].astype(np.int32)
    np.savez_compressed(out_dir / "snapshot_all_task_predictions.npz", **npz)

    report = {
        "raw": {k: {"numerator": v[0], "denominator": v[1], "fraction": v[0] / v[1]}
                for k, v in r_raw.items()},
        "solute": {k: {"numerator": v[0], "denominator": v[1], "fraction": v[0] / v[1]}
                   for k, v in r_solute.items()},
        "solvent_contribution": solvent_summary,
        "table_r5a": table.to_dict(orient="records"),
    }
    (out_dir / "snapshot_report_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\n=== Table R5A ===")
    print(table.to_string(index=False))
    print("\nwrote", out_dir)


if __name__ == "__main__":
    main()
