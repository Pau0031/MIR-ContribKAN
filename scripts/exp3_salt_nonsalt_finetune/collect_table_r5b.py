#!/usr/bin/env python
"""Collect the fine-tune LR sweep into the Table R5B layout."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def parse_lr(path: Path) -> float | None:
    m = re.fullmatch(r"lr([0-9.]+)", path.name)
    return float(m.group(1)) if m else None


def lr_text(x: float) -> str:
    return f"{x:.5f}".rstrip("0")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path,
                   default=ROOT / "results" / "exp3_salt_nonsalt_finetune")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or args.results_root / "Table_R5B_finetune.csv"

    lr_dirs = sorted(
        ((lr, d) for d in args.results_root.glob("lr*") if (lr := parse_lr(d)) is not None),
        key=lambda t: t[0],
    )
    if not lr_dirs:
        raise FileNotFoundError(f"no lr* directories under {args.results_root}")

    base_seen = {}
    fine_rows = []
    for lr, lr_dir in lr_dirs:
        for group in ("salt", "non_salt"):
            f = lr_dir / group / "comparison.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f).set_index("model")
            if "base_5fold" in df.index and group not in base_seen:
                base_seen[group] = df.loc["base_5fold"]
            if "finetuned_5fold" in df.index:
                fine_rows.append((group, lr, df.loc["finetuned_5fold"]))

    rows = []
    for group in ("salt", "non_salt"):
        if group not in base_seen:
            continue
        r = base_seen[group]
        rows.append({
            "Group": "Salt" if group == "salt" else "Non-salt",
            "lr": "no_finetune" if group == "salt" else "base",
            "Binary support F1": round(float(r.binary_f1_support), 2),
            "5×4 F1": round(float(r.multiplicity_f1_5x4), 2),
            "5×4 QWK": round(float(r.multiplicity_qwk_5x4), 3),
        })
        for g, lr, r2 in sorted((x for x in fine_rows if x[0] == group), key=lambda t: t[1]):
            rows.append({
                "Group": "Salt" if group == "salt" else "Non-salt",
                "lr": f"fine {lr_text(lr)}",
                "Binary support F1": round(float(r2.binary_f1_support), 2),
                "5×4 F1": round(float(r2.multiplicity_f1_5x4), 2),
                "5×4 QWK": round(float(r2.multiplicity_qwk_5x4), 3),
            })

    table = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
