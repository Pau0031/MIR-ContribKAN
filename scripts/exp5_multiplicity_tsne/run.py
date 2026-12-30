"""Reproduce the seven-task input-spectrum figure and its optional diagnostics."""

import argparse
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_TEST = ROOT / "data" / "test.parquet"
ARCHIVE = ROOT.parent / "ckan-specnet.zip"


def read_metrics():
    with (HERE / "table6.csv").open(encoding="utf-8-sig") as file:
        return {
            row["task"]: dict(
                counts=[int(row[k]) for k in ("n0", "n1", "n2", "n3") if row[k]],
                top_f1=float(row["top_f1"]),
                qwk=float(row["qwk"]),
            )
            for row in csv.DictReader(file)
        }


def load_panels(path, metrics):
    import numpy as np

    panels = {}
    with np.load(path, allow_pickle=False) as data:
        for task, info in metrics.items():
            xy, y = data[f"{task}_xy"], data[f"{task}_label"]
            if (
                xy.shape != (7066, 2)
                or y.shape != (7066,)
                or not np.isfinite(xy).all()
                or np.bincount(y).tolist() != info["counts"]
            ):
                raise ValueError(f"Invalid saved coordinates or counts for {task}")
            panels[task] = xy, y
    return panels


def main():
    metrics = read_metrics()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test", type=Path, help="Released test.parquet or ckan-specnet.zip"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / HERE.name,
        help="Results directory for writing or reading previously saved files",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        choices=range(1, 8),
        default=3,
        help="Concurrent single-thread t-SNE fits (default 3)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--redraw",
        action="store_true",
        help="Recompute diagnostics and redraw from saved projections",
    )
    mode.add_argument(
        "--show-overlap",
        nargs="?",
        const="all",
        choices=["all", *metrics],
        help="Print saved diagnostics for all tasks or a single task, then exit",
    )
    parser.add_argument(
        "--pair",
        choices=("presence", "upper", "both"),
        default="both",
        help="Which comparison to print with --show-overlap",
    )
    args = parser.parse_args()
    if args.pair != "both" and not args.show_overlap:
        parser.error("--pair is a filter for --show-overlap")
    if args.test and (args.redraw or args.show_overlap):
        parser.error("--test is only used for a fresh projection")
    # Match the single-thread numerical settings of the archived analysis.
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    from overlap import save_overlap, show_overlap

    out = args.out.resolve()
    if args.show_overlap:
        stats = out / "centroids_overlap.csv"
        if not stats.is_file():
            parser.error(f"Missing {stats}. Run the experiment first.")
        show_overlap(stats, args.show_overlap, args.pair)
        return

    projections = out / "projections.npz"
    if args.redraw:
        if not projections.is_file():
            parser.error(f"Missing {projections}. Run the experiment first.")
    else:
        test = args.test or (
            ARCHIVE
            if not DEFAULT_TEST.is_file() and ARCHIVE.is_file()
            else DEFAULT_TEST
        )
        if not test.is_file():
            parser.error(
                f"Missing {test}. Supply --test PATH to test.parquet or ckan-specnet.zip."
            )
        from project_spectra import project

        out.mkdir(parents=True, exist_ok=True)
        print(f"Reading main_test from {test}", flush=True)
        project(test, out, metrics, args.jobs)

    from plot import render

    panels = load_panels(projections, metrics)
    save_overlap(out, panels)
    render(out, panels, metrics)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
