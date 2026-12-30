"""Centroid-axis diagnostics in the same 2D coordinates used for the figure."""

import csv

import numpy as np
from scipy.ndimage import gaussian_filter1d

PAIRS = ("presence", "upper")


def centroid_overlap(a, b):
    """Return distance and density overlap, plus [position, lower KDE, higher KDE]."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if min(len(a), len(b)) < 2:
        raise ValueError("At least two observations per class are required")
    vector = b.mean(0) - a.mean(0)
    distance = np.linalg.norm(vector)
    radius = np.sqrt((a.var(0, ddof=1).sum() + b.var(0, ddof=1).sum()) / 2)
    if distance == 0 or radius == 0:
        raise ValueError("Undefined centroid direction or within-class radius")
    unit = vector / distance
    lower, higher = a @ unit, b @ unit
    scale = np.sqrt(0.5 * (lower.var(ddof=1) + higher.var(ddof=1)))
    if scale == 0:
        raise ValueError("Zero within-class spread along the centroid axis")
    midpoint = (lower.mean() + higher.mean()) / 2
    lower, higher = (lower - midpoint) / scale, (higher - midpoint) / scale

    h = 1.06 * min(len(a), len(b)) ** (-0.2)
    edges = np.linspace(
        min(lower.min(), higher.min()) - 9 * h,
        max(lower.max(), higher.max()) + 9 * h,
        4097,
    )
    step = edges[1] - edges[0]
    centers = (edges[1:] + edges[:-1]) / 2

    def density(values, bandwidth):
        hist = np.histogram(values, bins=edges)[0].astype(float)
        smooth = gaussian_filter1d(hist, bandwidth / step, mode="constant", truncate=6)
        return smooth / smooth.sum() / step

    stats = dict(
        n_lower=len(a),
        n_higher=len(b),
        centroid_distance=distance,
        within_radius=radius,
        normalized_distance=distance / radius,
        bandwidth=h,
    )
    for factor, name in [(0.75, "narrow"), (1, "ovl"), (1.25, "wide")]:
        f, g = density(lower, factor * h), density(higher, factor * h)
        stats[name] = np.minimum(f, g).sum() * step
        if factor == 1:
            curves = np.array([centers, f, g])
    return stats, curves


def save_overlap(out, panels):
    rows, curves = [], {}
    for task, (xy, y) in panels.items():
        cap = int(y.max())
        for pair in PAIRS:
            lo, hi = (y == 0, y > 0) if pair == "presence" else (y == cap - 1, y == cap)
            stats, curves[f"{task}_{pair}"] = centroid_overlap(xy[lo], xy[hi])
            rows.append(dict(task=task, pair=pair, **stats))
    with (out / "centroids_overlap.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "density_curves.npz", **curves)


def show_overlap(path, task, pair):
    """Inspect saved numbers without fitting t-SNE or changing the figure."""
    print(
        f"{'Task':20} {'Pair':10} {'n (lo/hi)':>11} {'D':>7} {'OVL':>8} {'0.75h':>8} {'1.25h':>8}"
    )
    with path.open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            if task not in ("all", r["task"]) or pair not in ("both", r["pair"]):
                continue
            size = f"{r['n_lower']}/{r['n_higher']}"
            print(
                f"{r['task']:20} {r['pair']:10} {size:>11} {float(r['normalized_distance']):7.3f} "
                f"{float(r['ovl']):8.1%} {float(r['narrow']):8.1%} {float(r['wide']):8.1%}"
            )
