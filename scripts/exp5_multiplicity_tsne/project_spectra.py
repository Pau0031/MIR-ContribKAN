"""Project the regional SNV inputs. No fitted classifier or model features are used."""

import inspect
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sklearn
from joblib import Parallel, delayed
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
TSNE_PARAMS = dict(
    n_components=2,
    init="random",
    perplexity=30,
    learning_rate="auto",
    metric="euclidean",
    method="barnes_hut",
    angle=0.5,
    random_state=42,
    n_jobs=1,
)
TSNE_PARAMS[
    "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
] = 1000


def read_test(path, tasks):
    columns = ["_eval_name", "sample_id", "spectrum", *tasks]
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            source = io.BytesIO(archive.read("zenode/test.parquet"))
    else:
        source = path
    table = pq.read_table(source, columns=columns)
    table = table.filter(np.array(table["_eval_name"].to_pylist()) == "main_test")
    if len(table) != 7066:
        raise ValueError(f"Expected 7,066 main_test spectra, got {len(table)}")
    return table


def embed(task, features):
    with threadpool_limits(limits=1):
        xy = TSNE(**TSNE_PARAMS).fit_transform(features)
    if not np.isfinite(xy).all():
        raise ValueError(f"{task}: nonfinite t-SNE coordinates")
    print(f"{task}: {features.shape[1]} regional inputs -> 2 dimensions", flush=True)
    return xy


def project(path: Path, out: Path, metrics: dict, jobs: int):
    # Import once in the parent process. Plot-only runs need no torch installation.
    sys.path.insert(0, str(ROOT))
    from ckan_specnet.regions import (
        COMMON_X,
        FUNCTIONAL_GROUP_REGIONS,
        QUATERNARY_GROUPS,
        build_region_mask,
    )

    table = read_test(path, metrics)
    x = np.array(table["spectrum"].to_pylist(), dtype=np.float32)
    if x.shape != (7066, len(COMMON_X)) or not np.isfinite(x).all():
        raise ValueError("Invalid spectra or common wavenumber grid")
    sd = x.std(axis=1, keepdims=True)
    if np.any(sd == 0):
        raise ValueError("Constant spectrum found in main_test")
    x = (x - x.mean(axis=1, keepdims=True)) / (sd + 1e-8)
    inputs, labels, regions = {}, {}, {}
    for task, row in metrics.items():
        cap = 3 if task in QUATERNARY_GROUPS else 2
        raw = table[task].to_numpy()
        if (
            not np.isfinite(raw).all()
            or (raw < 0).any()
            or (raw != np.floor(raw)).any()
        ):
            raise ValueError(f"{task}: invalid count labels")
        y = np.minimum(raw, cap).astype(int)
        counts = np.bincount(y, minlength=cap + 1).tolist()
        if counts != row["counts"]:
            raise ValueError(
                f"{task}: expected {row['counts']}, got {counts}. Check the test release."
            )
        labels[task] = y
        regions[task] = FUNCTIONAL_GROUP_REGIONS[task]
        inputs[task] = np.ascontiguousarray(x[:, build_region_mask(regions[task])])
        print(task, counts, flush=True)

    embeddings = Parallel(n_jobs=jobs, max_nbytes=None)(
        delayed(embed)(task, features) for task, features in inputs.items()
    )
    arrays = {"sample_id": np.asarray(table["sample_id"].to_pylist(), dtype=str)}
    for task, xy in zip(metrics, embeddings, strict=True):
        arrays[task + "_xy"] = xy
        arrays[task + "_label"] = labels[task]
    np.savez_compressed(out / "projections.npz", **arrays)
    metadata = dict(
        subset="main_test",
        n=len(table),
        source=path.name,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        regions_cm_inverse=regions,
        tsne=TSNE_PARAMS,
    )
    (out / "settings.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
