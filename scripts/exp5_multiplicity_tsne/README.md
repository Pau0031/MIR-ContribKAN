# Experiment 5 — Multiplicity discrimination in measured MIR spectra

Run from the repository root in the project Python environment. No model weights,
training split, GPU or previous experiments are needed.

```bash
python scripts/exp5_multiplicity_tsne/run.py
```

The default input is `data/test.parquet`. If absent, the script looks for
`../ckan-specnet.zip` and reads only `zenode/test.parquet` in memory.
Pass `--test PATH` to specify either file. Results go to
`results/exp5_multiplicity_tsne/`. Use `--out PATH` to keep separate runs.
For constrained machines use `--jobs 1` (default 3, maximum 7).

## Reuse a completed run

```bash
# Print both comparisons for all seven tasks
python scripts/exp5_multiplicity_tsne/run.py --show-overlap

# Print one task or one comparison
python scripts/exp5_multiplicity_tsne/run.py --show-overlap amines --pair upper
python scripts/exp5_multiplicity_tsne/run.py --show-overlap --pair presence

# Regenerate the figure and statistics using the saved coordinates
python scripts/exp5_multiplicity_tsne/run.py --redraw
```

Supply the same `--out PATH` if you changed the output directory. The query
commands read the saved CSV without changing any files. The figure always
has three columns. The density curves and overlap values are saved separately.

## Inputs and figure

1. `project_spectra.py` preserves the file order of all 7,066 `main_test` rows.
   Each 1,646-point spectrum on the 552–3842 cm⁻¹ grid is centered and divided
   by its population standard deviation plus 1e-8 in float32. Each task uses
   the union of its intervals in `ckan_specnet/regions.py`, including endpoints.
2. Each task has one 2D Barnes–Hut t-SNE fit on all regional spectra.
   Settings are Euclidean distance, random initialization, seed 42, perplexity 30,
   automatic learning rate, angle 0.5, and 1,000 iterations. Labels do not
   enter the fit. Each job uses a single numerical thread.
3. `plot.py` displays all spectra and, on the same axes, only the two highest
   count categories. The first two rows include connected detail views.
   The labels are clipped at 2 for ternary tasks and 3 for quaternary tasks.
   `table6.csv` defines row order, reference supports and the manuscript Table 6
   five-model mean F1 for the highest category and task-level QWK.
   The displayed sample counts are computed and checked against these supports.
   This script does not estimate F1 or QWK from the embedding.

## Saved variables

- `Seven_tasks.tiff` (600 dpi, RGB, LZW), `Seven_tasks.pdf` and `Seven_tasks_preview.png`.
- `settings.json` contains the task bands, t-SNE settings and software versions.
- `projections.npz` contains `sample_id`, `<task>_xy` and `<task>_label`, all in the same row order.
- `centroids_overlap.csv` holds 14 comparisons. `presence` compares 0 vs ≥1.
  `upper` compares 1 vs ≥2 or 2 vs ≥3. `normalized_distance` (D) divides the
  2D centroid distance by the square root of the mean of the two within-class
  covariance traces.
- `density_curves.npz` contains one 3 × 4096 array per `<task>_<pair>`.
  The rows hold the standardized centroid-axis grid and the two densities.

`overlap.py` projects each pair onto the line between its centroids, centers at
their midpoint and scales by the root mean of the two sample variances along
this line. The two unit-area densities use Gaussian smoothing with a common
bandwidth h = 1.06 × min(n_lower, n_higher)^(-1/5). The integral of their
pointwise minimum gives `ovl` (fraction in the CSV, percentage in the CLI).
`narrow` and `wide` repeat the calculation at 0.75h and 1.25h. These measures
describe the chosen projection and depend on the embedding and bandwidth.
Interpret estimates for sparse categories with care.

```python
import numpy as np

with np.load("results/exp5_multiplicity_tsne/density_curves.npz") as data:
    x, lower, higher = data["amines_upper"]
    overlap = np.minimum(lower, higher).sum() * (x[1] - x[0])
    print(f"{overlap:.1%}")
```

The reference projection was reproduced with Python 3.12, scikit-learn 1.8.0,
NumPy 1.26.4, SciPy 1.17.1 and PyArrow 23.0.1. Versions or hardware may affect
the exact t-SNE layout. Keep `projections.npz` for repeatable redraws.
The figure uses Arial when available, then Liberation Sans or DejaVu Sans.
