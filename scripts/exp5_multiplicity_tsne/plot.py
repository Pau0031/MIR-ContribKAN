"""One t-SNE fit per row. Right panels and insets only change visibility and limits."""

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from PIL import Image

mpl.use("Agg")
import matplotlib.pyplot as plt

NAVY, BLUE, CORAL = "#112F45", "#1767A2", "#CC4927"
MUTE, TEAL, GRAY = "#4B6374", "#15827D", "#ACBCCA"
WIDTH, ROW, DPI = 6.50, 1.79, 600
# Offset from the top-class bounding-box center, half-span, inset x and y.
# Offsets reproduce the seed-42 zoom windows. Expand if coordinates change.
ZOOMS = {
    "isothiocyanate": ((2.7, -3.8), 9.9, 0.862, 0.76),
    "isocyanate": ((-2.85, 0), 8.6, 0.666, 1.025),
}


def color(i, cap):
    return CORAL if i == cap else BLUE if i == cap - 1 else TEAL if i == 1 else GRAY


def scatter(ax, xy, y, upper):
    cap = int(y.max())
    for i in range(cap - 1 if upper else 0, cap + 1):
        top = i == cap
        ax.scatter(
            *xy[y == i].T,
            c=color(i, cap),
            marker="D" if top else "o",
            s=31 if top else 11 if i == cap - 1 else 3,
            edgecolors="white" if top else "none",
            linewidths=0.48,
            alpha=0.97 if top else 0.78 if i == cap - 1 else 0.52 if i == 0 else 0.62,
            rasterized=True,
        )
    lo, hi = xy.min(0), xy.max(0)
    pad = (hi - lo) * 0.046
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def detail(fig, ax, task, xy, y, row_top):
    offset, gap, x0, dy = ZOOMS[task]
    top = xy[y == 2]
    center = (top.max(0) + top.min(0)) / 2 + offset
    gap = max(gap, 1.16 * np.abs(top - center).max())
    ax.add_patch(
        Rectangle(
            center - gap,
            2 * gap,
            2 * gap,
            fill=False,
            lw=0.75,
            ec=MUTE,
            ls="--",
            clip_on=False,
        )
    )
    height = fig.get_figheight()
    size = 0.665
    ax.apply_aspect()
    points = fig.transFigure.inverted().transform(ax.transData.transform(xy[y > 0]))
    # In other numerical environments the embedding can rotate. Use a free corner.
    options = [(x0, dy)] + [(x, d) for x in (0.666, 0.862) for d in (0.24, 1.025, 0.65)]

    def covered(pos):
        x, d = pos
        return np.count_nonzero(
            (points[:, 0] >= x - 0.006)
            & (points[:, 0] <= x + size / WIDTH + 0.006)
            & (points[:, 1] >= 1 - (row_top + d + 0.705) / height)
            & (points[:, 1] <= 1 - (row_top + d - 0.17) / height)
        )

    x0, dy = min(options, key=covered)
    y0 = row_top + dy
    ins = fig.add_axes([x0, 1 - (y0 + size) / height, size / WIDTH, size / height])
    ins.set_xlim(center[0] - gap, center[0] + gap)
    ins.set_ylim(center[1] - gap, center[1] + gap)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.spines[:].set_edgecolor(MUTE)
    ins.spines[:].set_linewidth(0.65)
    for i in (1, 2):
        ins.scatter(
            *xy[y == i].T,
            s=15 if i == 1 else 29,
            marker="o" if i == 1 else "D",
            c=color(i, 2),
            alpha=0.82 if i == 1 else 1,
            edgecolors="white",
            linewidth=0.35,
        )
    edge = 1 if x0 > 0.8 else -1
    for sign in (-1, 1):
        link = ConnectionPatch(
            xyA=(center[0] + edge * gap, center[1] + sign * gap),
            coordsA=ax.transData,
            xyB=((1 - edge) * 0.5, (1 + sign) * 0.5),
            coordsB=ins.transAxes,
            linewidth=0.72,
            color="#597587",
            clip_on=False,
            zorder=2,
        )
        fig.add_artist(link)
    fig.text(
        x0 + size / (2 * WIDTH),
        1 - (y0 - 0.075) / height,
        "Detail",
        color=MUTE,
        fontsize=7.5,
        ha="center",
        va="center",
    )


def render(out, panels, metrics):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    height = 0.57 + len(panels) * ROW
    fig = plt.figure(figsize=(WIDTH, height), facecolor="white")

    # x is a figure fraction. Vertical offsets are inches from the top.
    def text(x, y, label, c=NAVY, bold=False, size=9, ha="left"):
        fig.text(
            x,
            1 - y / height,
            label,
            color=c,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            va="center",
            ha=ha,
        )

    def rule(y, c="#B8CBD7", lw=0.7):
        fig.add_artist(
            Line2D(
                [0.013, 0.99],
                [1 - y / height] * 2,
                color=c,
                lw=lw,
                transform=fig.transFigure,
            )
        )

    for x, title, subtitle in [
        (0.026, "Task and counts", "True count     /     n"),
        (0.456, "All spectra", "t-SNE   ·   n = 7,066"),
        (0.813, "Multiplicity Discrimination", "Same t-SNE coordinates"),
    ]:
        align = "left" if x < 0.1 else "center"
        text(x, 0.156, title, NAVY, True, 10.6, align)
        text(x, 0.367, subtitle, MUTE, size=8.65, ha=align)
    rule(0.505, NAVY, 0.9)

    for j, (task, (xy, labels)) in enumerate(panels.items()):
        cap = int(labels.max())
        top = 0.52 + j * ROW
        title = task.replace("_", " ").capitalize()
        text(0.023, top + 0.184, f"({chr(97 + j)})  {title}", NAVY, True, 9.9)
        for i, count in enumerate(np.bincount(labels)):
            c = color(i, cap)
            y = top + 0.454 + i * 0.225
            fig.add_artist(
                Line2D(
                    [0.039],
                    [1 - y / height],
                    ls="",
                    marker="D" if i == cap else "o",
                    ms=5.2,
                    color=c,
                    transform=fig.transFigure,
                )
            )
            text(
                0.068,
                y,
                ("≥" if i == cap else "") + str(i),
                c if i else MUTE,
                i >= cap - 1,
                9.1,
            )
            text(0.22, y, f"{count:,}", NAVY, i == cap, 9.2, "right")
        text(
            0.026,
            top + 1.41,
            f"Top F1   {metrics[task]['top_f1']:.3f}",
            NAVY,
            True,
            9.3,
        )
        text(
            0.026, top + 1.625, f"QWK     {metrics[task]['qwk']:.3f}", MUTE, False, 8.9
        )
        for left, upper in [(0.292, False), (0.649, True)]:
            ax = fig.add_axes([left, 1 - (top + 1.73) / height, 0.328, 1.64 / height])
            scatter(ax, xy, labels, upper)
            if upper and task in ZOOMS:
                detail(fig, ax, task, xy, labels, top)
        rule(top + 1.774)

    fig.savefig(out / "Seven_tasks_preview.png", dpi=117)
    fig.savefig(out / "Seven_tasks.pdf", dpi=DPI)
    fig.set_dpi(DPI)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    Image.fromarray(rgb).save(
        out / "Seven_tasks.tiff", compression="tiff_lzw", dpi=(DPI, DPI)
    )
    plt.close(fig)
