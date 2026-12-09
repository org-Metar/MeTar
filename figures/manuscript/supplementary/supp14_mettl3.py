from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

WIDTH_MM = 178
HEIGHT_MM = 72
INK = "#263238"
MUTED = "#60717A"
CLOUD = "#A8B3BA"
BLUE = "#246790"
ORANGE = "#A54D2A"
TOP50_FILL = "#E5F0F7"
EXEMPLARS = (
    ("Mirdametinib", "HY-10254", BLUE),
    ("Withaferin A", "HY-N2065", ORANGE),
    ("Telcagepant", "HY-32709", ORANGE),
)


def load_source(source_path: Path) -> pd.DataFrame:
    source = pd.read_csv(source_path, sep="\t", dtype={"catalog_no": str})
    required = {
        "catalog_no", "compound", "metar_rank", "htrf_mean_ir", "htrf_rep1_ir", "htrf_rep2_ir",
    }
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"Missing source columns: {sorted(missing)}")
    if len(source) != 50 or source["catalog_no"].nunique() != 50:
        raise ValueError("Expected one row per 50 HTRF-tested compounds")
    if not source["metar_rank"].between(1, 955).all():
        raise ValueError("MeTar ranks must fall within the 955 ranked compounds")
    replicate_mean = source[["htrf_rep1_ir", "htrf_rep2_ir"]].mean(axis=1)
    if not np.allclose(replicate_mean, source["htrf_mean_ir"], atol=0.001):
        raise ValueError("Stored HTRF means must match the two technical replicate measurements")
    if int(source["metar_rank"].le(50).sum()) != 1:
        raise ValueError("Expected exactly one measured compound in MeTar ranks 1–50")
    return source.sort_values("metar_rank").reset_index(drop=True)


def draw_rank_panel(ax: plt.Axes, source: pd.DataFrame) -> None:
    ax.axvspan(1, 50, color=TOP50_FILL, zorder=0)
    ax.axhline(50, color="#98A5AD", linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    ax.scatter(source["metar_rank"], source["htrf_mean_ir"], c=CLOUD, s=15,
               edgecolors="white", linewidths=0.35, zorder=2)
    offsets = {"HY-10254": (12, 30), "HY-N2065": (18, 3), "HY-32709": (16, 1)}
    for name, catalog_no, color in EXEMPLARS:
        row = source.loc[source["catalog_no"].eq(catalog_no)]
        if len(row) != 1 or row.iloc[0]["compound"] != name:
            raise ValueError(f"Expected one source row for {name} ({catalog_no})")
        record = row.iloc[0]
        x, y = float(record["metar_rank"]), float(record["htrf_mean_ir"])
        ax.scatter(x, y, s=29, color=color, edgecolors="white", linewidths=0.55, zorder=4)
        ax.annotate(name, (x, y), xytext=offsets[catalog_no], textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=color, zorder=5,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.45, "shrinkB": 2.2})
    ax.annotate("Ranks 1–50", (25, 95), xytext=(9, 0), textcoords="offset points",
                color=BLUE, fontsize=8, ha="left", va="top", linespacing=1.15)
    ax.set_xlim(0, 966)
    ax.set_ylim(-8, 98)
    ax.set_xticks([1, 200, 400, 600, 800, 955])
    ax.set_yticks([0, 25, 50, 75])
    ax.set_xlabel("MeTar compound rank", labelpad=5)
    ax.set_ylabel("Mean HTRF inhibition at 20 μM (%)", labelpad=5)


def draw_replicate_panel(ax: plt.Axes, source: pd.DataFrame) -> None:
    for index, (name, catalog_no, color) in enumerate(EXEMPLARS):
        row = source.loc[source["catalog_no"].eq(catalog_no)]
        if len(row) != 1 or row.iloc[0]["compound"] != name:
            raise ValueError(f"Expected one source row for {name} ({catalog_no})")
        record = row.iloc[0]
        y = len(EXEMPLARS) - 1 - index
        replicates = record[["htrf_rep1_ir", "htrf_rep2_ir"]].to_numpy(dtype=float)
        mean = float(record["htrf_mean_ir"])
        ax.plot([replicates.min(), replicates.max()], [y, y], color="#9CAAB2", linewidth=1.05, zorder=2)
        # Vertical offsets separate replicate markers from the mean marker;
        # the measured inhibition values remain encoded by their x positions.
        ax.scatter(replicates, [y - 0.22, y + 0.22], facecolors="white", edgecolors=color,
                   linewidths=0.85, s=25, zorder=3)
        ax.scatter(mean, y, marker="D", color=color, linewidths=0, s=22, zorder=4)
        ax.text(1.1, y + 0.085, name, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8.5, color=INK, clip_on=False)
        ax.text(1.1, y - 0.15, f"Rank {int(record['metar_rank'])}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8, color=MUTED, clip_on=False)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 2.58)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.set_xlabel("HTRF inhibition at 20 μM (%)", labelpad=5)
    ax.spines["left"].set_visible(False)
    handles = [
        Line2D([0], [0], marker="D", linestyle="none", color=INK, markersize=4, label="Mean"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white",
               markeredgecolor=INK, markersize=4.8, label="Technical replicate"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncols=2,
              fontsize=8, handletextpad=0.3, columnspacing=0.8, borderaxespad=0, borderpad=0)


def render_figure14(source_path: Path, output: Path) -> None:
    source = load_source(source_path)
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.72, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.major.width": 0.68, "ytick.major.width": 0.68,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    ax_rank = fig.add_axes((0.093, 0.19, 0.428, 0.68))
    ax_examples = fig.add_axes((0.612, 0.19, 0.209, 0.68))
    fig.text(0.014, 0.93, "a", fontsize=10.5, fontweight="bold", va="center", ha="left")
    fig.text(0.563, 0.93, "b", fontsize=10.5, fontweight="bold", va="center", ha="left")
    draw_rank_panel(ax_rank, source)
    draw_replicate_panel(ax_examples, source)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for text in fig.findobj(mpl.text.Text):
        if text.get_text() and text.get_visible():
            bounds = text.get_window_extent(renderer)
            if not (canvas.contains(bounds.x0, bounds.y0) and canvas.contains(bounds.x1, bounds.y1)):
                raise ValueError(f"Text is clipped: {text.get_text()}")
    stem = output / "Supplementary_Figure14"
    for extension in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=600, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render supplied METTL3/METTL14 rank and HTRF measurements.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render_figure14(args.source, args.output)


if __name__ == "__main__":
    main()
