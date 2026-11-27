#!/usr/bin/env python3
"""Plot participant-level tIoU for fixed-anchor and adaptive DART."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/final/participant_method_summary.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../../figs-cnee/dart-anchor-ablation.pdf"),
    )
    args = parser.parse_args()

    values: dict[str, dict[str, float]] = {}
    with args.input.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in {"fixed_anchor", "dart"}:
                continue
            values.setdefault(row["participant_id"], {})[row["method"]] = float(
                row["mean_temporal_iou"]
            )

    participants = sorted(values, key=lambda item: int(item.lstrip("pP")))
    fixed = np.asarray([values[item]["fixed_anchor"] for item in participants])
    adaptive = np.asarray([values[item]["dart"] for item in participants])

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    figure, (axis, delta_axis) = plt.subplots(
        1,
        2,
        figsize=(7.3, 3.35),
        gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.34},
    )
    for index, _participant in enumerate(participants):
        improved = adaptive[index] > fixed[index]
        colour = "#2878B5" if improved else "#C44E52"
        axis.plot([0, 1], [fixed[index], adaptive[index]], color=colour, alpha=0.65, lw=1.2)
        axis.scatter([0, 1], [fixed[index], adaptive[index]], color=colour, s=20, zorder=3)

    means = [float(fixed.mean()), float(adaptive.mean())]
    axis.plot([0, 1], means, color="black", lw=2.2, zorder=4)
    axis.scatter([0, 1], means, color="black", marker="D", s=34, zorder=5)
    axis.set_xticks([0, 1], ["Fixed-anchor DART", "Adaptive DART"])
    axis.set_ylabel("Temporal intersection over union")
    axis.set_xlim(-0.18, 1.18)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    legend_items = [
        Line2D([0], [0], color="#2878B5", marker="o", lw=1.2, label="Improved (9)"),
        Line2D([0], [0], color="#C44E52", marker="o", lw=1.2, label="Decreased (1)"),
        Line2D([0], [0], color="black", marker="D", lw=2.2, label="Mean"),
    ]
    figure.legend(
        handles=legend_items,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
    )

    differences = adaptive - fixed
    positions = np.arange(len(participants))
    colours = np.where(differences > 0, "#2878B5", "#C44E52")
    delta_axis.axhline(0, color="black", linewidth=0.8)
    delta_axis.vlines(positions, 0, differences, color=colours, linewidth=1.3)
    delta_axis.scatter(positions, differences, color=colours, s=24, zorder=3)
    delta_axis.set_xticks(positions, [item.upper() for item in participants], rotation=45)
    delta_axis.set_ylabel("Adaptive minus fixed-anchor tIoU")
    delta_axis.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    delta_axis.spines[["top", "right"]].set_visible(False)
    delta_axis.margins(x=0.06)

    figure.subplots_adjust(top=0.82, bottom=0.22, left=0.09, right=0.98)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
