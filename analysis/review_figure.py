"""Draw the measured-source budget curve and external paired results from local analysis outputs."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from paths import WORK
from plate_style import TEAL, BLUE, SLATE, INK, GRID, finish
from resolution import policy_order


def add_budget_panel(fig):
    """Make room under the source-reversal panels and retain their original proportions."""
    height = fig.get_figheight()
    fig.set_figheight(height + 1.42)
    scale = height / fig.get_figheight()
    offset = 1 - scale
    for ax in fig.axes:
        x, y, w, h = ax.get_position().bounds
        ax.set_position([x, offset + y * scale, w, h * scale])
    for item in fig.texts:
        x, y = item.get_position()
        item.set_position((x, offset + y * scale))
    for line in fig.artists:
        if isinstance(line, Line2D) and line.get_transform() == fig.transFigure:
            line.set_ydata(offset + np.asarray(line.get_ydata()) * scale)
    profiles = pd.read_csv(WORK / "ordinal/fine-score-features.csv")
    measures = pd.read_csv(WORK / "tracing/hsieh-source-table.csv")
    ranks = {"Ordinal": [], "Nearest": []}
    for loc, ff in profiles.groupby("placement"):
        ref = measures[measures.placement == loc]
        winner = ref.loc[ref.measured.idxmax(), "candidate"]
        for name, score in [("Ordinal", "ordinal"), ("Nearest", "nearest")]:
            ranks[name].append(
                policy_order(ff, score).candidate.tolist().index(winner) + 1
            )
    ax = fig.add_axes([0.17, 0.073, 0.48, 0.098])
    k = np.arange(1, 6)
    ax.axvspan(2.82, 3.18, color="#e3efed", zorder=0)
    for name, color, marker, ls in [
        ("Nearest", BLUE, "s", "--"),
        ("Ordinal", TEAL, "o", "-"),
    ]:
        y = [sum(rank <= n for rank in ranks[name]) for n in k]
        ax.plot(
            k,
            y,
            color=color,
            marker=marker,
            lw=1.5,
            ms=5 if name == "Nearest" else 3,
            markerfacecolor="white" if name == "Nearest" else color,
            linestyle=ls,
            label=name,
        )
    ax.set(
        xlim=(0.8, 5.18),
        ylim=(-0.1, 3.28),
        xticks=k,
        yticks=[0, 1, 2, 3],
        xlabel="Candidate nominations per location",
    )
    ax.set_ylabel("Locations hit / 3", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.034, 0.187, "d", weight="bold", fontsize=10, color=INK)
    fig.text(
        0.082,
        0.187,
        "Coverage as the shortlist expands",
        weight="bold",
        fontsize=8.2,
        color=INK,
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.09, 0.5), frameon=False, fontsize=7)
    fig.text(
        0.72,
        0.053,
        "Shading marks the fixed\\nthree-candidate budget.".replace("\\n", "\n"),
        fontsize=6.5,
        color=SLATE,
    )


def external_plate():
    source = pd.read_csv(WORK / "review-budget/adjudication.csv", dtype={"budget": str})
    source = source[source.fit != "CP/MOp/TH"]
    order = [
        ("Hsieh", p, l, "both") for p, l in [("CP", "CP"), ("MOp", "MOp"), ("TH", "TH")]
    ]
    order += [
        ("Yang", p, "ACA", side)
        for side in ["ipsi", "contra"]
        for p in ["1G", "S2D", "S2G"]
    ]
    order += [
        ("Yang", p, l, side)
        for side in ["ipsi", "contra"]
        for p, l in [
            ("1D", "ACA"),
            ("S2C", "ACA"),
            ("S2F", "ACA"),
            ("S3C", "HIP"),
            ("S4C", "CP"),
        ]
    ]
    order += [("Tetzlaff", "5H", loc, "both") for loc in ["Isocortex", "CP"]]
    index = source.set_index(
        ["study", "panel", "lesion", "side", "scope", "budget", "method"]
    )
    fig = plt.figure(figsize=(7.35, 7.4), facecolor="white")
    fig.text(
        0.035,
        0.967,
        "Which measured sources survive a three-place shortlist?",
        fontsize=13,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.934,
        "Each row is a published source profile. Repeated placements, hemispheres and panels share biological material.",
        fontsize=7.5,
        color=SLATE,
    )
    ax = fig.add_axes([0.03, 0.095, 0.93, 0.77])
    ax.set_xlim(0, 12)
    ax.set_ylim(len(order) - 0.45, -0.9)
    ax.axis("off")
    colors = {"hit": TEAL, "miss": "#ae5c39", "unresolved": "#858893"}
    marker = {"hit": "o", "miss": "X", "unresolved": "D"}
    cols = [
        ("all", "3", "ai"),
        ("all", "3", "nearest"),
        ("nonlocal", "3", "ai"),
        ("nonlocal", "3", "nearest"),
        ("all", "triage", "combined"),
    ]
    xs = [5.55, 6.65, 8.15, 9.25, 11.15]
    for i, (study, panel, loc, side) in enumerate(order):
        key = (study, panel, loc, side)
        row = index.loc[(*key, *cols[0])]
        if i in [0, 3, 6, 9, 14, 19]:
            ax.axhline(i - 0.48, color=GRID, lw=0.9)
        if i % 2 == 0:
            ax.axhspan(i - 0.44, i + 0.44, color="#f3f6f6", zorder=-1)
        ax.text(
            0.05,
            i,
            study
            if study != "Yang"
            else "Yang · " + ("fine" if row.family == "named" else "broad"),
            fontsize=6.6,
            va="center",
            weight="bold" if i in [0, 3, 19] else "normal",
            color=INK,
        )
        label = loc if study != "Yang" else loc + " · " + str(row.donor)
        ax.text(1.50, i, label, fontsize=7, va="center", color=INK)
        ax.text(3.6, i, side, fontsize=7, va="center", color=SLATE)
        for x, c in zip(xs, cols):
            cell = index.loc[(*key, *c)]
            val = cell.reported_status
            ax.scatter(
                x,
                i,
                c=colors[val],
                s=26 if val == "miss" else 22,
                marker=marker[val],
                lw=0.5,
            )
            if c[1] == "triage":
                ax.text(
                    x + 0.22,
                    i,
                    str(int(cell.slots)),
                    fontsize=6.5,
                    va="center",
                    color=SLATE,
                )
    for x, name in [(5.98, "Full menu"), (8.65, "Nonlocal"), (11.07, "Triage")]:
        ax.text(
            x,
            -1.65,
            name,
            ha="center",
            fontsize=8,
            weight="bold",
            clip_on=False,
            color=INK,
        )
    for x, name in [(0.05, "Study"), (1.50, "Graft · donor"), (3.6, "Side")]:
        ax.text(x, -0.76, name, fontsize=7, color=SLATE)
    for x, name in zip(xs, ["AI", "Nearest", "AI", "Nearest", "Joint · slots"]):
        ax.text(x, -0.76, name, fontsize=7, ha="center", color=SLATE)
    fig.legend(
        handles=[
            Line2D([], [], marker=marker[v], ls="None", color=colors[v], label=l, ms=5)
            for v, l in [
                ("hit", "All compatible leaders covered"),
                ("miss", "All missed"),
                ("unresolved", "Partial coverage"),
            ]
        ],
        loc="lower left",
        bbox_to_anchor=(0.025, 0.018),
        ncol=3,
        frameon=False,
        fontsize=7,
    )
    finish(fig, "S1")
