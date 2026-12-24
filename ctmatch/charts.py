"""Static PNG charts (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def funnel_chart(counts: dict, path: str | Path, title: str = "Pre-screening match funnel") -> Path:
    labels = list(counts)
    vals = list(counts.values())
    total = vals[0] or 1
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=120)
    y = list(range(len(vals)))[::-1]
    ax.barh(y, vals, color=BLUE, height=0.62, edgecolor="white", linewidth=2)
    for yi, v, lab in zip(y, vals, labels):
        ax.text(v + total * 0.01, yi, f"{v:,}  ({v / total:.1%})", va="center", color=TEXT, fontsize=10)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TEXT, fontsize=10)
    ax.set_xlim(0, total * 1.25)
    ax.set_xlabel("Patient-trial pairs", color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=TEXT2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Synthetic data. Pre-screening aid only; eligibility is decided by clinicians.", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def parser_metrics_chart(results: dict, path: str | Path, title: str = "Parser precision / recall by criterion type (test split)") -> Path:
    types = [t for t, m in results["per_type"].items() if m["support"] or m["fp"]]
    prec = [results["per_type"][t]["precision"] or 0 for t in types]
    rec = [results["per_type"][t]["recall"] or 0 for t in types]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=120)
    x = range(len(types))
    w = 0.38
    ax.bar([i - w / 2 for i in x], prec, width=w, color=BLUE, label="Precision", edgecolor="white", linewidth=2)
    ax.bar([i + w / 2 for i in x], rec, width=w, color=ORANGE, label="Recall", edgecolor="white", linewidth=2)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{t}\n(n={results['per_type'][t]['support']})" for t in types], color=TEXT, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
