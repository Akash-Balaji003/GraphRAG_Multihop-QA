"""Plot retrieval metrics for two systems side by side (one panel each, shared y-axis).

Usage:
    uv run python plot_results.py \
        --dense results/final_dense_retrieval_metrics.json \
        --graph results/final_graph_S2_l0.1_retrieval_metrics.json \
        --metric all_gold --out results/final_dense_vs_graph.png

Reads:   the *_metrics.json files written by eval_retrieval.py
Writes:  a PNG, and prints the plotted numbers as a table.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

# Light-mode colors (validated categorical slots 1-3, text and surface tokens)
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SERIES = {"all": "#257de0", "bridge": "#f47230", "comparison": "#00b894"}
LABELS = {"all": "Overall", "bridge": "Bridge", "comparison": "Comparison"}

METRIC_NAMES = {
    "all_gold": "Questions with every gold paragraph retrieved (all_gold@k)",
    "recall": "Share of gold paragraphs retrieved (recall@k)",
    "hit": "Questions with at least one gold paragraph retrieved (hit@k)",
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def panel_title(data):
    meta = data["meta"]
    if meta["system"] == "dense":
        return "Dense"
    if meta["system"].startswith("graph") and "seeds" in meta:
        return f"Dense + graph (seeds {meta['seeds']}, \u03bb {meta['lambda']})"
    return meta["system"]


def draw_panel(ax, data, metric, ks, n_by_group):
    groups = ["all", "bridge", "comparison"]
    width, step = 0.15, 0.17  # bar width and spacing within a group, in axis units
    for gi, group in enumerate(groups):
        xs, ys = [], []
        for ki, k in enumerate(ks):
            xs.append(ki + (gi - 1) * step)
            ys.append(data["summary"][f"{metric}@{k}"][group]["mean"])
        ax.bar(xs, ys, width=width, color=SERIES[group], label=f"{LABELS[group]} (n={n_by_group[group]})", zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT_PRIMARY)

    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"k = {k}" for k in ks], color=TEXT_PRIMARY)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title(panel_title(data), loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", colors=TEXT_SECONDARY, length=0)
    ax.tick_params(axis="x", colors=TEXT_PRIMARY)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", required=True, help="metrics json of the dense run")
    parser.add_argument("--graph", required=True, help="metrics json of the graph run")
    parser.add_argument("--metric", choices=list(METRIC_NAMES), default="all_gold")
    parser.add_argument("--out", default="results/dense_vs_graph.png")
    args = parser.parse_args()

    dense, graph = load(args.dense), load(args.graph)
    ks = dense["ks"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, facecolor=SURFACE)
    for ax, data in zip(axes, (dense, graph)):
        # group sizes are the same in both files, read them from the saved summary
        n_by_group = {g: data["summary"]["mrr"][g]["n"] for g in ("all", "bridge", "comparison")}
        draw_panel(ax, data, args.metric, ks, n_by_group)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False,
                  fontsize=9, labelcolor=TEXT_PRIMARY, handlelength=1, handleheight=1)

    axes[0].set_ylabel(METRIC_NAMES[args.metric], fontsize=9, color=TEXT_SECONDARY, labelpad=8)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.17, wspace=0.08)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"saved {out}\n")

    # table view of the plotted numbers
    print(f"{args.metric}@k      " + "".join(f"{p:<28}" for p in (panel_title(dense), panel_title(graph))))
    for k in ks:
        for group in ("all", "bridge", "comparison"):
            d = dense["summary"][f"{args.metric}@{k}"][group]["mean"]
            g = graph["summary"][f"{args.metric}@{k}"][group]["mean"]
            print(f"k={k:<3} {LABELS[group]:<12}  {d:<28.3f}{g:<28.3f}")


if __name__ == "__main__":
    main()