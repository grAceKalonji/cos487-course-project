"""Figures for the paper, with NO title inside the image (the caption goes under it in LaTeX).

Part 2 feedback: "If you look at figure 3, you already have a figure caption; you should not
include another one in the figure itself."

Reads data/evaluation/results_<level>.json and mrr_by_difficulty_<level>.csv.
Run from the repository root (after the evaluation scripts):
    python -m apps.llm.reporting.plot_results

Saves data/evaluation/figures/ndcg5_by_model.{pdf,png}
      data/evaluation/figures/mrr_by_difficulty_<level>.{pdf,png}
"""
import argparse
import csv
import json

from apps.llm.common import EVAL_DIR, FIG_DIR

ORDER = ["BM25", "SPLADE-ft", "Model1", "Model2", "Model3", "Model4"]
LABELS = {"BM25": "BM25\n(Part 1)", "SPLADE-ft": "SPLADE ft\n(Part 2)", "Model1": "Model 1\nquestion exp.",
          "Model2": "Model 2\nreranking", "Model3": "Model 3\nparagraph exp.", "Model4": "Workflow 4\ncombined"}
COLORS = {"BM25": "#888780", "SPLADE-ft": "#1D9E75", "Model1": "#534AB7", "Model2": "#D85A30",
          "Model3": "#378ADD", "Model4": "#BA7517"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=200, bbox_inches="tight")


def ndcg_chart(metric="ndcg@5 (any)"):
    plt = _plt()
    res = {lv: json.loads((EVAL_DIR / f"results_{lv}.json").read_text()) for lv in ("paragraph", "paper")}
    models = [m for m in ORDER if m in res["paragraph"]["scores"]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.38
    for j, (lv, hatch) in enumerate((("paragraph", ""), ("paper", "//"))):
        xs = [i + (j - 0.5) * width for i in range(len(models))]
        vals = [res[lv]["scores"][m][metric] for m in models]
        bars = ax.bar(xs, vals, width, color=[COLORS[m] for m in models], hatch=hatch,
                      edgecolor="white", label=f"{lv.capitalize()} level")
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(range(len(models)), [LABELS[m] for m in models], fontsize=8)
    ax.set_ylabel("nDCG@5 (Study)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "ndcg5_by_model")
    plt.close(fig)


def difficulty_chart(level):
    plt = _plt()
    rows = list(csv.DictReader(open(EVAL_DIR / f"mrr_by_difficulty_{level}.csv", encoding="utf-8")))
    diffs = [c for c in rows[0] if c != "model"]
    models = [m for m in ORDER if any(r["model"] == m for r in rows)]
    by = {r["model"]: r for r in rows}
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for j, m in enumerate(models):
        xs = [i + (j - (len(models) - 1) / 2) * width for i in range(len(diffs))]
        bars = ax.bar(xs, [float(by[m][d]) for d in diffs], width, color=COLORS[m], label=LABELS[m].replace("\n", " "))
        ax.bar_label(bars, fmt="%.2f", fontsize=6, padding=1)
    ax.set_xticks(range(len(diffs)), [d.replace(" (", "\n(") for d in diffs])
    ax.set_ylabel("MRR (Relevant + Partially Relevant)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    save(fig, f"mrr_by_difficulty_{level}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args()
    ndcg_chart()
    for level in ("paragraph", "paper"):
        difficulty_chart(level)
    print(f"Saved figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()
