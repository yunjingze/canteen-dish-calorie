# -*- coding: utf-8 -*-
"""Training curves of the canteen head, drawn from the recorded run tables.

The canteen head was trained online on CNFOOD-241, so neither a history.csv nor
a per-epoch log survived in results/runs/; the numbers live in the tracked run
tables (results/tables/cn241_21*.json, key "history"), which is what this script
reads. Nothing here is hand-typed: change a run and the figure follows.

Two panels side by side, both on validation top-1 because that is the criterion
the checkpoint and the thresholds are selected on:

* (a) the same recipe from ImageNet weights against 241-class pre-training
  (cn241_21 vs cn241_21_pre);
* (b) the deployed run against the three interventions reported as negatives
  (stronger photometric augmentation, class-balanced loss, focal loss).

Run: python scripts/make_cn_training_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
TABLES = ROOT / "results/tables"

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

BLUE = "#2f6df6"
GREEN = "#16a34a"
ORANGE = "#e0562a"
PURPLE = "#7a5af8"
GREY = "#374151"


def load(tag: str) -> tuple[list[int], list[float], int]:
    """Epoch numbers, validation top-1 in percent, and the selected epoch."""
    res = json.loads((TABLES / f"{tag}.json").read_text("utf-8"))
    hist = res["history"]
    epochs = [h["epoch"] for h in hist]
    val = [h["val_acc"] * 100 for h in hist]
    return epochs, val, res["best_epoch"]


def main() -> None:
    # Authored 3.5 in wide and printed at 0.82 of a column, so every size below is
    # scaled by 0.82 on the page; the titles are kept short for that reason.
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.75), sharex=True)

    # (a) what the 241-class stage buys.
    for tag, label, colour, marker in (
        ("cn241_21", "ImageNet init", GREY, "o"),
        ("cn241_21_pre", "241-class pre-training", BLUE, "s"),
    ):
        ep, val, best = load(tag)
        axes[0].plot(ep, val, color=colour, marker=marker, ms=3, lw=1.4, label=label)
        axes[0].annotate(f"{val[best - 1]:.1f}", (best, val[best - 1]),
                         textcoords="offset points", xytext=(5, -10),
                         fontsize=7, color=colour)
    axes[0].set_ylabel("Validation top-1 (%)")
    axes[0].set_title("(a) What Chinese pre-training buys", pad=3)
    axes[0].set_ylim(70, 90)
    axes[0].legend(frameon=False, fontsize=6.4, loc="lower right")

    # (b) the three interventions that did not survive.
    for tag, label, colour, marker in (
        ("cn241_21_pre", "deployed (cross-entropy)", BLUE, "s"),
        ("cn241_21_strong", "+ stronger photometric aug.", ORANGE, "^"),
        ("cn241_21_bal", "+ class-balanced loss", PURPLE, "v"),
        ("cn241_21_focal", "+ focal loss ($\\gamma$=1)", GREEN, "D"),
    ):
        ep, val, _ = load(tag)
        axes[1].plot(ep, val, color=colour, marker=marker, ms=3, lw=1.4, label=label)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation top-1 (%)")
    axes[1].set_title("(b) The three interventions, all within noise", pad=3)
    axes[1].set_ylim(68, 88.5)
    axes[1].legend(frameon=False, fontsize=6.0, loc="lower right")

    for ax in axes:
        ax.set_xticks(range(1, 9))
        ax.grid(axis="y", color="#e5e7eb", lw=0.5)
        ax.set_axisbelow(True)

    fig.tight_layout()
    out = FIG / "cn_training_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()