"""Redraw Fig. 7 (balanced accuracy at t = 0.5 under the controls) from manuscript_numbers.json."""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from fig89 import MODELS, ML, SKY, BLUE, PURPLE, RED

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = [("enh", "Enhancement-matched"), ("comp", "Compression, re-encoded test"), ("comp_orig", "Compression, original test"),
        ("joint", "Joint control, matched test"), ("joint_orig", "Joint control, original test")]


def draw_fig7(BA, labels, std_ba):
    fig, ax = plt.subplots(figsize=(9.2, 4.0)); n = len(labels); w = 0.8 / n; x = np.arange(len(MODELS))
    cols = [SKY, BLUE, "#003F66", "#E7A9CF", PURPLE][:n]
    for k in range(n):
        ax.bar(x + (k - (n - 1) / 2) * w, BA[:, k], w * 0.92, color=cols[k], label=labels[k], edgecolor="black", lw=0.3)
        for i in range(len(MODELS)):
            ax.text(x[i] + (k - (n - 1) / 2) * w, BA[i, k] + 0.01, f"{BA[i, k]:.2f}", ha="center", fontsize=8.6)
    ax.axhline(std_ba, ls="--", lw=0.9, color=RED); ax.text(2.45, std_ba + 0.012, "standard training", fontsize=9.5, color=RED, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([ML[m] for m in MODELS]); ax.set_ylim(0.5, 1.08); ax.set_ylabel("Balanced accuracy (t = 0.5)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9.3)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=os.path.join(HERE, "..", "results"), help="folder with manuscript_numbers.json")
    p.add_argument("--out", default=".", help="output folder")
    a = p.parse_args()
    with open(os.path.join(a.results, "manuscript_numbers.json")) as f:
        D = json.load(f)
    BA = np.array([[D[f"{k}_full_{m}_bal_acc"] for k, _ in KEYS] for m in MODELS])
    std = min(D[f"indomain_full_{m}_bal_acc"] for m in MODELS)
    fig = draw_fig7(BA, [l for _, l in KEYS], std)
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "Figure_7_threshold_shift.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(a.out, "Figure_7_threshold_shift.png"), dpi=300, bbox_inches="tight")
    print(BA)


if __name__ == "__main__":
    main()
