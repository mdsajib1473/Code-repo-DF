# Drawing functions for Figs. 8 and 9 (shared by the notebook and this local redraw).
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10.5, "font.weight": "bold",
    "axes.titleweight": "bold", "axes.labelweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, ORANGE, GREEN, RED, SKY, GREY, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#8C8C8C", "#CC79A7"
ML = {"xception": "Xception", "efficientnet_b4": "EfficientNet-B4", "meso4": "Meso4"}
MODELS = ["xception", "efficientnet_b4", "meso4"]

def draw_fig8(T, n_clips):
    cond = ["Original", "Resize only", "GFPGAN applied"]; x = np.arange(len(MODELS)); w = 0.27
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for k, (c, col) in enumerate(zip(cond, [GREY, "#CFCFCF", ORANGE])):
        sub = T[T.condition == c].set_index("model").reindex(MODELS)
        ax.bar(x + (k - 1) * w, sub["mean"], w * 0.92, yerr=[sub["mean"] - sub["min"], sub["max"] - sub["mean"]], capsize=3,
               color=col, label=c, edgecolor="black", lw=0.4, error_kw=dict(lw=1.2))
        for i, v in enumerate(sub["mean"]):
            ax.text(x[i] + (k - 1) * w, sub["max"].iloc[i] + 0.3, f"{v:.1f}", ha="center", fontsize=10)
    ax.axhline(n_clips, ls="--", lw=0.9, color="black")
    ax.text(-0.45, n_clips + 0.3, f"all {n_clips} clips", fontsize=10, ha="left")
    ax.set_xticks(x); ax.set_xticklabels([ML[m] for m in MODELS]); ax.set_ylim(0, n_clips + 2.2); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(f"Real clips flagged fake (of {n_clips})")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return fig

def draw_fig9(cal, gcs, area, maps, masks=None):
    """cal: calibration summary; gcs: Grad-CAM region shares (exp, model, label, inner_face, boundary, outside);
    area: uniform-attention shares; maps: {(exp, model): 2-D difference map or RGB image}."""
    fig = plt.figure(figsize=(12.5, 9.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.42)
    top = outer[0].subgridspec(1, 3, width_ratios=[1.35, 1.0, 0.9], wspace=0.42)
    # (a) class-balanced ECE on the test split
    ax = fig.add_subplot(top[0])
    conds = [("finetuned", "Standard", BLUE), ("enh_matched", "Enh.-matched", SKY), ("comp_matched", "Comp.-matched", "#003F66"), ("joint_matched", "Joint control", PURPLE)]
    w = 0.2; x = np.arange(len(MODELS))
    for k, (e, lab, col) in enumerate(conds):
        v = [cal.query("exp == @e and model == @m and split == 'test'").ece_balanced.iloc[0] for m in MODELS]
        ax.bar(x + (k - 1.5) * w, v, w * 0.92, color=col, label=lab, edgecolor="black", lw=0.3)
    ax.set_xticks(x); ax.set_xticklabels([ML[m] for m in MODELS], fontsize=9.5); ax.set_ylabel("Class-balanced ECE")
    ax.set_title("(a) In-domain test split", loc="left", fontsize=11); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_ylim(0, 0.33)
    # (b) ECE outward (standard training)
    ax = fig.add_subplot(top[1])
    for k, (sp, lab, col) in enumerate([("test", "Test split", BLUE), ("external_dfdc", "DFDC", RED), ("external_celebdf", "Celeb-DF v2", ORANGE)]):
        v = [cal.query("exp == 'finetuned' and model == @m and split == @sp").ece.iloc[0] for m in MODELS]
        ax.bar(x + (k - 1) * 0.27, v, 0.25, color=col, label=lab, edgecolor="black", lw=0.3)
    ax.set_xticks(x); ax.set_xticklabels(["Xcep.", "EffNet-B4", "Meso4"], fontsize=9.5); ax.set_ylabel("ECE"); ax.set_ylim(0, 0.62)
    ax.set_title("(b) Standard models, outward", loc="left", fontsize=11); ax.legend(frameon=False, fontsize=9, loc="upper left")
    # (c) zero-shot
    ax = fig.add_subplot(top[2])
    zs = cal[cal.exp == "zero_shot"].sort_values("ece_balanced")
    names = {"LSDA": "LSDA (3rd party)", "SBI_c23": "SBI c23", "UCF": "UCF", "LSDA_retrain": "LSDA retrain", "SBI_raw": "SBI raw"}
    ax.barh(range(len(zs)), zs.ece_balanced, color=GREEN, edgecolor="black", lw=0.3)
    ax.set_yticks(range(len(zs))); ax.set_yticklabels([names[m] for m in zs.model], fontsize=9.5)
    for i, v in enumerate(zs.ece_balanced):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 0.4); ax.set_xlabel("Class-balanced ECE"); ax.set_title("(c) Zero-shot, all videos", loc="left", fontsize=11)
    # (d) Grad-CAM region shares
    bot = outer[1].subgridspec(2, 3, width_ratios=[1.55, 1, 1], wspace=0.12, hspace=0.32)
    ax = fig.add_subplot(bot[:, 0])
    rows = [(e, m, l) for m in ["xception", "efficientnet_b4"] for e in ["finetuned", "comp_matched"] for l in (1, 0)]
    lab_e = {"finetuned": "std", "comp_matched": "comp."}
    yl, y = [], np.arange(len(rows))[::-1]
    for i, (e, m, l) in enumerate(rows):
        r = gcs.query("exp == @e and model == @m and label == @l").iloc[0]; left = 0
        for k, col in (("inner_face", RED), ("boundary", ORANGE), ("outside", GREY)):
            ax.barh(y[i], 100 * r[k], left=left, color=col, edgecolor="white", lw=0.5, height=0.72)
            if r[k] > 0.08:
                ax.text(left + 50 * r[k], y[i], f"{100 * r[k]:.0f}", ha="center", va="center", fontsize=8.8, color="white" if k != "boundary" else "black")
            left += 100 * r[k]
        yl.append(f"{'Xcep.' if m == 'xception' else 'EffNet'} {lab_e[e]}, {'fake' if l == 1 else 'real'}")
    ax.set_yticks(y); ax.set_yticklabels(yl, fontsize=9.3); ax.set_xlim(0, 100); ax.set_xlabel("Share of Grad-CAM mass (%)")
    ax.axvline(100 * area["inner_face"], color="black", ls="--", lw=1.0)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (RED, ORANGE, GREY)] + [plt.Line2D([], [], color="black", ls="--")],
              ["Inner face", "Boundary", "Outside", f"Inner-face area ({100 * area['inner_face']:.0f}%)"],
              frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9.3)
    ax.set_title("(d) Grad-CAM attention by region", loc="left", fontsize=11)
    # (e-h) mean fake minus real maps
    k = 0
    for i, e in enumerate(["finetuned", "comp_matched"]):
        for j, m in enumerate(["xception", "efficientnet_b4"]):
            ax = fig.add_subplot(bot[i, 1 + j]); im = maps[(e, m)]
            if im.ndim == 2:
                vmax = np.abs(im).max(); ax.imshow(im, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                if masks is not None:
                    ax.contour(masks["inner_face"], levels=[0.5], colors="k", linewidths=0.6)
                    ax.contour(masks["outside"], levels=[0.5], colors="k", linewidths=0.6, linestyles="--")
            else:
                ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"({'efgh'[k]}) {'Standard' if e == 'finetuned' else 'Comp.-matched'}, {ML[m]}", fontsize=9.6, loc="left"); k += 1
    fig.text(0.70, 0.015, "Maps: mean Grad-CAM of fake minus real test faces (red: more on fakes).\nSolid: inner face; dashed: outer boundary.", ha="center", fontsize=9)
    return fig
