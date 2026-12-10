"""Redraw Figs. 8 and 9 from the saved results, reusing the Grad-CAM panels of an existing Fig. 9."""
import argparse
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

from fig89 import draw_fig8, draw_fig9

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_COLUMNS = (182, 866, 1550, 2233)
MAP_KEYS = [("finetuned", "xception"), ("finetuned", "efficientnet_b4"), ("comp_matched", "xception"), ("comp_matched", "efficientnet_b4")]
REGIONS = ("inner_face", "boundary", "outside")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=os.path.join(HERE, "..", "results"),
                   help="folder with manuscript_numbers.json, calibration_summary.csv and tables/Table_S2_probe.csv")
    p.add_argument("--figure9", default="Figure_9_trustworthiness.png", help="existing Fig. 9 PNG (300 dpi) produced by the notebook")
    p.add_argument("--out", default=".", help="output folder")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.results, "manuscript_numbers.json")) as f:
        D = json.load(f)
    T = pd.read_csv(os.path.join(a.results, "tables", "Table_S2_probe.csv"))
    fig = draw_fig8(T, 12)
    fig.savefig(os.path.join(a.out, "Figure_8_probe.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(a.out, "Figure_8_probe.png"), dpi=300, bbox_inches="tight")

    cal = pd.read_csv(os.path.join(a.results, "calibration_summary.csv"))
    rows = []
    for e in ("finetuned", "comp_matched"):
        for m in ("xception", "efficientnet_b4"):
            for l, ln in ((1, "fake"), (0, "real")):
                rows.append({"exp": e, "model": m, "label": l, **{k: D[f"gradcam_{e}_{m}_{ln}_{k}_pct"] / 100 for k in REGIONS}})
    gcs = pd.DataFrame(rows)
    area = {k: D[f"gradcam_area_{k}_pct"] / 100 for k in REGIONS}
    src = np.asarray(Image.open(a.figure9).convert("RGB"))
    maps = {key: src[1371:1878, x0:x0 + 507] for x0, key in zip(MAP_COLUMNS, MAP_KEYS)}
    fig = draw_fig9(cal, gcs, area, maps)
    fig.savefig(os.path.join(a.out, "Figure_9_trustworthiness.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(a.out, "Figure_9_trustworthiness.png"), dpi=300, bbox_inches="tight")
    gcs.to_csv(os.path.join(a.out, "gradcam_region_summary.csv"), index=False)
    print("ok")


if __name__ == "__main__":
    main()
