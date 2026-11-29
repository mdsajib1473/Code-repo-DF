import json, pandas as pd, numpy as np
from PIL import Image
exec(open("fig89.py").read())
D = json.load(open("/tmp/po/manuscript_numbers.json"))
T = pd.read_csv("/tmp/po/tables/Table_S2_probe.csv")
f = draw_fig8(T, 12); f.savefig("Figure_8_probe.pdf", bbox_inches="tight"); f.savefig("Figure_8_probe.png", dpi=300, bbox_inches="tight")
cal = pd.read_csv("calibration_summary.csv")
g = []
for e in ("finetuned", "comp_matched"):
    for m in ("xception", "efficientnet_b4"):
        for l, ln in ((1, "fake"), (0, "real")):
            g.append({"exp": e, "model": m, "label": l, **{k: D[f"gradcam_{e}_{m}_{ln}_{k}_pct"] / 100 for k in ("inner_face", "boundary", "outside")}})
gcs = pd.DataFrame(g)
area = {k: D[f"gradcam_area_{k}_pct"] / 100 for k in ("inner_face", "boundary", "outside")}
src = np.asarray(Image.open("/tmp/po/figures/Figure_9_trustworthiness.png").convert("RGB"))
maps = {}
for x0, key in zip((182, 866, 1550, 2233), [("finetuned", "xception"), ("finetuned", "efficientnet_b4"), ("comp_matched", "xception"), ("comp_matched", "efficientnet_b4")]):
    maps[key] = src[1371:1878, x0:x0 + 507]
f = draw_fig9(cal, gcs, area, maps); f.savefig("Figure_9_trustworthiness.pdf", bbox_inches="tight"); f.savefig("Figure_9_trustworthiness.png", dpi=300, bbox_inches="tight")
gcs.to_csv("gradcam_region_summary.csv", index=False)
print("ok")
