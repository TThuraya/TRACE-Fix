#!/usr/bin/env python3
"""Contact sheet of cohort cases (explicit query, the first --per-target cases per target) with the outline of the
reference mask, to check rendering, orientation and target before a run. Slices use the default c1 rendering at
native size.
Usage: cohort_sheet.py [--cohort totalseg_dev] [--per-target 1] -> visual_evidence/<cohort>_sheet.png"""
import argparse, json, pathlib, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix.data import totalseg as TS

ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="totalseg_dev"); ap.add_argument("--per-target", type=int, default=1)
a = ap.parse_args()
cases = [c for c in json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"] if c["form"] == "explicit"]
pick, seen = [], {}
for c in cases:
    if seen.get(c["target"], 0) < a.per_target:
        pick.append(c); seen[c["target"]] = seen.get(c["target"], 0) + 1
cols = 5; rows = -(-len(pick) // cols)
fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.5))
for ax in axs.ravel():
    ax.axis("off")
for ax, c in zip(axs.ravel(), pick):
    rgb, gt = TS.render(c["case_id"], c["z"], c["target"])
    ax.imshow(rgb); ax.contour(gt, levels=[0.5], colors="yellow", linewidths=1.2)
    ax.set_title(f"{c['target']}\n{c['case_id']} z={c['z']} · {c['area_px']} px", fontsize=8)
fig.text(0.5, 0.005, "Radiological convention: the patient's right is on the image's LEFT. Yellow = expert mask.",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.02, 1, 1))
out = P3 / f"visual_evidence/{a.cohort}_sheet.png"; out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=110); print(out)
