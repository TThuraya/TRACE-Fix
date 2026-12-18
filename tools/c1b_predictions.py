#!/usr/bin/env python3
"""Predicts the effect of two side repairs from the side battery on the design cohort (`totalseg_c1_devb`), before
the fresh design-split cohort (`totalseg_c1fresh_devb`) is run.

For each model and paired organ (left and right kidney, left and right upper lobe), the share of masks on the
correct side of the image:
  native        the organ requested on the original image
  mirror        repair 1, the image shown mirrored and the mask mirrored back: predicted by the battery's
                mirrored-image share
  sideswap      repair 2, the opposite side word requested: predicted by the battery's twin requests that land on
                this organ's side
Tests on the fresh cohort (read by `c1b_read.py fresh`): (1) direction: for every cell whose predicted change
(repair - native) is at least 0.20, the change on the fresh cohort has the same sign and is at least 0.10; the
prediction holds if at least 80 % of those cells do; (2) magnitude: mean |fresh share - predicted share| over all
cells.
Reads results/laterality/c1_extra_totalseg_c1_devb.json (`laterality_extra.py`).
Usage: c1b_predictions.py  ->  results/laterality/c1b_predictions.{json,md}
"""
import json, pathlib, sys
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "tools"))
from laterality_extra import wilson, TWIN

PAIRED = ("kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right")
X = json.loads((P3 / "results/laterality/c1_extra_totalseg_c1_devb.json").read_text())
out, md = {}, ["# Repair predictions (from the side battery on dev_b, written before the fresh cohort is run)\n",
               "Share of masks on the correct side (midline excluded). Predicted change = repair − native; cells with "
               "|change| ≥ 0.20 are direction-tested.\n",
               "| model | organ | native | mirror (pred.) | side-word swap (pred.) |", "|---|---|---|---|---|"]


def corr(v):            # share on the correct half for a sides cell
    k = v["right"] if v["correct_right"] else v["readable"] - v["right"]
    return k, v["readable"]


for name, d in X.items():
    out[name] = {}
    for o in PAIRED:
        s, t = d["sides"][o], d["sides"][TWIN[o]]
        kn, nn = corr(s["original"]); km, nm = corr(s["mirrored"])
        kt, nt = corr(t["original"]); ks = nt - kt                     # twin request on THIS organ's half
        cell = {"native": [kn / nn, wilson(kn, nn), nn], "mirror": [km / nm, wilson(km, nm), nm], "sideswap": [ks / nt, wilson(ks, nt), nt]}
        for r in ("mirror", "sideswap"):
            dlt = cell[r][0] - cell["native"][0]
            cell[r + "_change"] = dlt; cell[r + "_tested"] = abs(dlt) >= 0.20
        out[name][o] = cell
        f = lambda r: f"{cell[r][0]:.2f} ({'+' if cell[r + '_change'] >= 0 else ''}{cell[r + '_change']:.2f}{', tested' if cell[r + '_tested'] else ''})"
        md.append(f"| {name} | {o} | {cell['native'][0]:.2f} | {f('mirror')} | {f('sideswap')} |")
nt = sum(c[r + "_tested"] for m in out.values() for c in m.values() for r in ("mirror", "sideswap"))
md.append(f"\nDirection-tested cells: {nt} of {2 * 4 * len(out)}.")
(P3 / "results/laterality/c1b_predictions.json").write_text(json.dumps(out, indent=1))
(P3 / "results/laterality/c1b_predictions.md").write_text("\n".join(md))
print("\n".join(md))
