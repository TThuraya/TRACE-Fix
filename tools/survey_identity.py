#!/usr/bin/env python3
"""What did each prediction land on? TotalSegmentator labels ~117 structures, so a failed mask can be read against
the full label map: the target, its opposite-side twin, another named structure, or unlabelled tissue/air.
That separates choosing the WRONG STRUCTURE (identity) from choosing the right one with the wrong EXTENT, which the
true-box swap cannot (the true box carries both). Development data, descriptive. `read` is reused by the
localisation check (loc_geometry.py) and the loop (loop_run.py).

Per case and condition, from the saved survey masks (results/survey/masks/<model>/<key>.npz):
  outcome  empty
           | over   the mask holds most of the target (recall >= 0.5) but is too large: right place, wrong extent
           | under  mostly on the target (precision >= 0.5) but holds under half of it
           | a MISS (recall and precision < 0.5), read by where the mask lies: swap (largest share on the
             contralateral twin), other:<structure> (on another labelled structure), unlabelled (mostly no label)
  cover    predicted pixels / target pixels
Usage: survey_identity.py [--cohort totalseg_dev] [--presentation auto]  ->  results/survey/identity_<cohort>.{json,md}
(auto: labels in each model's chosen presentation, TS.PRESENTATION, for a survey run with --presentation auto;
default: the native slice)
"""
import argparse, collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix.data import totalseg as TS

FAIL, ON = 0.5, 0.5
MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))


def contralateral(target):
    """As tracefix.scoring.contralateral: a cyst's counterpart is the other kidney and its cysts."""
    side = TS.SIDE[target]
    if side is None:
        return []
    other = target[: -len(side)] + ("right" if side == "left" else "left")
    return [other, other.replace("kidney_cyst", "kidney")] if target.startswith("kidney_cyst") else [other]


def read(mk, lab, target):
    n = int(mk.sum())
    tid = TS.label_id(target)
    gt = lab == tid
    if n == 0:
        return {"outcome": "empty", "cover": 0.0, "dice": 0.0}
    d = float(2 * (mk & gt).sum() / (n + gt.sum()))
    ids, cnt = np.unique(lab[mk], return_counts=True)
    share = dict(zip(ids.tolist(), (cnt / n).tolist()))
    con = {TS.label_id(t) for t in contralateral(target)}
    rec = float((mk & gt).sum() / max(int(gt.sum()), 1))
    cx = np.nonzero(mk)[1].mean() / mk.shape[1]
    side = None if abs(cx - 0.5) < 0.10 else ("left" if cx < 0.5 else "right")      # image half of the mask
    top = max((i for i in share if i not in (0, tid)), key=share.get, default=None)
    if rec >= ON:
        out = "over"
    elif share.get(tid, 0) >= ON:
        out = "under"
    elif share.get(0, 0) >= 0.5 or top is None:
        out = "unlabelled"
    elif top in con:
        out = "swap"
    else:
        out = "other:" + TS.classes()[top - 1]
    return {"outcome": out, "cover": round(n / max(int(gt.sum()), 1), 2), "dice": round(d, 3), "recall": round(rec, 3),
            "on_target": round(share.get(tid, 0), 3), "unlabelled": round(share.get(0, 0), 3), "side": side}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="totalseg_dev"); ap.add_argument("--presentation")
    a = ap.parse_args()
    coh = json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]
    labs = {}
    out, md = {}, [f"# What the predictions landed on · {a.cohort} (development, descriptive)\n",
                   "Failing cases only (native Dice < 0.5). *over*: holds most of the target but too large (right place, "
                   "wrong extent); *under*: on the target, too small; the rest MISS the target: *swap* lies on the "
                   "opposite-side twin, *other* on another labelled structure, *unlabelled* on unlabelled tissue or air.\n"]
    for key, name in MODELS:
        md_dir = P3 / f"results/survey/masks/{key}"
        if not md_dir.exists():
            continue
        rows = []
        for c in coh:
            f = md_dir / f"{c['key']}.npz"
            if not f.exists():
                continue
            pres = TS.PRESENTATION[key] if a.presentation == "auto" else None
            if (c["case_id"], c["z"], pres) not in labs:
                labs[(c["case_id"], c["z"], pres)] = (TS.present(c["case_id"], c["z"], pres)[1] if pres
                                                      else TS.to_display(TS.labels(c["case_id"])[:, :, c["z"]]))
            lab = labs[(c["case_id"], c["z"], pres)]
            ms = np.load(f)
            rows.append({"key": c["key"], "target": c["target"], "form": c["form"],
                         **{k.replace("__", ":"): read(ms[k], lab, c["target"]) for k in ms.files}})
        if not rows:
            continue
        out[name] = rows
        md.append(f"## {name} · {len(rows)} cases\n")
        md.append("| form | fails | empty | over | under | miss: swap | miss: other structure | miss: unlabelled | top 'other' structures |")
        md.append("|---|---|---|---|---|---|---|---|")
        for form in ("explicit", "implicit", "all"):
            fs = [r for r in rows if (form == "all" or r["form"] == form) and r["native"]["dice"] < FAIL]
            o = collections.Counter(r["native"]["outcome"].split(":")[0] for r in fs)
            oth = collections.Counter(r["native"]["outcome"][6:] for r in fs if r["native"]["outcome"].startswith("other:"))
            md.append(f"| {form} | {len(fs)} | {o['empty']} | {o['over']} | {o['under']} | {o['swap']} | {o['other']} | "
                      f"{o['unlabelled']} | {', '.join(f'{k} {v}' for k, v in oth.most_common(4))} |")
        fs = [r for r in rows if r["native"]["dice"] < FAIL]
        for oc in ("over", "miss"):
            cov = [r["native"]["cover"] for r in fs if (r["native"]["outcome"] == "over") == (oc == "over") and r["native"]["outcome"] != "empty"]
            if cov:
                md.append(f"\nMedian cover (pred/target pixels), {oc}: {np.median(cov):.2f} (n={len(cov)}).")
        if any("swap:localisation:gt_box" in r for r in fs):
            g = collections.Counter(r["swap:localisation:gt_box"]["outcome"].split(":")[0] if r["swap:localisation:gt_box"]["dice"] < FAIL else "fixed" for r in fs)
            md.append("\nWith the true box (failures): " + ", ".join(f"{k} {v}" for k, v in g.most_common()) + ".")
        if any("swap:reasoning:oracle" in r for r in fs):
            t = collections.Counter((r["native"]["outcome"].split(":")[0], r["swap:reasoning:oracle"]["outcome"].split(":")[0]) for r in fs)
            md.append("\nNative outcome → outcome with the oracle rationale (failures): " +
                      "; ".join(f"{a}→{b} {v}" for (a, b), v in sorted(t.items(), key=lambda x: -x[1])) + ".")
        lat = [r for r in rows if TS.SIDE[r["target"]]]
        sw = collections.Counter((r["form"], r["native"]["outcome"] == "swap") for r in lat)   # swaps only count as misses
        md.append(f"\nLateral targets, swaps: explicit {sw[('explicit', True)]}/{sw[('explicit', True)] + sw[('explicit', False)]}, "
                  f"implicit {sw[('implicit', True)]}/{sw[('implicit', True)] + sw[('implicit', False)]}.\n")
    (P3 / f"results/survey/identity_{a.cohort}.json").write_text(json.dumps(out))
    (P3 / f"results/survey/identity_{a.cohort}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
