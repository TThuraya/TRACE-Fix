#!/usr/bin/env python3
"""Mirror-position errors (exploratory, development data, descriptive).

The twin-swap count in survey_identity.py only sees a laterality error when the target has a same-name twin
(kidney_left <-> kidney_right). A model that maps "left" to the wrong image half also fails on unpaired organs, but
its mask then lands on a DIFFERENT organ in the mirror position (spleen -> liver) and is counted as "other".
This script reads every failure on an off-midline target against the target reflected about the patient's midline:

  midline      column centroid of the spine labels (vertebrae, sacrum, spinal cord) in the presented frame;
               fallback (fewer than 20 spine pixels): centroid of the body (HU > -500)
  wrong_side   the mask's centroid lies on the other side of the midline from the target's centroid
               (both at least 3 % of the width away from it)
  mirror hit   wrong_side and Dice(mask, mirrored target) > max(native Dice, 0.3)
Native survey masks (results/survey/masks/<model>/<key>.npz) are read in each model's chosen presentation
(TS.PRESENTATION); the urinary bladder, a midline target, is left out. `midline` is reused by the side readouts
and the pointing meter.

Usage: mirror_position.py [--cohort totalseg_b]  ->  results/survey/mirror_<cohort>.{json,md}
"""
import argparse, collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix.data import totalseg as TS

FAIL, MARGIN, MIN_MIRROR = 0.5, 0.03, 0.3
MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
MIDLINE_TARGETS = {"urinary_bladder"}
SPINE = [i + 1 for i, c in enumerate(TS.classes()) if c.startswith("vertebrae_") or c in ("sacrum", "spinal_cord")]


def midline(lab, hu):
    sp = np.isin(lab, SPINE)
    if sp.sum() >= 20:
        return float(np.nonzero(sp)[1].mean()), "spine"
    return float(np.nonzero(hu > -500)[1].mean()), "body"


def mirror(mask, m):
    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    xm = np.rint(2 * m - xs).astype(int)
    ok = (xm >= 0) & (xm < mask.shape[1])
    out[ys[ok], xm[ok]] = True
    return out


def dice(a, b):
    s = int(a.sum() + b.sum())
    return 0.0 if s == 0 else float(2 * (a & b).sum() / s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="totalseg_b"); a = ap.parse_args()
    coh = [c for c in json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"] if c["target"] not in MIDLINE_TARGETS]
    out, md = {}, [f"# Mirror-position errors · {a.cohort} (exploratory, development data, descriptive)\n",
                   "Failures (native Dice < 0.5) on off-midline targets. *wrong side*: the mask's centroid is across "
                   "the patient's midline (spine) from the target's. *mirror hit*: wrong side and the mask matches the "
                   f"target reflected about the midline better than the target itself (mirror Dice > max(native Dice, "
                   f"{MIN_MIRROR})). The twin swap of `identity_{a.cohort}.md` is the paired-organ special case.\n"]
    cache = {}
    for key, name in MODELS:
        d = P3 / f"results/survey/masks/{key}"
        pres = TS.PRESENTATION[key]
        rows = []
        for c in coh:
            f = d / f"{c['key']}.npz"
            if not f.exists():
                continue
            mk = np.load(f)["native"]
            if (c["case_id"], c["z"], pres) not in cache:
                lab = TS.present(c["case_id"], c["z"], pres)[1]
                hu = TS.present_hu(c["case_id"], c["z"], pres)[0]
                assert hu.shape == lab.shape, (c["key"], hu.shape, lab.shape)
                cache[(c["case_id"], c["z"], pres)] = (lab, midline(lab, hu))
            lab, (m, src) = cache[(c["case_id"], c["z"], pres)]
            gt = lab == TS.label_id(c["target"])
            nd = dice(mk, gt)
            if nd >= FAIL:
                continue
            w = mk.shape[1]
            gx = np.nonzero(gt)[1].mean() - m
            px = np.nonzero(mk)[1].mean() - m if mk.any() else 0.0
            wrong = bool(mk.any() and abs(gx) >= MARGIN * w and abs(px) >= MARGIN * w and np.sign(gx) != np.sign(px))
            md_ = dice(mk, mirror(gt, m))
            rows.append({"key": c["key"], "case_id": c["case_id"], "target": c["target"], "form": c["form"],
                         "native_dice": round(nd, 3), "mirror_dice": round(md_, 3), "wrong_side": wrong,
                         "mirror_hit": bool(wrong and md_ > max(nd, MIN_MIRROR)), "midline_from": src})
        out[name] = rows
        md.append(f"## {name} · {len(rows)} failures on off-midline targets\n")
        md.append("| target | fails | wrong side | mirror hit | median mirror Dice (hits) |")
        md.append("|---|---|---|---|---|")
        for t in [x for x in TS.TARGETS if x in {r["target"] for r in rows}] + ["all"]:
            rs = [r for r in rows if t in ("all", r["target"])]
            hits = [r["mirror_dice"] for r in rs if r["mirror_hit"]]
            md.append(f"| {t} | {len(rs)} | {sum(r['wrong_side'] for r in rs)} ({sum(r['wrong_side'] for r in rs) / max(len(rs), 1):.2f}) | "
                      f"{len(hits)} ({len(hits) / max(len(rs), 1):.2f}) | {np.median(hits) if hits else float('nan'):.2f} |")
        src = collections.Counter(r["midline_from"] for r in rows)
        md.append(f"\nMidline from: {dict(src)}.\n")
    (P3 / f"results/survey/mirror_{a.cohort}.json").write_text(json.dumps(out))
    (P3 / f"results/survey/mirror_{a.cohort}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
