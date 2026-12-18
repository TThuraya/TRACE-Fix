#!/usr/bin/env python3
"""Reasoning claim check on the survey: does the rationale put the target on the correct SIDE OF THE IMAGE?
Under the radiological convention the patient's left is the image's right, so a rationale that maps "left kidney"
to the image's left has made a checkable reasoning error. Read against what the mask then did (survey_identity.py),
this asks whether a wrong-side mask follows a wrong-side claim (a reasoning failure) or a correct one (the error is
after the text: localisation). Models with a rationale only (VisionReasoner, MedReasoner; LENS writes none).

Image-side claim: phrases such as "on the right side of the image", "the image's left", "left half of the scan".
Truth: the half of the image holding the target's centroid; targets whose centroid lies within 10 % of the image
width from the centre are skipped.
Reads results/survey/<model>_<cohort>.jsonl and results/survey/identity_<cohort>.json.
Usage: survey_claims.py [--cohort totalseg_dev] [--presentation auto]  ->  results/survey/claims_<cohort>.{json,md}
(auto: truth in each model's presented frame, TS.PRESENTATION)
"""
import argparse, collections, json, pathlib, re, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix import records as REC
from tracefix.data import totalseg as TS

SIDE_OF_IMAGE = re.compile(
    r"\b(left|right)(?:[- ]hand)?(?:[- ]most)?\s+(?:side|half|part|portion|aspect|region)\s+of\s+the\s+(?:image|scan|picture|slice|figure)"
    r"|\b(?:image|scan|picture|slice)(?:'s|’s)\s+(left|right)\b"
    r"|\bon\s+the\s+(left|right)\s+(?:of|in)\s+the\s+(?:image|scan|picture|slice)", re.I)
MODELS = (("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))


def image_side_claim(text):
    """'left' / 'right' when every image-side phrase agrees, 'both' when they disagree, None when there is none."""
    s = {next(g for g in m.groups() if g).lower() for m in SIDE_OF_IMAGE.finditer(text or "")}
    return s.pop() if len(s) == 1 else ("both" if s else None)


def true_side(gt):
    c = np.nonzero(gt)[1].mean() / gt.shape[1]
    return None if abs(c - 0.5) < 0.10 else ("left" if c < 0.5 else "right")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="totalseg_dev"); ap.add_argument("--presentation")
    a = ap.parse_args()
    ident = json.loads((P3 / f"results/survey/identity_{a.cohort}.json").read_text())
    truth = {}
    out, md = {}, [f"# Reasoning claim check: image side · {a.cohort} (development, descriptive)\n",
                   "Truth is the image half holding the target (radiological convention). *wrong* = the rationale states "
                   "the opposite image side. Mask outcomes from `identity_<cohort>.md`.\n"]
    for key, name in MODELS:
        p = P3 / f"results/survey/{key}_{a.cohort}.jsonl"
        if not p.exists() or name not in ident:
            continue
        outc = {r["key"]: r for r in ident[name]}
        rows = []
        for r in REC.read(p):
            if r["condition"] != "native":
                continue
            c = r["case"]
            pres = TS.PRESENTATION[key] if a.presentation == "auto" else None
            tk = (c["case_id"], c["z"], c["target"], pres)
            if tk not in truth:
                truth[tk] = true_side(TS.present(c["case_id"], c["z"], pres)[1] == TS.label_id(c["target"]) if pres
                                      else TS.render(c["case_id"], c["z"], c["target"])[1])
            ts = truth[tk]
            cl = image_side_claim((r["reasoning"] or {}).get("text"))
            verdict = None if ts is None else ("none" if cl is None else "mixed" if cl == "both" else "right" if cl == ts else "wrong")
            o = outc[c["key"]]["native"]
            rows.append({"key": c["key"], "target": c["target"], "form": c["form"], "lateral_target": TS.SIDE[c["target"]] is not None,
                         "true_side": ts, "claim": cl, "verdict": verdict, "outcome": o["outcome"].split(":")[0], "dice": o["dice"]})
        out[name] = rows
        md.append(f"## {name}\n")
        md.append("| subset | cases with a side | claim states a side | claim right | claim wrong | mixed |")
        md.append("|---|---|---|---|---|---|")
        for lab, sel in (("lateral targets", lambda r: r["lateral_target"]), ("midline-free other targets", lambda r: not r["lateral_target"]),
                         ("all", lambda r: True)):
            rs = [r for r in rows if sel(r) and r["verdict"] is not None]
            v = collections.Counter(r["verdict"] for r in rs)
            md.append(f"| {lab} | {len(rs)} | {len(rs) - v['none']} | {v['right']} | {v['wrong']} | {v['mixed']} |")
        md.append("\nClaim verdict × what the mask did (cases with a side):\n")
        md.append("| claim | n | Dice ≥ 0.5 | over | miss: swap | miss: other | miss: unlabelled | mean Dice |")
        md.append("|---|---|---|---|---|---|---|---|")
        for v in ("right", "wrong", "mixed", "none"):
            rs = [r for r in rows if r["verdict"] == v]
            if not rs:
                continue
            o = collections.Counter("ok" if r["dice"] >= 0.5 else r["outcome"] for r in rs)
            md.append(f"| {v} | {len(rs)} | {o['ok']} | {o['over']} | {o['swap']} | {o['other']} | {o['unlabelled']} | "
                      f"{np.mean([r['dice'] for r in rs]):.3f} |")
        sw = [r for r in rows if r["outcome"] == "swap" and r["dice"] < 0.5]
        v = collections.Counter(r["verdict"] for r in sw)
        md.append(f"\nOf {len(sw)} laterality swaps, the rationale had claimed the wrong side in {v['wrong']}, the right side in "
                  f"{v['right']}, both in {v['mixed']}, and no side in {v['none']}.\n")
    (P3 / f"results/survey/claims_{a.cohort}.json").write_text(json.dumps(out))
    (P3 / f"results/survey/claims_{a.cohort}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
