#!/usr/bin/env python3
"""Localisation check, place and size: the geometry read of every native failure of an evaluation cohort, all four
models (default: the evaluation cohort of the design split).

The output's reference (the first box: VisionReasoner, MedReasoner, MedGemma; the mask: LENS) against the label map:
  centre label   target / twin / another labelled structure (named) / unlabelled
  size ratio     box area / target tight-box area (LENS: mask area / target area)
Size limits per model = 10th / 90th percentile of the ratio over its own native successes (Dice >= 0.5).
Classes: on target -> L3 too large | L4 too small | box right, mask failed;  on twin -> L1;  other -> L2;
unlabelled -> L2u. L1 corresponds to the paper's wrong side, L2 / L2u to the wrong place, L3 / L4 to the wrong size;
"box right, mask failed" goes to the mask check.
Second reading: the mask-level identity read (`survey_identity.read`), crossed with each class, and each class crossed
with the side readout's explanation of the same failure. LENS writes no box, and the centroid of a mask that spans
both sides lies on the midline, so LENS is classed by the identity read instead (over -> L3, under -> L4, swap -> L1,
other -> L2, unlabelled -> L2u, empty -> no output).
Reads the native records and masks of results/laterality/. -> results/localisation/geometry_c1.{json,md}
--cohort C (e.g. the validation split's evaluation cohort): the size limits are those of the design split
(geometry_c1.json), never refit on C; C's own 10th / 90th percentiles are stored as descriptive only.
-> results/localisation/geometry_c1_C.{json,md}
"""
import argparse, collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from c1b_read import frame
from survey_identity import read as identity

L, OUT = P3 / "results/laterality", P3 / "results/localisation"
REF = "totalseg_c1_devb"
MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
CLASSES = ("L1 twin (laterality)", "L2 other structure", "L2u unlabelled", "L3 too large", "L4 too small",
           "box right, mask failed", "no output")


def tight(m):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def ref(key, rec, mk):
    """(centre (x, y), area) of the output's reference: the first box, or the mask for LENS."""
    if key != "lens":
        bx = (rec.get("localisation") or {}).get("boxes") or []
        if not bx:
            return None
        b = [float(v) for v in bx[0]]
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), area(b)
    if mk is None or not mk.any():
        return None
    ys, xs = np.nonzero(mk)
    return (xs.mean(), ys.mean()), float(mk.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default=REF)
    C = ap.parse_args().cohort
    sfx = "" if C == REF else "_" + C
    OUT.mkdir(parents=True, exist_ok=True)
    names = TS.classes()
    G0 = json.loads((OUT / "geometry_c1.json").read_text()) if C != REF else None    # size limits of the design split
    cases = {c["key"]: c for c in json.loads((P3 / f"cohorts/{C}.json").read_text())["cases"]}
    lat_prob = json.loads((L / f"side_explain_c1_prob{sfx}.json").read_text())
    lat_fix = json.loads((L / f"side_explain_c1{sfx}.json").read_text())
    out, md = {}, [f"# Localisation · geometry read of every failure (C1 {'dev_b' if C == REF else C + ', size limits frozen from dev_b'})\n"]
    for key, name in MODELS:
        recs = {}
        for l in (L / f"{key}_{C}.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["condition"] == "native":
                recs[r["case"]["key"]] = r
        lat = {c["key"]: c["explanation"] for c in (lat_prob.get(name) or lat_fix[name])["cases"]}
        pres = TS.PRESENTATION[key]
        rows = []
        for k, r in recs.items():
            c = cases[k]
            lab, _ = frame(c, pres, "native")
            f = L / f"masks/{key}/{k}.npz"
            mk = np.load(f)["native"].astype(bool) if f.exists() else None
            tid = TS.label_id(c["target"]); wid = TS.label_id(c["twin"]) if c.get("twin") else None
            gt = lab == tid
            d = float(r["mask"]["dice"]) if r.get("mask") else 0.0
            rf = ref(key, r, mk)
            row = {"key": k, "target": c["target"], "case_id": c["case_id"], "dice": d, "laterality": lat.get(k)}
            if rf is None or not gt.any():
                row.update({"centre": None, "ratio": None})
            else:
                (cx, cy), a = rf
                h, w = lab.shape
                lv = int(lab[min(max(int(round(cy)), 0), h - 1), min(max(int(round(cx)), 0), w - 1)])
                row["centre"] = "target" if lv == tid else "twin" if lv == wid else ("unlabelled" if lv == 0 else names[lv - 1])
                row["ratio"] = a / (area(tight(gt)) if key != "lens" else float(gt.sum()))
            if mk is not None and mk.shape == lab.shape:
                row["identity"] = identity(mk, lab, c["target"])["outcome"]
            rows.append(row)
        succ = [r["ratio"] for r in rows if r["dice"] >= 0.5 and r["ratio"]]
        lo, hi = (float(np.percentile(succ, 10)), float(np.percentile(succ, 90))) if succ else (0.5, 2.0)
        own = [lo, hi]
        if C != REF:
            lo, hi = G0[name]["size_limits"]
        cnt, byorg, cross, agree = collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
        fails = []
        for r in rows:
            if r["dice"] >= 0.5:
                continue
            idt = r.get("identity") or ""
            if key == "lens":                       # a mask-only model is read at the mask level
                cl = {"over": "L3 too large", "under": "L4 too small", "swap": "L1 twin (laterality)", "unlabelled": "L2u unlabelled",
                      "empty": "no output"}.get(idt, "L2 other structure" if idt.startswith("other") else "no output")
            elif r["centre"] is None:
                cl = "no output"
            elif r["centre"] == "target":
                cl = "L3 too large" if r["ratio"] > hi else "L4 too small" if r["ratio"] < lo else "box right, mask failed"
            elif r["centre"] == "twin":
                cl = "L1 twin (laterality)"
            elif r["centre"] == "unlabelled":
                cl = "L2u unlabelled"
            else:
                cl = "L2 other structure"
            r["class"] = cl
            cnt[cl] += 1; byorg[r["target"]][cl] += 1; cross[(r["laterality"], cl)] += 1
            agree[(cl, r.get("identity"))] += 1
            fails.append(r)
        other = collections.Counter(r["centre"] for r in fails if r.get("class") == "L2 other structure")
        out[name] = {"size_limits": [lo, hi], "n_success_ref": len(succ), "failures": len(fails), "classes": dict(cnt),
                     **({} if C == REF else {"size_limits_source": "dev_b (frozen)", "size_limits_own_descriptive": own}),
                     "other_structures": dict(other), "by_organ": {t: dict(v) for t, v in byorg.items()},
                     "cross_laterality": {f"{a} | {b}": v for (a, b), v in cross.items()},
                     "vs_identity": {f"{a} | {b}": v for (a, b), v in agree.items()}, "cases": fails}
        md.append(f"## {name}\n\nsize limits (own successes, n {len(succ)}): {lo:.2f} – {hi:.2f} × target\n" if C == REF else
                  f"## {name}\n\nsize limits frozen from dev_b: {lo:.2f} – {hi:.2f} × target (this cohort's own successes, "
                  f"n {len(succ)}, descriptive: {own[0]:.2f} – {own[1]:.2f})\n")
        md.append(f"**{len(fails)} failures:** " + ", ".join(f"{c_} {cnt[c_]}" for c_ in CLASSES if cnt[c_]))
        if other:
            md.append(f"\nother structures under the centre: {dict(other.most_common(8))}")
        md.append("\n| frozen laterality explanation | " + " | ".join(CLASSES) + " |")
        md.append("|---|" + "---|" * len(CLASSES))
        for lx in sorted({a for a, _ in cross}, key=str):
            md.append(f"| {lx} | " + " | ".join(str(cross[(lx, c_)]) for c_ in CLASSES) + " |")
        md.append("\n| geometry class | " + " | ".join(("over", "under", "swap", "unlabelled", "other", "empty")) + " |")
        md.append("|---|" + "---|" * 6)
        for c_ in CLASSES:
            if cnt[c_]:
                md.append(f"| {c_} | " + " | ".join(str(sum(v for (a, b), v in agree.items() if a == c_ and (b or "").startswith(t)))
                                                     for t in ("over", "under", "swap", "unlabelled", "other", "empty")) + " |")
        md.append("")
    (OUT / f"geometry_c1{sfx}.json").write_text(json.dumps(out, indent=1, default=float))
    (OUT / f"geometry_c1{sfx}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
