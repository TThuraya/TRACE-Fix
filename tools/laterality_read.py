#!/usr/bin/env python3
"""Read the laterality battery: per case, the image half each condition's mask lands on, the battery class, and the
battery's validation checks (repeatability, planted rationales). Default cohort: the evaluation cohort of the design
split; the side readout and later steps read the JSON output (halves, Dice and classes per case) of each cohort.

Half readout: centroid of the mask relative to the spine midline of that condition's image (margin 3 % of the width,
tools/mirror_position.py), mapped to the ORIGINAL frame (flip conditions are mirrored back) and expressed relative to
the half of the case's target in the original image: +1 target half, -1 opposite, 0 midline / empty.

Classification:
  word used        native and qswap on opposite halves; mapping correct (native +1) or inverted (native -1)
  word ignored     native and qswap on the same half
  content-driven   the box moved with the anatomy when the image was mirrored: in the ORIGINAL frame, flip lands on
                   the same half as native; position-driven: it kept its image half, i.e. the opposite half once
                   mapped back
  second read      flipswap vs qswap, same rule; agreement with the first read reported
  mechanism        ignored + position-driven, ignored + content-driven, inverted mapping (for the reasoning models
                   split by the side the rationale claims, claim reader v2) or correct mapping; unreadable when a
                   needed half is 0
Usage: laterality_read.py [--cohort totalseg_c1_devb]  ->  results/laterality/c1_<cohort>.{json,md}
"""
import argparse, collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from mirror_position import midline, MARGIN
from tracefix.issues.claims import image_side_claim

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
FAIL = 0.5
PAIRED = {"kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right"}


def half(mk, lab, hu):
    """Signed image half of the mask (+1 image right, -1 image left, 0 within the margin or empty), in its own frame."""
    if not mk.any():
        return 0
    m, _ = midline(lab, hu)
    dx = np.nonzero(mk)[1].mean() - m
    return 0 if abs(dx) < MARGIN * mk.shape[1] else int(np.sign(dx))


def classify(h):
    """h: {cond: half relative to the target (+1/-1/0), original frame}."""
    out = {}
    n, s = h.get("native", 0), h.get("qswap", 0)
    if n and s:
        out["word"] = "ignored" if n == s else ("used:correct" if n == 1 else "used:inverted")
    else:
        out["word"] = "unreadable"
    f = h.get("flip", 0)
    out["drive"] = "unreadable" if not (n and f) else ("content" if f == n else "position")
    fs = h.get("flipswap", 0)
    out["drive2"] = "unreadable" if not (s and fs) else ("content" if fs == s else "position")
    if "posmirror" in h:
        pm = h["posmirror"]
        out["posmirror"] = "unreadable" if not (n and pm) else ("moved" if pm != n else "stayed")
    w, d = out["word"], out["drive"]
    if "unreadable" in (w, d):
        out["mechanism"] = "unreadable"
    elif w == "ignored":
        out["mechanism"] = "ignored+position" if d == "position" else "ignored+content"
    elif w == "used:inverted":
        out["mechanism"] = "inverted"
    else:
        out["mechanism"] = "correct-mapping"
    return out


def load(model, cohort, plant=None):
    f = P3 / f"results/laterality/{model}_{cohort}{'_' + plant if plant else ''}.jsonl"
    if not f.exists():
        return {}
    recs = collections.defaultdict(dict)
    for l in f.read_text().splitlines():
        r = json.loads(l)
        recs[r["case"]["key"]][r["condition"]] = r
    return recs


def read_model(model, cohort, coh, plant=None, cache=None):
    recs = load(model, cohort, plant)
    if not recs:
        return []
    tag = f"{model}_{plant}" if plant else model
    pres = TS.PRESENTATION[model]
    rows = []
    for c in coh:
        if c["key"] not in recs or "native" not in recs[c["key"]]:
            continue
        mf = P3 / f"results/laterality/masks/{tag}/{c['key']}.npz"
        if not mf.exists():
            continue
        ms = np.load(mf)
        k = (c["case_id"], c["z"], pres)
        if k not in cache:
            lab = TS.present(c["case_id"], c["z"], pres)[1]
            hu = TS.present_hu(c["case_id"], c["z"], pres)[0]
            cache[k] = (lab, hu)
        lab, hu = cache[k]
        labF, huF = lab[:, ::-1], hu[:, ::-1]
        tside = half(lab == TS.label_id(c["target"]), lab, hu)               # target's own half, image frame
        h = {}
        for cond in ms.files:
            flipped = cond.startswith("flip")
            raw = half(ms[cond], labF if flipped else lab, huF if flipped else hu)
            h[cond] = (-raw if flipped else raw) * tside                     # original frame, relative to target
        r = recs[c["key"]]
        row = {"key": c["key"], "case_id": c["case_id"], "target": c["target"], "target_half_img": tside,
               "halves": h, "dice": {k2: v["mask"]["dice"] for k2, v in r.items()},
               "text": {k2: (v["reasoning"] or {}).get("text") for k2, v in r.items()} if model in ("vr", "medreasoner") else None,
               **classify(h)}
        if row["text"] is not None:                                          # side claimed by the rationale (reader v2)
            cl = image_side_claim(row["text"].get("native"))
            truth = {1: "right", -1: "left"}.get(tside)
            row["claim"] = None if cl is None or truth is None else ("mixed" if cl == "both" else ("correct" if cl == truth else "inverted"))
            if row["mechanism"] == "inverted":
                row["mechanism"] = {"inverted": "inverted+claim-inverted", "correct": "inverted+claim-correct"}.get(row["claim"], "inverted+no-claim")
        rows.append(row)
    return rows


def table(rows, md, title):
    md.append(f"### {title}\n")
    md.append("| subset | n | word used: correct | word used: inverted | word ignored | unreadable | content-driven | position-driven | second read agrees |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for name, sub in (("paired, native success", [r for r in rows if r["target"] in PAIRED and r["dice"]["native"] >= FAIL]),
                      ("paired, native failure", [r for r in rows if r["target"] in PAIRED and r["dice"]["native"] < FAIL]),
                      ("liver / spleen, success", [r for r in rows if r["target"] not in PAIRED and r["dice"]["native"] >= FAIL]),
                      ("liver / spleen, failure", [r for r in rows if r["target"] not in PAIRED and r["dice"]["native"] < FAIL])):
        w = collections.Counter(r["word"] for r in sub); d = collections.Counter(r["drive"] for r in sub)
        both = [r for r in sub if "unreadable" not in (r["drive"], r["drive2"])]
        agree = sum(r["drive"] == r["drive2"] for r in both)
        md.append(f"| {name} | {len(sub)} | {w['used:correct']} | {w['used:inverted']} | {w['ignored']} | {w['unreadable']} | "
                  f"{d['content']} | {d['position']} | {agree}/{len(both)} |")
    md.append("")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="totalseg_c1_devb"); a = ap.parse_args()
    coh = json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]
    cache, out = {}, {}
    md = [f"# C1 laterality battery · {a.cohort} (dev_b, development data, descriptive)\n",
          "Halves are read against the spine midline and expressed relative to the requested target. *word used*: the box "
          "moves to the other side when the twin is requested; *correct* / *inverted*: which way the native request "
          "lands. *content-driven*: mirroring the image moves the box with the anatomy; *position-driven*: the box stays "
          "on the same image half. Second read: the same factor from flipswap vs qswap.\n"]
    for key, name in MODELS:
        rows = read_model(key, a.cohort, coh, cache=cache)
        if not rows:
            continue
        out[name] = {"battery": rows}
        md.append(f"## {name} · {len(rows)} cases\n")
        table(rows, md, "Battery classes")
        mech = collections.Counter((r["target"] in PAIRED, r["dice"]["native"] < FAIL, r["mechanism"]) for r in rows)
        md.append("Mechanism of the failures: paired " + ", ".join(f"{m} {v}" for (p, f, m), v in sorted(mech.items()) if p and f) +
                  "; liver / spleen " + ", ".join(f"{m} {v}" for (p, f, m), v in sorted(mech.items()) if not p and f) + ".\n")
        if key in ("vr", "medreasoner"):
            pr = [r for r in rows if r["target"] in PAIRED]
            ct = collections.Counter((r.get("claim"), r["word"]) for r in pr)
            md.append("Rationale claim against output side on the paired organs (claim reader v2 × battery word class): " +
                      "; ".join(f"claim {c} & {w}: {v}" for (c, w), v in sorted(ct.items(), key=lambda x: (str(x[0][0]), x[0][1]))) + ".\n")
        pm = collections.Counter(r.get("posmirror") for r in rows if "posmirror" in r)
        if pm:
            md.append(f"Position-code mirror (exploratory): box moved {pm['moved']}, stayed {pm['stayed']}, unreadable {pm['unreadable']}.\n")
        rep = [r for r in rows if "native_repeat" in r["halves"]]
        if rep:
            same_h = sum(r["halves"]["native_repeat"] == r["halves"]["native"] for r in rep)
            dd = [abs(r["dice"]["native_repeat"] - r["dice"]["native"]) for r in rep]
            md.append(f"Repeatability (validation a): same half {same_h}/{len(rep)}; |Δ Dice| median {np.median(dd):.3f}, max {max(dd):.3f}.\n")
        if key == "vr":
            for plant, expect in (("fixedside", "ignored"), ("inverted", "used:inverted")):
                pr = read_model(key, a.cohort, coh, plant=plant, cache=cache)
                if pr:
                    out[name][plant] = pr
                    ok = sum(r["word"] == expect for r in pr); rd = sum(r["word"] != "unreadable" for r in pr)
                    md.append(f"Plant *{plant}* (validation c): class '{expect}' in {ok}/{rd} readable cases "
                              f"({collections.Counter(r['word'] for r in pr).most_common()}).\n")
    (P3 / "results/laterality").mkdir(parents=True, exist_ok=True)
    (P3 / f"results/laterality/c1_{a.cohort}.json").write_text(json.dumps(out))
    (P3 / f"results/laterality/c1_{a.cohort}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
