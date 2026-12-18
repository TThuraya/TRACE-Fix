#!/usr/bin/env python3
"""Per-case causes of a wrong side from the side-preference score (side_score.py). Default cohort: the evaluation
cohort of the design split. Later steps use these explanations for LENS; the box models are read with
side_prob_read.py.

Per case, the four battery cells S1 (request o, original), S2 (request o', original), S3 (request o, mirrored),
S4 (request o', mirrored) split the native preference S1 = c + w + p + m:
  c  organ prior                       (S1 + S2 + S3 + S4) / 4
  w  request read by anatomy           (S1 - S2 + S3 - S4) / 4
  p  image-position prior (o's side)   (S1 + S2 - S3 - S4) / 4
  m  request mapped to image position  (S1 - S2 - S3 + S4) / 4   (> 0 radiological, < 0 natural-image convention)
sigma per model = 1.4826 x MAD of the placebo shifts S(qpara) - S1, S(shift) - S1. A component is real if
|component| > sigma. A failure (native Dice < 0.5) gets the first label that applies: "side correct, failure
elsewhere" if S1 > sigma; else the cause named by its most negative real component (`NAMES`: c "prefers the twin
organ by appearance", p "fixed image side (ignores the request)", m "side word mapped to the wrong image side",
w "side word read but inverted"); else "undecided" if no component is real and |S1| < 2 sigma; otherwise "twin
preferred, no single driver".
Checks of the readout: v1 sign(S) vs the half of the actual output, >= 75 % of readable cells; v2 median |ΔS| of the
side-word swap vs the placebos; v3 VisionReasoner plants: S favours the organ on the stated side, >= 75 %; v4 LENS
re-run fidelity, median Dice >= 0.9; v5 for claim swaps that moved the mask, sign(r) = the side the original claim
favoured (r = (S_own - S_claimswap) / 2).
Usage: side_read.py  ->  results/laterality/side_explain_c1.{json,md}
       side_read.py --cohort C (another cohort, e.g. of the validation or test split): sigma is taken from the
       design-split output side_explain_c1.json (C has no placebo cells); the same explanation rule; the plant check
       v3 is skipped, and the edit check v5 runs only if C has own-rationale edits.
       -> results/laterality/side_explain_c1_<C>.{json,md}
"""
import argparse, collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix.issues.claims import image_side_claim
from laterality_read import half
from laterality_extra import wilson
from c1b_read import rel_half, frame, recs

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
L = P3 / "results/laterality"
REF = "totalseg_c1_devb"
NAMES = {"c": "prefers the twin organ by appearance", "p": "fixed image side (ignores the request)",
         "m": "side word mapped to the wrong image side", "w": "side word read but inverted"}


def decompose(S):
    s1, s2, s3, s4 = S["native"], S["qswap"], S["flip"], S["flipswap"]
    return {"c": (s1 + s2 + s3 + s4) / 4, "w": (s1 - s2 + s3 - s4) / 4, "p": (s1 + s2 - s3 - s4) / 4, "m": (s1 - s2 - s3 + s4) / 4}


def explain(S1, comp, sig):
    real = {k: v for k, v in comp.items() if abs(v) > sig}
    if S1 > sig:
        return "side correct, failure elsewhere"
    neg = {k: v for k, v in real.items() if v < 0}
    if neg:
        return NAMES[min(neg, key=neg.get)]
    if not real and abs(S1) < 2 * sig:
        return "undecided"
    return "twin preferred, no single driver"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default=REF)
    C = ap.parse_args().cohort
    sfx = "" if C == REF else "_" + C
    F0 = json.loads((L / "side_explain_c1.json").read_text()) if C != REF else None   # sigma of the design split
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{C}.json").read_text())["cases"]}
    C1 = json.loads((L / f"c1_{C}.json").read_text())
    out, md = {}, [f"# Side-preference explanations · C1 ({'dev_b' if C == REF else C + ', σ frozen from dev_b'})\n"]
    for key, name in MODELS:
        f = L / f"side_scores_{key}_{C}.jsonl"
        if not f.exists():
            continue
        S = collections.defaultdict(dict)
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        for r in rows:
            if r.get("S") is not None:
                S[(r["key"], r["source"])][r["cond"]] = r["S"]
        bat = {k: v for (k, src), v in S.items() if src == "battery"}
        shifts = [v[p] - v["native"] for v in bat.values() for p in ("qpara", "shift") if p in v and "native" in v]
        sig = float(1.4826 * np.median(np.abs(np.array(shifts) - np.median(shifts)))) if shifts else None
        if C != REF:
            sig = F0[name]["sigma"]
        o = out[name] = {"sigma": sig, "n_placebo_shifts": len(shifts)}
        md.append(f"## {name}\n")
        if sig is None:
            md.append("No placebo cells scored; σ unavailable.\n"); continue
        # v1: sign of S vs the half of the actual output
        halves = {r["key"]: r["halves"] for r in C1[name]["battery"]}
        dice = {r["key"]: r["dice"] for r in C1[name]["battery"]}
        pres = TS.PRESENTATION[key]; agree = [0, 0]
        for k, v in bat.items():
            for cond, s in v.items():
                if cond in ("qpara", "shift"):
                    mf = L / f"masks/{key}/{k}.npz"
                    h = rel_half(np.load(mf)[cond], coh[k], pres, cond) if mf.exists() else 0
                else:
                    h = halves.get(k, {}).get(cond, 0)
                if h and s != 0:
                    agree[1] += 1; agree[0] += np.sign(s) == h
        o["v1"] = agree + [wilson(*agree)]
        # v2: side-word swap vs placebos
        dsw = [abs(v["qswap"] - v["native"]) for v in bat.values() if "qswap" in v and "native" in v]
        o["v2"] = {"median_abs_dS_swap": float(np.median(dsw)),
                   "median_abs_dS_placebo": float(np.median(np.abs(shifts))) if shifts else None}
        # decomposition and explanations
        expl = []
        for k, v in bat.items():
            if not {"native", "qswap", "flip", "flipswap"} <= set(v):
                continue
            comp = decompose(v)
            fail = (dice.get(k, {}).get("native") or 0) < 0.5
            e = explain(v["native"], comp, sig) if fail else None
            expl.append({"key": k, "target": coh[k]["target"], "S1": v["native"], **comp, "fail": fail, "explanation": e})
        o["cases"] = expl
        fails = [x for x in expl if x["fail"]]
        cnt = collections.Counter(x["explanation"] for x in fails)
        named = sum(v for e, v in cnt.items() if e in NAMES.values())
        o["coverage"] = {"failures": len(fails), "named": named, "counts": dict(cnt)}
        md.append(f"σ (placebo noise) = {sig:.3f}; v1 sign agreement {agree[0]}/{agree[1]}; v2 median |ΔS| side-word swap "
                  f"{o['v2']['median_abs_dS_swap']:.3f} vs placebo "
                  + (f"{o['v2']['median_abs_dS_placebo']:.3f}" if shifts else "(none on this cohort; σ frozen from dev_b)") + ".\n")
        md.append(f"**{len(fails)} failures:** " + ", ".join(f"{e} {v}" for e, v in cnt.most_common()) + ".\n")
        md.append("| organ | failures | " + " | ".join(list(NAMES.values()) + ["undecided", "side correct, failure elsewhere", "twin preferred, no single driver"]) + " |")
        md.append("|---" * (9) + "|")
        for t in ("kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right", "liver", "spleen"):
            ft = [x for x in fails if x["target"] == t]; ct = collections.Counter(x["explanation"] for x in ft)
            md.append(f"| {t} | {len(ft)} | " + " | ".join(str(ct[e]) for e in list(NAMES.values()) + ["undecided", "side correct, failure elsewhere", "twin preferred, no single driver"]) + " |")
        md.append("")
        # v3: VisionReasoner plants
        if key == "vr" and C == REF:
            for plant in ("fixedside", "inverted"):
                ag = [0, 0]
                for (k, src), v in S.items():
                    if src != plant:
                        continue
                    c = coh[k]; lab, hu = frame(c, pres, "native")
                    to = half(lab == TS.label_id(c["target"]), lab, hu)
                    for cond, s in v.items():
                        own = -to if cond.startswith("flip") else to                    # o's half in that image
                        req = c["target"] if cond in ("native", "flip") else c["twin"]
                        stated = -1 if plant == "fixedside" else (-1 if "left" in req else 1)
                        if own and s != 0:
                            ag[1] += 1; ag[0] += np.sign(s) == (1 if own == stated else -1)
                o[f"v3_{plant}"] = ag
                md.append(f"- v3 plant {plant}: S favours the organ on the stated side in {ag[0]}/{ag[1]} cells.")
        # v4: LENS fidelity
        fid = [r["fidelity"] for r in rows if r.get("fidelity") is not None]
        if fid:
            o["v4_fidelity_median"] = float(np.median(fid))
            md.append(f"- v4 re-run fidelity: median Dice {np.median(fid):.3f} over {len(fid)} cells.")
        # v5: rationale component vs generation-based claim-swap effect
        if key in ("vr", "medreasoner") and (L / f"{key}_redit_{C}.jsonl").exists():
            E = recs(L / f"{key}_redit_{C}.jsonl"); N = recs(L / f"{key}_{C}.jsonl")
            ag = [0, 0]
            for (k, src), v in S.items():
                if src != "redit" or "claimswap" not in v or "native" not in bat.get(k, {}):
                    continue
                c = coh[k]; mf = L / f"masks/{key}_redit/{k}.npz"
                hn = halves.get(k, {}).get("native", 0); he = rel_half(np.load(mf)["claimswap"], c, pres, "native")
                cl = image_side_claim(N[k]["native"]["reasoning"]["text"])
                lab, hu = frame(c, pres, "native"); to = half(lab == TS.label_id(c["target"]), lab, hu)
                if not (hn and he and he != hn and cl in ("left", "right") and to):
                    continue
                r_ = (bat[k]["native"] - v["claimswap"]) / 2
                claim_rel = 1 if (1 if cl == "right" else -1) == to else -1
                ag[1] += 1; ag[0] += np.sign(r_) == claim_rel
            o["v5"] = ag
            md.append(f"- v5 claim swaps that moved the mask: sign of r matches the original claim's side in {ag[0]}/{ag[1]}.")
        md.append("")
    (L / f"side_explain_c1{sfx}.json").write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (L / f"side_explain_c1{sfx}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
