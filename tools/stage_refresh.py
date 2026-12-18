#!/usr/bin/env python3
"""Diagnosis with reference masks: the stage walk over the failures of one cohort.

Every failure (Dice < 0.5) is walked through the checks in the order of the pipeline. The first check that fails names
the failing stage, and the failure receives one stage, one issue and a one-line explanation (`walk`). The default
cohort is the evaluation cohort of the design split (`totalseg_c1_devb`, 180 cases per model), on which every
threshold was fixed.

  1 perception    the target is not readable in the visual tokens: none of the three tokens that the model's organ
                  probe scores highest lies on it (tokens as the language model receives them, image rendered as the
                  model receives it) -> "not encoded at the model's input"
  2 reasoning     VisionReasoner and MedReasoner: the verdict of the pointing meter is "caused by sentence k*" or
                  "drifted" and the mask is not on the requested side. "Decided before the reasoning" and "side
                  correct" are not reasoning failures, and the walk continues
  3 localisation  wrong side: the model's mask lies on the twin's half of the image (spine as midline,
                  `c1b_read.rel_half`), or it lies on the midline or is empty and the centre of the box is on the
                  twin; the side readout names the cause, and where it reads the side as correct the issue is "side
                  readout disagrees with the output". Otherwise wrong place (another structure or unlabelled tissue)
                  or wrong size (too large or too small against the size limits from the model's correct outputs).
                  A mask on the requested side with the centre of its box on the twin is also a wrong side ("box on
                  the twin"). MedGemma's box does not follow the request at the model level (issue L0), so its
                  localisation failures carry L0 as the issue, with the side, place or size read as the detail
  4 mask          models with a box: the box is right and the mask failed. M1 limited by the prompt (one of 27 boxes
                  within 10 % of the model's box reaches Dice 0.5) or M2 limited by the decoder (the tight box of the
                  reference mask, the true box, fails too); if no nearby box works and the true box does, the issue
                  is "needs a different box" and the stage is localisation
The rule is cause-based: the reasoning stage is named from the verdict of the meter and the side of the mask. Whether
an oracle rationale fixes the failure is not part of the rule; it would need an oracle-rationale run on the cohort and
is not computed.

Reads   cohorts/<cohort>.json, results/survey/perception_<model>_<cohort>.json (`perception_probe.py read-c1`),
        results/localisation/{geometry_c1.json, condition_c1.json, intervene_<model>.jsonl} (`loc_geometry.py`,
        `loc_condition.py`, `loc_intervene.py`), results/reasoning/{reasoning_c1.json, meter_<model>.jsonl}
        (`reasoning_read.py`, `reasoning_meter.py`) and the models' masks in results/laterality/masks/<model>/
Writes  results/stage/stage_c1.{json,md}, one record per failure with `stage`, `part` (the failing sub-step), `issue`
        (what a repair targets) and `explanation`; results/stage/output_halves_c1.json caches the image half of
        every mask
With `--cohort <cohort>` (the validation or the test cohort) the perception read, the meter, the reasoning read, the
place and size read and the box interventions are those of that cohort (their file names carry `_<cohort>`), and the
outputs are results/stage/stage_c1_<cohort>.{json,md} and output_halves_c1_<cohort>.json. No threshold is refitted:
the size limits, the model-level read of request following (`condition_c1.json`) and the noise level sigma are those
of the design split.
Usage: stage_refresh.py [--cohort <cohort>]
"""
import argparse, collections, json, pathlib, sys
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
OUT = P3 / "results/stage"
REF = "totalseg_c1_devb"
MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
# noise level sigma of the side readout per model, estimated from the placebo conditions on the design split
SIGMA = {"MedGemma-4B": 1.336, "LENS-3B": 1.10, "VisionReasoner-7B": 1.221, "MedReasoner-7B": 3.184}
ORGAN = {"kidney_left": "left kidney", "kidney_right": "right kidney", "lung_upper_lobe_left": "left upper lobe",
         "lung_upper_lobe_right": "right upper lobe", "liver": "liver", "spleen": "spleen"}
STAGES = ("perception", "reasoning", "localisation", "mask", "not explained")
HALVES = {}
LAT_SHORT = {"side word mapped to the wrong image side": "side word mapped to the wrong image side",
             "fixed image side (ignores the request)": "fixed image side",
             "prefers the twin organ by appearance": "twin preferred by appearance",
             "side word read but inverted": "side word inverted",
             "twin preferred, no single driver": "twin preferred, no single driver",
             "undecided": "side undecided"}


def jl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def nice(s):
    return s.replace("_", " ")


def walk(nm, f, read, rs, met, mv, l0, lim, half):
    """One failure -> (stage, part, issue, explanation); part is the failing sub-step, issue what a repair targets.

    nm: model name. f: the failure's record from the place and size read (`class`, `centre`, `ratio`, and
    `laterality`, the cause named by the side readout). read: the perception check (False: target not readable; None:
    not available). rs: the reasoning read of the pointing meter (`verdict`, `step`, `move`, `S`), None for a model
    without a rationale. met: the meter's record with the `sentences` of the rationale. mv: the box interventions
    (`search`: Dice of the 27 nearby boxes; `dice_c`: Dice of the true box, the tight box of the reference mask). l0:
    True if the model's box does not follow the request. lim: (lo, hi) size limits, used in the explanation. half: the
    image half of the mask relative to the target's half (+1 the target's, -1 the twin's, 0 on the midline or
    empty)."""
    org, twin = ORGAN.get(f["target"], nice(f["target"])), ORGAN.get(f.get("twin", ""), "twin")
    if read is False:
        return ("perception", "not encoded", "not encoded at the model's input",
                f"The {org} is not readable in the tokens the model passes to its language model (probe top-3 read "
                f"fails): perception failed before any reasoning or localisation.")
    # the meter reads the side; a side verdict counts only when the output is not on the requested side (half != +1)
    if rs is not None and rs["verdict"] in ("reasoning-caused", "drifted") and half != 1:
        if rs["verdict"] == "drifted":
            return ("reasoning", "drifted", "drifted (no single sentence)",
                    f"No single sentence decided it: the side preference slid from {rs['S'][0]:+.1f} to "
                    f"{rs['S'][-1]:+.1f} (twin's side) over the rationale.")
        k = rs["step"]; sent = (met or {}).get("sentences") or []
        txt = " ".join(sent[k - 1].split()) if len(sent) >= k else ""
        txt = txt if len(txt) <= 110 else txt[:107] + "..."
        return ("reasoning", "decisive sentence", "decisive sentence" + (" (sentence 1)" if k == 1 else f" (sentence {k}; descriptive)"),
                f"Sentence {k} of its rationale moved the answer to the twin's side (S {rs['move']:+.1f}, noise ±"
                f"{SIGMA[nm]:.1f}): \"{txt}\"")
    lat = f.get("laterality")
    when = ""
    if rs is not None and rs["verdict"] == "decided before the reasoning":
        when = f" The side was chosen before any reasoning (S with no rationale {rs['S'][0]:+.1f})."
    cls = f["class"]
    if half == -1 or (half == 0 and cls == "L1 twin (laterality)"):
        where = {"twin": f"on the {twin}", "unlabelled": "on unlabelled tissue",
                 "target": f"on the {org}"}.get(f["centre"], f"on the {nice(f['centre'])}")
        agree = bool(lat) and lat != "side correct, failure elsewhere"
        issue = "laterality: " + (LAT_SHORT.get(lat, lat) if agree else "side readout disagrees with the output")
        if l0:
            issue = "L0 box does not follow the request"
        return ("localisation", "wrong side", issue, f"Wrong side: the output is {where}, on the twin's half; "
                + (f"cause: {lat}.{when}" if agree else "the side readout prefers the requested side (readout and output disagree).")
                + (" The model's box does not follow the requested organ at all (model-level L0)." if l0 else ""))
    if cls in ("L2 other structure", "L2u unlabelled"):
        where = "unlabelled tissue" if cls.startswith("L2u") else f"the {nice(f['centre'])}"
        return ("localisation", "wrong place", "L0 box does not follow the request" if l0 else "wrong place",
                f"Right side, wrong place: the box is on {where}, not the {org}"
                + (" (the organ is readable in its tokens)." if read else ".")
                + (" The model's box does not follow the requested organ at all (model-level L0)." if l0 else ""))
    if cls in ("L3 too large", "L4 too small"):
        big = cls.startswith("L3")
        return ("localisation", "wrong size", "L0 box does not follow the request" if l0 else ("wrong size: too large" if big else "wrong size: too small"),
                f"The box is on the {org} but {'too large' if big else 'too small'}: {f['ratio']:.1f} × the organ's box "
                f"(its successes: {lim[0]:.1f}-{lim[1]:.1f} ×).")
    if cls == "L1 twin (laterality)":                    # mask on the requested side, centre of the box on the twin
        return ("localisation", "wrong side", "laterality: box on the twin, side readout correct",
                f"The box is on the {twin} although the side readout prefers the {org}'s side.")
    if cls == "box right, mask failed":
        best = max((mv or {}).get("search") or [0.0]); tb = (mv or {}).get("dice_c")
        if best >= 0.5:
            return ("mask", "prompt-limited (M1)", "M1 prompt-limited",
                    f"Box right, mask wrong: a box within 10 % of the model's own gives Dice {best:.2f}; the prompt, "
                    f"not the decoder, is at fault.")
        if tb is not None and tb < 0.5:
            return ("mask", "decoder-limited (M2)", "M2 decoder-limited", f"Even the true box fails (Dice {tb:.2f}): the decoder is the limit.")
        return ("localisation", "needs a different box", "needs a different box",
                f"Box on the {org} and of plausible size, but no nearby box works; the true box does (Dice {tb or 0:.2f}).")
    return ("not explained", cls, cls, "No identifier fires.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default=REF)
    CO = ap.parse_args().cohort
    sfx = "" if CO == REF else "_" + CO
    G = json.loads((P3 / f"results/localisation/geometry_c1{sfx}.json").read_text())
    R = json.loads((P3 / f"results/reasoning/reasoning_c1{sfx}.json").read_text())
    C = json.loads((P3 / "results/localisation/condition_c1.json").read_text())     # request following, design split
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{CO}.json").read_text())["cases"]}
    sys.path.insert(0, str(P3 / "tools"))
    from c1b_read import rel_half
    from tracefix.data import totalseg as TS
    import numpy as np
    hf = OUT / f"output_halves_c1{sfx}.json"
    global HALVES
    HALVES = json.loads(hf.read_text()) if hf.exists() else {}
    out, md = {}, [(f"# Stage walk · C1 dev_b (cause-based stage rule; development, descriptive)\n" if CO == REF else
                    f"# Stage walk · {CO} (frozen checks, every threshold from dev_b)\n"),
                   "Every failure (Dice < 0.5) walked upstream first: perception → reasoning (pointing meter) → "
                   "localisation (laterality, place / size / L0) → mask.\n",
                   "| model | failures | perception | reasoning | localisation | mask | not explained | perception read |",
                   "|---|---|---|---|---|---|---|---|"]
    detail = []
    for key, nm in MODELS:
        pf = P3 / f"results/survey/perception_{key}_{CO}.json"
        P = json.loads(pf.read_text())["cases"] if pf.exists() else {}
        RS = {c["key"]: c for c in R.get(nm, {}).get("cases", [])}
        MET = {r["key"]: r for r in jl(P3 / f"results/reasoning/meter_{key}{sfx}.jsonl") if r.get("source") == "native"}
        MV = {r["key"]: r for r in jl(P3 / f"results/localisation/intervene_{key}{sfx}.jsonl")}
        fr = C.get(nm, {}).get("follow_rate"); ch = C.get(nm, {}).get("follow_chance")
        l0 = bool(fr) and fr[1] <= ch                                    # interval includes chance or lies below it
        lim = G[nm].get("size_limits") or [0, 0]
        cases = []
        hc = HALVES.setdefault(key, {})
        for f in G[nm]["cases"]:
            f = {**f, "twin": coh[f["key"]].get("twin", "")}
            read = P[f["key"]]["top3"] if f["key"] in P else None
            mf = P3 / f"results/laterality/masks/{key}/{f['key']}.npz"
            if f["key"] not in hc:
                hc[f["key"]] = int(rel_half(np.load(mf)["native"], coh[f["key"]], TS.PRESENTATION[key], "native")) if mf.exists() else 0
            half = hc[f["key"]]
            st, part, iss, ex = walk(nm, f, read, RS.get(f["key"]), MET.get(f["key"]), MV.get(f["key"]), l0, lim, half)
            cases.append({"key": f["key"], "target": f["target"], "dice": f["dice"], "stage": st, "part": part, "issue": iss,
                          "cause_s2": f.get("laterality"), "box_class": f["class"],
                          "explanation": ex, "perception_read": read, "output_half": half,
                          "meter": RS[f["key"]]["verdict"] if f["key"] in RS else None})
        sc = collections.Counter(c["stage"] for c in cases)
        ic = collections.Counter((c["stage"], c["issue"]) for c in cases)
        out[nm] = {"failures": len(cases), "stages": dict(sc), "issues": {f"{s} | {i}": v for (s, i), v in ic.items()},
                   "L0_model_level": l0, "perception_read_available": bool(P), "cases": cases}
        md.append(f"| {nm} | {len(cases)} | " + " | ".join(str(sc.get(s, 0)) for s in STAGES)
                  + f" | {'yes' if P else 'pending'} |")
        detail.append(f"\n## {nm}\n")
        for s in STAGES:
            for (s2, i), v in sorted(ic.items(), key=lambda x: -x[1]):
                if s2 == s:
                    detail.append(f"- {s} · {i}: {v}")
        ex = {}
        for c in cases:
            ex.setdefault(c["stage"], c)
        detail.append("\nOne explanation per stage:")
        for s, c in ex.items():
            detail.append(f"- **{s}** `{c['key']}` (Dice {c['dice']:.2f}): {c['explanation']}")
    OUT.mkdir(parents=True, exist_ok=True)
    hf.write_text(json.dumps(HALVES))
    (OUT / f"stage_c1{sfx}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"stage_c1{sfx}.md").write_text("\n".join(md + detail) + "\n")
    print("\n".join(md + detail))


if __name__ == "__main__":
    main()
