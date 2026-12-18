#!/usr/bin/env python3
"""Edits of the model's own rationale: does a reasoning model's OWN rationale drive its mask's side? VisionReasoner,
MedReasoner; the paired-organ cases of the evaluation cohort (default: the design split's), the original image and
query.

The model's own native text up to <answer> (the battery record, `reasoning.full`) is replayed as a prefix, edited in
the thinking part only, and the model continues from it (`with_rationale(prefix=...)`):
  claimswap  left <-> right inside the image-side claims only (claim reader v2 spans, e.g. "left side of the image");
             cases whose rationale makes such a claim
  sideswap   every "left" <-> "right" in the thinking (the rationale now argues for the twin); cases with a side word
  placebo    meaning-preserving synonyms: image(s) -> scan(s), located -> situated, identify -> find (whole words,
             case kept); cases where at least one word changes
Readout (tools/c1b_read.py): the mask's image half against the battery's native half; effect = change rate of an
edit minus the placebo's; and whether the mask moves to the side the edited claim states.
Records results/laterality/<model>_redit_<cohort>.jsonl; masks results/laterality/masks/<model>_redit/<key>.npz
Usage: rationale_edit.py <vr|medreasoner> [--cohort totalseg_c1_devb] [--limit N]
"""
import argparse, json, pathlib, re, sys, time
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix import records as REC
from tracefix.scoring import contralateral, dice, score_loc, score_mask
from tracefix.data import totalseg as TS
from tracefix.issues.claims import V2

PAIRED = {"kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right"}
SYN = {"image": "scan", "images": "scans", "located": "situated", "identify": "find"}


def _case(word, repl):
    return repl.capitalize() if word[0].isupper() else repl


def swap_side(text):
    def f(m):
        w = m.group(0); r = "right" if w.lower() == "left" else "left"
        return r.upper() if w.isupper() else _case(w, r)
    return re.sub(r"\b(left|right)\b", f, text, flags=re.I)


def edits(prefix):
    """{condition: (edited prefix, number of words changed)} for the applicable edits."""
    i = prefix.find("</think>")
    if i < 0:
        return {}
    think, rest = prefix[:i], prefix[i:]
    out = {}
    n = len(list(V2.finditer(think)))
    if n:
        out["claimswap"] = (V2.sub(lambda m: swap_side(m.group(0)), think) + rest, n)
    n = len(re.findall(r"\b(left|right)\b", think, flags=re.I))
    if n:
        out["sideswap"] = (swap_side(think) + rest, n)
    rx = re.compile(r"\b(" + "|".join(SYN) + r")\b", re.I)
    n = len(rx.findall(think))
    if n:
        out["placebo"] = (rx.sub(lambda m: _case(m.group(0), SYN[m.group(0).lower()]), think) + rest, n)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", choices=("vr", "medreasoner"))
    ap.add_argument("--cohort", default="totalseg_c1_devb"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.model == "vr":
        from tracefix.adapters.vr import VisionReasonerStages as M
    else:
        from tracefix.adapters.hf_models import MedReasonerStages as M
    test = set((P3 / "splits/totalseg_test_ids.txt").read_text().split())
    cases = [c for c in json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"] if c["target"] in PAIRED]
    assert not {c["case_id"] for c in cases} & test
    cases = cases[: a.limit or None]
    native = {r["case"]["key"]: r for r in REC.read(P3 / f"results/laterality/{a.model}_{a.cohort}.jsonl") if r["condition"] == "native"}
    pres = TS.PRESENTATION[a.model]
    W = REC.Writer(P3 / f"results/laterality/{a.model}_redit_{a.cohort}.jsonl")
    MD = P3 / f"results/laterality/masks/{a.model}_redit"; MD.mkdir(parents=True, exist_ok=True)
    m = M()
    for c in cases:
        full = ((native.get(c["key"]) or {}).get("reasoning") or {}).get("full") or ""
        j = full.find("<answer>")
        plan = edits(full[:j]) if j > 0 else {}
        if not plan or all(W.has(c["key"], k) for k in plan):
            if not plan:
                print(c["key"], "no editable rationale", flush=True)
            continue
        t0 = time.time()
        rgb, lb = TS.present(c["case_id"], c["z"], pres)
        img = Image.fromarray(rgb)
        gt = lb == TS.label_id(c["target"])
        con = contralateral(c["target"])
        contra = np.isin(lb, [TS.label_id(x) for x in con]) if con else None
        out = {k: m.with_rationale(img, prefix=p, query=c["query"]) for k, (p, _) in plan.items()}
        sec = round(time.time() - t0, 1)
        f = MD / f"{c['key']}.npz"
        prev = dict(np.load(f)) if f.exists() else {}
        np.savez_compressed(f, **prev, **{k: o["mask_array"] for k, o in out.items()})
        for k, o in out.items():
            W.write(REC.record({**c, "presentation": pres, "requested": c["target"], "flipped": False}, k, m.name,
                               reasoning=o["reasoning"], localisation=score_loc(o["localisation"], gt), mask=score_mask(o["mask_array"], gt, contra),
                               extra={"seconds_case": sec, "words_edited": plan[k][1], "edited_prefix": plan[k][0]}))
        print(c["key"], {k: round(dice(o["mask_array"], gt), 3) for k, o in out.items()}, f"{sec}s", flush=True)
    print(f"REDIT {a.model}/{a.cohort} complete")


if __name__ == "__main__":
    main()
