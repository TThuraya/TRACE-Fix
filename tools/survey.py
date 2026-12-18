#!/usr/bin/env python3
"""Stage survey of one model on a TotalSegmentator cohort: per case, the model's own output and its output when one
stage is replaced by an oracle. Conditions, each with the case's own query:
  native                       the model as it is
  swap:reasoning:own           sham: replay of the model's own rationale (models that write text)
  swap:reasoning:oracle        oracle rationale naming the target and its image location (models with a reasoning stage)
  swap:localisation:gt_box     the true box (the tight box of the reference mask, + interior points where the action
                               has them) through the model's own decoder
Localisation is scored where the model emits a box (IoU with the true box; whether its points fall inside the
reference mask). The mask record adds the predicted mask's box, the fraction of it on the target, and for left/right
targets the fraction on the opposite-side structure (a laterality swap lands there).
Masks: results/survey/masks/<model>/<key>.npz. Records: results/survey/<model>_<cohort>.jsonl (resumable).
A cohort that holds a test-split scan is refused.

Usage: survey.py <vr|lens|medreasoner|medgemma> [--cohort totalseg_dev] [--limit N] [--native-only] [--presentation P]
(--presentation: 'auto' = the model's chosen presentation, TS.PRESENTATION, or an explicit 'window+geometry';
default: the c1 render at native size, as in the development survey (totalseg_dev) and the host screen
(totalseg_hosts). Ground truth, oracle and box are computed in the presented frame.)
(--native-only: only the native condition is run; this is the screen of candidate hosts for planted faults,
see planted.py.)
For `lens` the script re-executes itself under the Python named by LENS_PYTHON (LENS has its own environment).
"""
import argparse, json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)                  # LENS runs only in its own environment
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix import records as REC, oracle as OR
from tracefix.scoring import contra_mask, contralateral, dice, score_loc, score_mask
from tracefix.data import totalseg as TS

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--cohort", default="totalseg_dev")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--native-only", action="store_true")
ap.add_argument("--presentation", default=None)
a = ap.parse_args()
if a.model == "vr":
    from tracefix.adapters.vr import VisionReasonerStages as M
elif a.model == "lens":
    from tracefix.adapters.lens import LENSStages as M
elif a.model == "medreasoner":
    from tracefix.adapters.hf_models import MedReasonerStages as M
else:
    from tracefix.adapters.hf_models import MedGemmaStages as M
has_text, has_reasoning = a.model in ("vr", "lens", "medreasoner"), a.model in ("vr", "medreasoner")
test = set((P3 / "splits/totalseg_test_ids.txt").read_text().split())


coh = json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())
cases = coh["cases"][: a.limit or None]
assert not {c["case_id"] for c in cases} & test, "a test-split scan is in the cohort"
pres = TS.PRESENTATION[a.model] if a.presentation == "auto" else a.presentation
m = M()
W = REC.Writer(P3 / f"results/survey/{a.model}_{a.cohort}.jsonl")
MD = P3 / f"results/survey/masks/{a.model}"
for c in cases:
    if W.has(c["key"], "native"):
        continue
    t0 = time.time()
    if pres:
        rgb, lb = TS.present(c["case_id"], c["z"], pres)
        gt = lb == TS.label_id(c["target"])
        con = contralateral(c["target"])
        contra = np.isin(lb, [TS.label_id(t) for t in con]) if con else None
        c = {**c, "presentation": pres}
    else:
        rgb, gt = TS.render(c["case_id"], c["z"], c["target"])
        contra = contra_mask(c)
    img = Image.fromarray(rgb)
    q = c["query"]
    out = {"native": m.native(img, query=q)}
    if a.native_only:
        pass
    elif has_text and out["native"]["reasoning"]["full"]:
        full = out["native"]["reasoning"]["full"]
        out["swap:reasoning:own"] = m.with_rationale(img, prefix=(full.split("</think>")[0] + "</think>") if "</think>" in full else full, query=q)
    if has_reasoning and not a.native_only:
        out["swap:reasoning:oracle"] = m.with_rationale(img, OR.rationale_target(gt, TS.TARGETS[c["target"]][0])[0], query=q)
    box = OR.box(gt)
    if a.native_only:
        pass
    elif a.model == "vr":
        out["swap:localisation:gt_box"] = m.with_action(img, [box], [OR.interior_point(gt)])
    elif a.model == "medreasoner":
        out["swap:localisation:gt_box"] = m.with_action(img, box, OR.two_interior_points(gt))
    else:
        out["swap:localisation:gt_box"] = m.with_action(img, box)
    sec = round(time.time() - t0, 1)
    MD.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MD / f"{c['key']}.npz", **{k.replace(":", "__"): o["mask_array"] for k, o in out.items()})
    for cond, o in out.items():
        W.write(REC.record(c, cond, m.name, reasoning=o["reasoning"], localisation=score_loc(o["localisation"], gt),
                           mask=score_mask(o["mask_array"], gt, contra), extra={"seconds_case": sec} if cond == "native" else None))
    print(c["key"], {k: round(dice(o["mask_array"], gt), 3) for k, o in out.items()}, f"{sec}s", flush=True)
print(f"SURVEY {a.model}/{a.cohort} complete: {len([r for r in REC.read(W.path) if r['condition'] == 'native'])} cases")
