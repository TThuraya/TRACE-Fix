#!/usr/bin/env python3
"""The laterality battery: runs one model on every case of a cohort (default: the evaluation cohort of the design
split) under the conditions of the side readout, the model seeing the CT slice in its own presentation
(`TS.PRESENTATION`). Per case:
  native     image x, query q
  qswap      x, the twin's query q-bar (left <-> right; liver <-> spleen)
  flip       x mirrored left-right, q
  flipswap   mirrored x, q-bar
  posmirror  x, q, ViT width position codes mirrored (Qwen2.5-VL models only; exploratory; tracefix/issues/mirror.py)
Each condition is scored against the organ it requests IN ITS OWN IMAGE (flip conditions: the mirrored label map).
The half readout and the classification are in tools/laterality_read.py.

Planted rationales (VisionReasoner only; validation (c) of the battery), on the paired organs, every condition:
  fixedside    forced rationale "The requested <organ> is on the left side of the image." whatever is asked
               (expected class: side ignored)
  inverted     forced rationale that puts the organ on the image side its side word names, "The <side> <organ> is on
               the <side> side of the image." (expected: side used, mapping inverted, claim inverted)
--repeat N: re-run the native condition of the first N cases (repeatability, validation (a); every model decodes
greedily, so this shows only that the run is deterministic).

`--conds` runs a comma list of conditions instead of the default set. Two placebo conditions keep the meaning and
measure each model's noise level:
  qpara      x, the query with its article "the" replaced by "this" (one word; "the left kidney" -> "this left kidney")
  shift      x and its label map moved down by 2 pixels (top rows replicated / unlabelled), q
The repair-prediction test on the fresh cohort of the design split (`totalseg_c1fresh_devb`) runs
`--conds native,qswap,flip`.

Records: results/laterality/<model>_<cohort>[_<plant>].jsonl (resumable);
masks results/laterality/masks/<model>[_<plant>]/<key>.npz (one array per condition).
Usage: laterality_battery.py <vr|lens|medreasoner|medgemma> [--cohort totalseg_c1_devb] [--plant fixedside|inverted]
                             [--limit N] [--repeat N] [--conds native,qswap,...]
"""
import argparse, os, pathlib, sys, time, json
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "tools"))
import split_guard  # noqa: E402  (test-split guard)
sys.path.insert(0, str(P3))
from tracefix import records as REC
from tracefix.scoring import contralateral, dice, score_loc, score_mask
from tracefix.data import totalseg as TS

ORGAN = {"kidney_left": ("kidney", "left"), "kidney_right": ("kidney", "right"),
         "lung_upper_lobe_left": ("upper lobe of the lung", "left"), "lung_upper_lobe_right": ("upper lobe of the lung", "right")}


def forced(plant, target):
    organ, side = ORGAN[target]
    if plant == "fixedside":
        return f"The requested {organ} is on the left side of the image."
    if organ.startswith("upper lobe"):
        return f"The upper lobe of the {side} lung is on the {side} side of the image."
    return f"The {side} {organ} is on the {side} side of the image."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--cohort", default="totalseg_c1_devb")
    ap.add_argument("--plant", choices=("fixedside", "inverted")); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=0); ap.add_argument("--conds")
    a = ap.parse_args()
    assert a.plant is None or a.model == "vr", "rationale-route plants are defined for VisionReasoner only"
    if a.model == "vr":
        from tracefix.adapters.vr import VisionReasonerStages as M
    elif a.model == "lens":
        from tracefix.adapters.lens import LENSStages as M
    elif a.model == "medreasoner":
        from tracefix.adapters.hf_models import MedReasonerStages as M
    else:
        from tracefix.adapters.hf_models import MedGemmaStages as M
    qwen = a.model in ("vr", "lens", "medreasoner")
    cases = json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]
    split_guard.check(a.cohort, cases)                                    # test-split guard
    if a.plant:
        cases = [c for c in cases if c["target"] in ORGAN]
    cases = cases[: a.limit or None]
    pres = TS.PRESENTATION[a.model]
    tag = f"{a.model}_{a.plant}" if a.plant else a.model
    W = REC.Writer(P3 / f"results/laterality/{a.model}_{a.cohort}{'_' + a.plant if a.plant else ''}.jsonl")
    MD = P3 / f"results/laterality/masks/{tag}"; MD.mkdir(parents=True, exist_ok=True)
    m = M()
    if qwen:
        from tracefix.issues.mirror import mirror_vit_width

    def run(img, q, target):
        if a.plant:
            return m.with_rationale(img, forced(a.plant, target), query=q)
        return m.native(img, query=q)

    ALL = ("native", "qswap", "flip", "flipswap", "qpara", "shift", "posmirror")
    if a.conds:
        conds = tuple(a.conds.split(","))
        assert set(conds) <= set(ALL) and not a.repeat, conds
        assert "posmirror" not in conds or (qwen and not a.plant)
    else:
        conds = ("native", "qswap", "flip", "flipswap") + (("posmirror",) if qwen and not a.plant else ())

    def para(q):
        assert q.startswith("the "), q
        return "this " + q[4:]

    todo = [(c, "native_repeat") for c in cases[: a.repeat]] if a.repeat else [(c, None) for c in cases]
    for c, only in todo:
        if all(W.has(c["key"], k) for k in ((only,) if only else conds)):   # complete cases only
            continue
        t0 = time.time()
        rgb, lb = TS.present(c["case_id"], c["z"], pres)
        rgbF, lbF = np.ascontiguousarray(rgb[:, ::-1]), np.ascontiguousarray(lb[:, ::-1])
        img, imgF = Image.fromarray(rgb), Image.fromarray(rgbF)
        q, qb, t, tb = c["query"], c["twin_query"], c["target"], c["twin"]
        rgbS, lbS = np.empty_like(rgb), np.zeros_like(lb)
        rgbS[2:], rgbS[:2], lbS[2:] = rgb[:-2], rgb[:1], lb[:-2]
        plan = {"native": (img, q, t, lb), "qswap": (img, qb, tb, lb), "flip": (imgF, q, t, lbF), "flipswap": (imgF, qb, tb, lbF),
                "qpara": (img, para(q), t, lb), "shift": (Image.fromarray(rgbS), q, t, lbS)}
        plan = {only: plan["native"]} if only else {k: plan[k] for k in conds if k in plan}
        out = {}
        for cond, (im, qq, tt, ll) in plan.items():
            out[cond] = (run(im, qq, tt), tt, ll)
        if "posmirror" in conds and not only:
            with mirror_vit_width():
                out["posmirror"] = (run(img, q, t), t, lb)
        sec = round(time.time() - t0, 1)
        prev = dict(np.load(MD / f"{c['key']}.npz")) if (MD / f"{c['key']}.npz").exists() else {}
        np.savez_compressed(MD / f"{c['key']}.npz", **prev, **{k: o["mask_array"] for k, (o, _, _) in out.items()})
        for cond, (o, tt, ll) in out.items():
            gt = ll == TS.label_id(tt)
            con = contralateral(tt)
            contra = np.isin(ll, [TS.label_id(x) for x in con]) if con else None
            W.write(REC.record({**c, "presentation": pres, "requested": tt, "flipped": cond.startswith("flip")}, cond, m.name,
                               reasoning=o["reasoning"], localisation=score_loc(o["localisation"], gt) if gt.any() else o["localisation"],
                               mask=score_mask(o["mask_array"], gt, contra),
                               extra={"seconds_case": sec, "plant": a.plant}))
        print(c["key"], {k: round(dice(o["mask_array"], ll == TS.label_id(tt)), 3) for k, (o, tt, ll) in out.items()}, f"{sec}s", flush=True)
    print(f"BATTERY {tag}/{a.cohort} complete{' (repeat)' if a.repeat else ''}")


if __name__ == "__main__":
    main()
