#!/usr/bin/env python3
"""Inputs of TRACE-Fix's stage rule for the planted faults, so that the rule can be scored on them.

The planted-fault run (`tools/planted.py`, results/planted/<model>.jsonl) stored what the swap-based attribution rule
reads; the stage rule (`tracefix.diagnose.stage_cause`) needs more. Development data (design-split hosts). Per
EFFECTIVE fault (faulted native Dice < 0.5): the output's half relative to the target, its geometry class and the
true-box Dice, computed from the stored records and masks, and the inputs that need a GPU and were not stored:

  meter    VisionReasoner, MedReasoner: the pointing meter on the faulted native output (F4: the forced flipped
           rationale was given, the rest the model wrote; F5 / F6: the model's own rationale, the fault acts after it),
           read only where the rule can use it: the output is not on the requested side (half != +1) and the target
           lies off the midline (a side exists; |target centroid - midline| >= 3 % of the width). F2 cells are not
           metered: the perception check decides them first, and the few it misses fall through without a verdict
  F5 cells are read on the box that reached the decoder (the fault transforms the written box before decoding; the
  planted record keeps the written one).
  search   the 27 nearby boxes of the mask check around the own box (LENS: tight box of its own mask) through the
           model's own decoder, UNDER the fault (F6: the same decoder perturbation and seed), for cells of class "box
           right, mask failed" whose true box under the fault succeeds (the only cells where the search decides the
           stage)
-> results/planted/cause_<model>.jsonl (resumable). The scoring, on CPU, is in tools/diag_baselines.py.
Usage: planted_cause.py <model>
"""
import json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix import diagnose as DG
from tracefix.scoring import dice, contralateral

OUT = P3 / "results/planted"
NAME = {"medgemma": "MedGemma-4B", "lens": "LENS-3B", "vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B"}
MARGIN = 0.03


def cells(model):
    """Effective planted cells with the CPU inputs of the rule: half, class, true-box Dice."""
    from mirror_position import midline
    from survey_identity import read as identity
    G = json.loads((P3 / "results/localisation/geometry_c1.json").read_text())[NAME[model]]
    lim = G["size_limits"]
    recs = {}
    for l in (OUT / f"{model}.jsonl").read_text().splitlines():
        r = json.loads(l)
        recs.setdefault(r["case"]["key"], {})[r["condition"]] = r
    out = []
    for key, d in recs.items():
        nat = d.get("native")
        if nat is None or nat["mask"]["dice"] >= 0.5:
            continue
        c = nat["case"]
        lab = TS.present(c["case_id"], c["z"], "c1+native")[1]
        hu = TS.present_hu(c["case_id"], c["z"], "c1+native")[0]
        z = np.load(OUT / f"masks/{model}/{key}.npz")
        mk = z["native"].astype(bool)
        gt = lab == TS.label_id(c["target"])
        if mk.shape != gt.shape:
            raise SystemExit(f"{key}: planted mask {mk.shape} vs label {gt.shape}")
        m, _ = midline(lab, hu)
        tx = np.nonzero(gt)[1].mean() - m
        tside = 0 if abs(tx) < MARGIN * gt.shape[1] else int(np.sign(tx))
        mx = (np.nonzero(mk)[1].mean() - m) if mk.any() else 0.0
        h = 0 if (not mk.any() or abs(mx) < MARGIN * gt.shape[1]) else int(np.sign(mx))
        half = h * tside if tside else 0
        con = contralateral(c["target"])
        twin = con[0] if con else None
        box = ((nat.get("localisation") or {}).get("boxes") or [None])[0]
        if box and c["fault"].startswith("F5") and model != "lens":     # F5 acts on the box before the decoder; the
            from tracefix import faults as FA                           # record keeps the box the model wrote, so the
            hh, ww = gt.shape                                           # action read is the transformed box
            box = FA.transform_box(box, ww, hh, c["fault"].split("-")[1])
        idt = identity(mk, lab, c["target"])["outcome"] if model == "lens" else None
        cls, centre, ratio = DG.geo_class(model, box, mk, lab, c["target"], twin, lim, idt)
        tb = d.get("swap:localisation:gt_box")
        out.append({"key": key, "fault": c["fault"], "host_key": c["host_key"], "target": c["target"], "case_id": c["case_id"],
                    "z": c["z"], "query": c["query"], "dice": nat["mask"]["dice"], "half": int(half), "target_side": tside,
                    "class": cls, "centre": centre, "ratio": ratio, "true_box_dice": tb["mask"]["dice"] if tb else None,
                    "box": box, "text": (nat.get("reasoning") or {}).get("full"), "midline": m})
    return out


def main(model):
    todo = cells(model)
    fo = OUT / f"cause_{model}.jsonl"
    done = {json.loads(l)["key"] for l in fo.read_text().splitlines()} if fo.exists() else set()
    need_meter = lambda x: model in ("vr", "medreasoner") and x["fault"] != "F2" and x["half"] != 1 and x["target_side"] != 0
    need_search = lambda x: x["class"] == "box right, mask failed" and (x["true_box_dice"] or 0) >= 0.5
    jobs = [x for x in todo if x["key"] not in done and (need_meter(x) or need_search(x))]
    rest = [x for x in todo if x["key"] not in done and not (need_meter(x) or need_search(x))]
    with open(fo, "a") as fh:                                    # cells that need no GPU input: recorded as such
        for x in rest:
            fh.write(json.dumps({**{k: v for k, v in x.items() if k != "text"}, "meter": None, "search_best": None}) + "\n")
    print(f"{model}: {len(todo)} effective cells; GPU jobs {len(jobs)} (meter {sum(map(need_meter, jobs))}, "
          f"search {sum(map(need_search, jobs))})", flush=True)
    if not jobs:
        return
    met = M = None
    if any(map(need_meter, jobs)):
        from reasoning_meter import Meter
        from tracefix.issues.reasoning import diagnose as rdiag
        met = Meter(model); M = met.sc.M
        SIG = {"vr": 1.221, "medreasoner": 3.184}[model]       # the noise level sigma (as stage_refresh.SIGMA)
    if any(map(need_search, jobs)):
        from repair_run import Model
        if M is None:
            rm = Model(model)
        else:
            rm = Model.__new__(Model); rm.key, rm.M = model, M
    sg = json.loads((OUT / f"{model}_f6_sigma.json").read_text()).get("chosen")
    for x in jobs:
        t0 = time.time()
        rgb, gt = TS.render(x["case_id"], x["z"], x["target"])
        img = Image.fromarray(rgb)
        row = {k: v for k, v in x.items() if k != "text"}
        row["meter"], row["search_best"] = None, None
        if need_meter(x):
            c = {"key": x["key"], "case_id": x["case_id"], "z": x["z"], "target": x["target"], "query": x["query"],
                 "twin_query": x["query"]}
            W = img.size[0]
            from tracefix.issues.sidepref import FRAME
            m_cut = x["midline"] * FRAME / W
            o_right = x["target_side"] > 0
            given = 0
            if x["fault"] == "F4":                               # the forced flipped rationale was given verbatim
                e = x["text"].find("</think>")
                given = e + len("</think>") if e >= 0 else 0
            tr = met.trajectory(c, img, m_cut, o_right, x["text"], given_upto=given)
            if tr is not None and all(s is not None for s in tr["S"]):
                v = rdiag(tr["S"], tr["claims"], SIG)
                row["meter"] = v["verdict"]; row["meter_S"] = tr["S"]; row["meter_step"] = v.get("step")
            else:
                row["meter"] = "unreadable"
        if need_search(x):
            from tracefix import faults as FA
            from repair_run import Case
            b = x["box"] or RP.tight(np.load(OUT / f"masks/{model}/{x['key']}.npz")["native"])
            W, H = img.size
            ctx = FA.decoder(rm.M, tuple(sg), __import__("planted").seed_of(x["host_key"])) if x["fault"] == "F6" else None
            best = 0.0
            if ctx is not None:
                ctx.__enter__()
            try:
                rm._set = None
                for bb in RP.search_boxes([float(v) for v in b], W, H):
                    pts = [[(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]]
                    pts = pts if model == "vr" else (pts * 2 if model == "medreasoner" else None)
                    mk, _ = rm.decode(img, bb, pts)
                    best = max(best, float(dice(mk, gt)))
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)
            row["search_best"] = best
        row["secs"] = round(time.time() - t0, 1)
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(x["key"], row["meter"], row["search_best"], f"{row['secs']}s", flush=True)
    print(f"CAUSE {model} complete", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
