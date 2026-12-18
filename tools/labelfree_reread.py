#!/usr/bin/env python3
"""Label-free re-reads of the pointing meter and the side readout, for the stage walk without reference masks.

Both readouts depend on the geometry only through the midline (the cut between the target's and the twin's half of the
image) and through the side the target lies on. Without reference masks the midline is the one found from the CT
intensities (`tracefix.repair.image_midline`) and the side is the one given by the display convention. On the design
split a stored readout, read with the midline and the side from the reference masks, is reused where the two midlines
differ by at most 1 % of the image width and the two sides agree. Every cell the label-free walk needs that fails this
test is re-read here, and so is a seeded sample of 10 reused cells per model and readout, which bounds the error of
the reuse against the noise level sigma.

  meter  (VisionReasoner, MedReasoner) the model's own run on every case whose label-free output half is not +1 (the
         reasoning check needs the meter only there); cases the meter has not read before (correct outputs outside
         the 30 seeded ones of `reasoning_meter.py`) are read here
  side   (MedGemma, VisionReasoner, MedReasoner) the stored runs in the four conditions native / qswap / flip /
         flipswap (the request, the request naming the twin, each on the original and on the mirrored image) of
         every failure whose label-free output lies on the twin's half (or on the midline with the box on the twin's
         half)
-> results/repair/lf_reread_<model>.jsonl (resumable). A row holds the label-free reading `S_lf` (for the meter also
   `verdict_lf` and `step_lf`, and the stored reading `S_lab`), the difference of the two midlines in % of the width
   (`d_mid_pct`) and whether the cell belongs to the reuse sample (`sample`).
With `--cohort <cohort>` (the validation or the test cohort) no stored readout is reused and the plan uses no reference
mask: every case whose label-free output half is not +1 gets the meter (VisionReasoner, MedReasoner) and the four side
cells (MedGemma, VisionReasoner, MedReasoner). Only these cases can be flagged by the checks that are on (wrong side,
reasoning), at any round, and the cause read before any repair is carried over (`loop_run.recheck_lf`), so no read
that the loop without reference masks needs is left pending.
-> results/repair/lf_reread_<model>_<cohort>.jsonl
`--plan` prints the number of re-reads without loading the model.
Usage: labelfree_reread.py <vr|medreasoner|medgemma> [--cohort C]
"""
import argparse, json, pathlib, sys, time
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools")); sys.path.insert(0, str(P3 / "backbones"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix.issues.sidepref import FRAME
from c1b_read import frame
from mirror_position import midline

TOL, N_SAMPLE, SEED = 0.01, 10, 20261203
REF = "totalseg_c1_devb"
CONDS = ("native", "qswap", "flip", "flipswap")


def geo(c, pres, cond, labelled=True):
    """(midline from the reference masks, label-free midline, image width, target right of the reference-based
    midline, target right by the convention) in the frame of one condition; midlines in pixels. labelled=False
    (cohorts other than the design split): the reference-based midline and side are not computed (None)."""
    lab, hu = frame(c, pres, cond)
    mf, _ = RP.image_midline(hu)
    o_lf = (RP.conv_sign(c["target"]) > 0) != cond.startswith("flip")
    if not labelled:
        return None, mf, lab.shape[1], None, o_lf
    ml, _ = midline(lab, hu)
    o = lab == TS.label_id(c["target"])
    o_lab = bool(np.nonzero(o)[1].mean() > ml)
    o_lf = (RP.conv_sign(c["target"]) > 0) != cond.startswith("flip")
    return ml, mf, lab.shape[1], o_lab, o_lf


def plan(model, C=REF):
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{C}.json").read_text())["cases"]}
    pres = TS.PRESENTATION[model]
    nat = {}
    for l in (P3 / f"results/laterality/{model}_{C}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            nat[r["case"]["key"]] = r
    jobs, reuse = [], []
    if C != REF:                                       # other cohorts: a label-free plan, nothing reused
        for k, c in coh.items():
            mk = np.load(P3 / f"results/laterality/masks/{model}/{k}.npz")["native"]
            _, mf, w, _, _ = geo(c, pres, "native", labelled=False)
            if RP.half_lf(mk, mf) * RP.conv_sign(c["target"]) == 1:
                continue
            if model in ("vr", "medreasoner"):
                jobs.append(("meter", k, "native"))
            jobs += [("side", k, cond) for cond in CONDS]
        return coh, nat, jobs
    rng = np.random.default_rng(SEED)
    mf_ = P3 / f"results/reasoning/meter_{model}.jsonl"
    metered = {r["key"] for r in map(json.loads, mf_.read_text().splitlines())
               if r.get("source") == "native" and r.get("S") and all(x is not None for x in r["S"])} if mf_.exists() else set()
    for k, c in coh.items():
        mk = np.load(P3 / f"results/laterality/masks/{model}/{k}.npz")["native"]
        ml, mf, w, o_lab, o_lf = geo(c, pres, "native")
        h = RP.half_lf(mk, mf) * RP.conv_sign(c["target"])
        bx = (nat[k].get("localisation") or {}).get("boxes") or []
        hb = RP.box_half(bx[0], mf, w) * RP.conv_sign(c["target"]) if bx else 0
        fail = nat[k]["mask"]["dice"] < 0.5
        if model in ("vr", "medreasoner") and h != 1:
            (jobs if abs(mf - ml) > TOL * w or o_lab != o_lf or k not in metered else reuse).append(("meter", k, "native"))
        if fail and (h == -1 or (h == 0 and hb == -1)):
            for cond in CONDS:
                ml2, mf2, w2, ol2, of2 = geo(c, pres, cond)
                (jobs if abs(mf2 - ml2) > TOL * w2 or ol2 != of2 else reuse).append(("side", k, cond))
    for kind in ("meter", "side"):
        pool = [x for x in reuse if x[0] == kind]
        for i in rng.permutation(len(pool))[:N_SAMPLE]:
            jobs.append(pool[i] + ("reuse-check",))
    return coh, nat, jobs


def main(model, C=REF):
    sfx = "" if C == REF else "_" + C
    coh, nat, jobs = plan(model, C)
    fo = P3 / f"results/repair/lf_reread_{model}{sfx}.jsonl"
    done = {(r["kind"], r["key"], r["cond"]) for r in map(json.loads, fo.read_text().splitlines())} if fo.exists() else set()
    jobs = [j for j in jobs if j[:3] not in done]
    print(f"{model}: {len(jobs)} re-reads (meter {sum(j[0] == 'meter' for j in jobs)}, side {sum(j[0] == 'side' for j in jobs)})", flush=True)
    if not jobs:
        return
    pres = TS.PRESENTATION[model]
    from tracefix.issues.sideprob import answer_prefix, stored_x0, own_mid, own_tokens
    from side_score import cell, query
    if model in ("vr", "medreasoner"):
        from reasoning_meter import Meter
        met = Meter(model); sc, rd, tok = met.sc, met.rd, met.tok
        from tracefix.issues.reasoning import diagnose as rdiag
        mfile = P3 / f"results/reasoning/meter_{model}{sfx}.jsonl"
        MET = {r["key"]: r for r in map(json.loads, mfile.read_text().splitlines())
               if r.get("source") == "native"} if mfile.exists() else {}
    else:
        from tracefix.adapters.hf_models import MedGemmaStages as M
        from tracefix.issues.sidepref import Scorer
        from tracefix.issues.sideprob import SideProb
        sc = Scorer(model, M()); tok = sc.M.a.proc.tokenizer; rd = SideProb(model, sc._lm(), tok)
    bat = {}
    for l in (P3 / f"results/laterality/{model}_{C}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] in CONDS:
            bat[(r["case"]["key"], r["condition"])] = r
    SIG = {"vr": 1.221, "medreasoner": 3.184, "medgemma": 1.336}[model]
    for j in jobs:
        kind, k, cond = j[:3]
        c = coh[k]
        t0 = time.time()
        rgb, lb = TS.present(c["case_id"], c["z"], pres)
        ml, mf, w, o_lab, o_lf = geo(c, pres, cond, labelled=(C == REF))
        cut = (lambda m: m / w) if model == "medgemma" else (lambda m: m * FRAME / w)
        row = {"kind": kind, "key": k, "cond": cond, "sample": len(j) > 3,
               "d_mid_pct": round(100 * (mf - ml) / w, 2) if ml is not None else None, "o_lab": o_lab, "o_lf": o_lf}
        if kind == "meter":
            img = Image.fromarray(cell("native", rgb, lb)[0])
            full = bat[(k, "native")]["reasoning"]["full"]
            tr = met.trajectory(c, img, cut(mf), o_lf, full)
            if tr and all(s is not None for s in tr["S"]):
                row.update({"S_lf": tr["S"], "S_lab": MET[k]["S"] if k in MET else None,
                            "verdict_lf": rdiag(tr["S"], tr["claims"], SIG)["verdict"], "step_lf": rdiag(tr["S"], tr["claims"], SIG).get("step")})
            else:
                row["S_lf"] = None
        else:
            r = bat[(k, cond)]
            full = r["reasoning"]["full"] if r.get("reasoning") else None
            im, _ = cell(cond, rgb, lb)
            pre = answer_prefix(model, full)
            if pre is None:
                row["S_lf"] = None
            else:
                gen = own_tokens(model, tok, pre)
                out = rd.read(sc._inputs(Image.fromarray(im), query(cond, c), ""), cut(mf), o_lf, own_mid(model, full),
                              stored_x0(model, full), gen)
                row["S_lf"] = out["S"] if out else None
        row["secs"] = round(time.time() - t0, 1)
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(kind, k, cond, row.get("S_lf") if kind == "side" else row.get("verdict_lf"), f"{row['secs']}s", flush=True)
    print(f"LF REREAD {model} complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model", choices=("vr", "medreasoner", "medgemma"))
    ap.add_argument("--cohort", default=REF); ap.add_argument("--plan", action="store_true", help="print the plan only")
    a = ap.parse_args()
    if a.plan:
        _, _, J = plan(a.model, a.cohort)
        print(a.model, a.cohort, len(J), "jobs:", {k: sum(j[0] == k for j in J) for k in ("meter", "side")})
    else:
        main(a.model, a.cohort)
