#!/usr/bin/env python3
"""The stage walk without reference masks, validated against the walk with reference masks on the design split.

Every case of the design split (all 180 per model, correct outputs included) is walked through the label-free checks
in the order of the pipeline; the first check that fires names the issue and its repair (code in brackets):
  perception   too little evidence of the organ in the probe map on the side where the convention places it
               (r0: no token on that side reaches logit 0; r1: fewer than 2 do) [P-Z]
  reasoning    VisionReasoner and MedReasoner: the output is not on the convention side and the pointing meter, read
               with the label-free midline, says "caused by sentence k*" or "drifted" [R-S for a decisive sentence of
               VisionReasoner, else R-D]
  wrong side   the mask lies on the half opposite the convention side, or it lies on the midline or is empty and its
               box is on that half; the cause comes from the side readout with the label-free midline (LENS: a
               mirror test) [L-W, L-F or L-V; MedGemma, whose box does not follow the request: L-P]
  wrong place  r0: no token inside the box reaches logit 0; r1: the top-1 probe token on the convention side lies
               outside the box [L-P]
  wrong size   the size ratio of the box lies outside the 10th to 90th percentile of the ratio over the model's correct
               outputs; r0: box area over the organ's median area on the design split; r1: box area over the area of
               the convention-side tokens that reach logit 0 [L-Z; MedGemma: L-P]
  mask         models with a box: the tight box of the mask overlaps the box with IoU < 0.5 [M-B]
Repair codes: P-Z Zoom in, R-S Edit the sentence, R-D Re-decode, L-W Restate the side, L-F Flip and check, L-V Verify
the side, L-P Move the box, L-Z Re-fit the box, M-B Search nearby boxes. LENS has no box; its box is the tight box of
its mask.
Validation, per check, on the failures that reach it: sensitivity and precision against the check with reference masks
(results/stage/stage_c1.json, `stage_refresh.py`). A quantity counts only if its denominator is at least 5; `gated`
marks a check for which at least one does, and `passes` a check whose counted quantities all reach 0.75. For
perception, place, size and mask the first variant that passes (r0 before r1) is chosen, otherwise the check is off
("no label-free check"); the reasoning and wrong-side checks have one variant. The loop without reference masks uses
only the checks that pass (`loop_run.lf_variants`). Also reported: how often the label-free walk picks the matched
repair of the walk with reference masks, the correct outputs it flags, pending reads, and the error of reused
readouts.
Readouts: the re-reads of `labelfree_reread.py` where they exist, else (design split only) the stored readouts, which
that script re-reads wherever the label-free midline differs from the reference-based one by more than 1 % of the
image width or the sides disagree; a cell with neither is "pending".
Reads the model's runs and masks (results/laterality/<model>_<cohort>.jsonl, results/laterality/masks/<model>/), the
probe maps (results/repair/probe_maps_<model>.npz), the stored readouts (results/reasoning/meter_<model>.jsonl,
results/laterality/side_probs_<model>_<cohort>.jsonl), the re-reads (results/repair/lf_reread_<model>.jsonl) and the
model-level read of request following (results/localisation/condition_c1.json).
The walk is the class `LFModel`, usable on any output of the model: the loop without reference masks
(`loop_run.py --mode product`) calls `flags(k, mask, box)` and `walk(k, flags, var, meter=..., cause=..., l0=...)`
on repaired outputs.
Usage: labelfree_walk.py  ->  results/repair/labelfree_devb.{json,md}
"""
import collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix.issues.reasoning import diagnose as rdiag
from side_read import decompose, explain
from c1b_read import frame
from mirror_position import midline

REF = "totalseg_c1_devb"                                         # the cohort the thresholds are fitted on
MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
SIGMA = {"medgemma": 1.336, "lens": 1.10, "vr": 1.221, "medreasoner": 3.184}
TOL = 0.01
OUT = P3 / "results/repair"
CAUSE_REPAIR = {"side word mapped to the wrong image side": "L-W", "side word read but inverted": "L-W",
                "fixed image side (ignores the request)": "L-F", "prefers the twin organ by appearance": "L-V",
                "undecided": "L-V", "twin preferred, no single driver": "L-V", "side correct, failure elsewhere": "L-V"}


def labelled_repair(model, f):
    """The matched repair, as a code, of the issue that the walk with reference masks names for the failure f."""
    st, part, iss = f["stage"], f["part"], f["issue"]
    if st == "perception":
        return "P-Z"
    if st == "reasoning":
        return "R-S" if (model == "vr" and part == "decisive sentence") else "R-D"
    if iss == "L0 box does not follow the request":
        return "L-P"
    if part == "wrong side":
        if "side word" in iss:
            return "L-W"
        if "fixed image side" in iss:
            return "L-F"
        return "L-V"
    if part in ("wrong place", "needs a different box"):
        return "L-P"
    if part == "wrong size":
        return "L-Z"
    if iss == "M1 prompt-limited":
        return "M-B"
    return "none"


def org(t):
    return t.replace("_left", "").replace("_right", "")


class LFModel:
    """The label-free walk of one model on one cohort. The thresholds are fitted on the design split (the organs'
    median areas from the reference masks, the size ranges from the model's correct outputs) and copied unchanged to
    any other cohort. reuse: whether stored readouts, read with the reference-based midline, may stand in for a
    label-free read (default: on the design split only); the meter reuses a stored read only where the two midlines
    agree within TOL of the image width. Without reuse every readout is a label-free re-read and the reference-based
    midline is not computed. Off the design split the input files carry the cohort's name
    (probe_maps_<key>_<cohort>.npz, meter_<key>_<cohort>.jsonl, lf_reread_<key>_<cohort>.jsonl)."""
    def __init__(self, key, cohort=REF, ref=REF, reuse=None):
        self.key, self.cohort, self.ref = key, cohort, ref
        self.reuse = (cohort == ref) if reuse is None else reuse
        sfx = "" if cohort == ref else f"_{cohort}"
        pres = TS.PRESENTATION[key]
        self.coh = coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
        C = json.loads((P3 / "results/localisation/condition_c1.json").read_text())
        nm = dict(MODELS)[key]
        self.nat, self.masks = {}, {}
        for l in (P3 / f"results/laterality/{key}_{cohort}.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["condition"] == "native":
                self.nat[r["case"]["key"]] = r
        self.pm = np.load(OUT / f"probe_maps_{key}{sfx}.npz")
        fr, ch = C.get(nm, {}).get("follow_rate"), C.get(nm, {}).get("follow_chance")
        self.l0 = bool(fr) and fr[1] <= ch
        # readouts: stored ones (reference-based midline) and label-free re-reads
        self.MET, self.MET_step = {}, {}
        mfile = P3 / f"results/reasoning/meter_{key}{sfx}.jsonl"
        if key in ("vr", "medreasoner") and mfile.exists():
            for r in map(json.loads, mfile.read_text().splitlines()):
                if r.get("source") == "native" and r.get("S") and all(s is not None for s in r["S"]):
                    d = rdiag(r["S"], r["claims"], SIGMA[key])
                    self.MET[r["key"]], self.MET_step[r["key"]] = d["verdict"], d.get("step")
        self.SID = collections.defaultdict(dict)
        sp = P3 / f"results/laterality/side_probs_{key}_{cohort}.jsonl"
        if key != "lens" and sp.exists():
            for r in map(json.loads, sp.read_text().splitlines()):
                if r["source"] == "battery" and r.get("S") is not None:
                    self.SID[r["key"]][r["cond"]] = r["S"]
        self.RR = collections.defaultdict(dict)
        rf = OUT / f"lf_reread_{key}{sfx}.jsonl"
        self.reuse_err = collections.defaultdict(list)
        if rf.exists():
            for r in map(json.loads, rf.read_text().splitlines()):
                self.RR[(r["kind"], r["key"])][r["cond"]] = r
                if r.get("sample") and r.get("S_lf") is not None:
                    lab = self.SID[r["key"]].get(r["cond"]) if r["kind"] == "side" else (r.get("S_lab") or [None])[-1]
                    new = r["S_lf"] if r["kind"] == "side" else r["S_lf"][-1]
                    if lab is not None:
                        self.reuse_err[r["kind"]].append(abs(new - lab))
        # size: label-free ratio = own box area / the organ's median tight-box area over the design split
        org_area = collections.defaultdict(list)
        self.geo = {}
        for k, c in coh.items():
            lab, hu = frame(c, pres, "native")
            ml = midline(lab, hu)[0] if self.reuse else None; mf, _ = RP.image_midline(hu)
            if cohort == ref:
                tb = RP.tight(lab == TS.label_id(c["target"]))
                org_area[org(c["target"])].append((tb[2] - tb[0] + 1) * (tb[3] - tb[1] + 1))
            z = np.load(P3 / f"results/laterality/masks/{key}/{k}.npz")
            self.masks[k] = {cn: z[cn] for cn in ("native", "qswap", "flip") if cn in z.files}
            self.geo[k] = (ml, mf, lab.shape[1])
        if cohort != ref:                                                # copied unchanged from the design split
            T = LFModel(key, ref, ref)
            self.med_area, self.lo, self.hi, self.lo1, self.hi1 = T.med_area, T.lo, T.hi, T.lo1, T.hi1
            return
        self.med_area = {o: float(np.median(v)) for o, v in org_area.items()}
        ratio_succ = [self.lf_ratio(k, self.own_box(k)) for k in coh
                      if self.nat[k]["mask"]["dice"] >= 0.5 and self.lf_ratio(k, self.own_box(k))]
        self.lo, self.hi = float(np.percentile(ratio_succ, 10)), float(np.percentile(ratio_succ, 90))
        self.lo1, self.hi1 = 0, 1e9                                      # set below, from r1 of the correct outputs
        probe_ratio_succ = []
        for k in coh:
            fl = self.flags(k, self.masks[k]["native"], self.own_box(k))
            if self.nat[k]["mask"]["dice"] >= 0.5 and fl.get("ratio_r1"):
                probe_ratio_succ.append(fl["ratio_r1"])
        if probe_ratio_succ:
            self.lo1, self.hi1 = float(np.percentile(probe_ratio_succ, 10)), float(np.percentile(probe_ratio_succ, 90))

    # -- per output
    def own_box(self, k):
        bx = (self.nat[k].get("localisation") or {}).get("boxes") or []
        return [float(v) for v in bx[0]] if bx else RP.tight(self.masks[k]["native"])

    def lf_ratio(self, k, b):
        return None if not b else (b[2] - b[0] + 1) * (b[3] - b[1] + 1) / self.med_area[org(self.coh[k]["target"])]

    def flags(self, k, mk, b):
        """The label-free reads of one output (mask, box) of case k: the image half of the mask and of the box relative
        to the convention side (`h`, `hb`), and per check and variant whether it fires. Perception reads the input,
        so it does not depend on the output."""
        c = self.coh[k]
        ml, mf, w = self.geo[k]
        s = RP.conv_sign(c["target"])
        p = self.pm[k]; gh, gw = p.shape
        ii, jj = np.mgrid[0:gh, 0:gw]
        sc, x, y = p.ravel(), (jj.ravel() + 0.5) * w / gw, (ii.ravel() + 0.5) * mk.shape[0] / gh
        conv = (x > mf) if s > 0 else (x < mf)
        h = RP.half_lf(mk, mf) * s
        hb = RP.box_half(b, mf, w) * s if b else 0
        fl = {"h": h, "hb": hb, "b": b}
        fl["perc_r0"] = not (conv.any() and sc[conv].max() >= 0)
        fl["perc_r1"] = int((sc[conv] >= 0).sum()) < 2
        if b:
            inside = (x >= b[0]) & (x <= b[2]) & (y >= b[1]) & (y <= b[3])
            fl["place_r0"] = (not inside.any()) or sc[inside].max() < 0
            j = np.where(conv)[0][int(np.argmax(sc[conv]))] if conv.any() else None
            fl["place_r1"] = j is None or not bool(inside[j])
            r0 = self.lf_ratio(k, b)
            est = int((sc[conv] >= 0).sum()) * (w / gw) * (mk.shape[0] / gh)
            r1 = ((b[2] - b[0] + 1) * (b[3] - b[1] + 1) / est) if est > 0 else None
            fl["ratio_r0"], fl["ratio_r1"] = r0, r1
            fl["mask_r0"] = self.key != "lens" and RP.box_iou(RP.tight(mk), b) < 0.5
        for v, (a_, b_) in (("r0", (self.lo, self.hi)), ("r1", (self.lo1, self.hi1))):
            r = fl.get("ratio_" + v)
            fl["size_" + v] = r is not None and (r > b_ or r < a_)
        return fl

    def meter0(self, k):
        """Verdict of the meter before any repair, with the label-free midline -> (verdict, source): the re-read,
        else the stored read where the midlines agree within TOL, else pending."""
        ml, mf, w = self.geo[k]
        rr = self.RR[("meter", k)].get("native")
        if rr and rr.get("verdict_lf"):
            return rr["verdict_lf"], "re-read"
        if self.reuse and abs(mf - ml) <= TOL * w and k in self.MET:
            return self.MET[k], "reused"
        return None, "pending"

    def cause0(self, k):
        """Cause of a wrong side before any repair, from the side readout with the label-free midline and side ->
        (cause, source). LENS, whose side readout needs the reference masks, uses a mirror test instead: the halves of
        its masks for the request, for the request that names the twin, and on the mirrored image."""
        c = self.coh[k]
        if self.key == "lens":
            mf = self.geo[k][1]; s = RP.conv_sign(c["target"])
            m = self.masks[k]
            n = RP.half_lf(m["native"], mf) * s
            q = RP.half_lf(m["qswap"], mf) * s
            fl = RP.half_lf(m["flip"][:, ::-1], mf) * s
            if not (n and q and fl):
                return "undecided", "mirror test"
            word_used = n != q
            position = fl != n
            if word_used and position:
                return "side word mapped to the wrong image side", "mirror test"
            if word_used:
                return "side word read but inverted", "mirror test"
            return ("fixed image side (ignores the request)" if position else "prefers the twin organ by appearance"), "mirror test"
        S, src = {}, "reused"
        for cond in ("native", "qswap", "flip", "flipswap"):
            rr = self.RR[("side", k)].get(cond)
            if rr and rr.get("S_lf") is not None:
                S[cond] = rr["S_lf"]; src = "re-read"
            elif self.reuse and cond in self.SID[k]:
                S[cond] = self.SID[k][cond]
        if len(S) < 4:
            return None, "pending"
        return explain(S["native"], decompose(S), SIGMA[self.key]), src

    def walk(self, k, fl, var, meter=None, cause=None, l0=None):
        """The walk, in the order of the pipeline, on the flags of one output -> (check, repair, source). var: the
        chosen variant per check (perception / place / size / mask; None: no label-free check) and, for the loop,
        reasoning / side False where that check failed validation (default: on). meter / cause: (value, source) in
        place of the reads before any repair (the loop passes re-read or carried values); l0: in place of the
        model-level read of request following (False for a box that a repair placed)."""
        l0 = self.l0 if l0 is None else l0
        if fl["perc_" + var["perception"]] if var["perception"] else False:
            return ("perception", "P-Z", "")
        if self.key in ("vr", "medreasoner") and fl["h"] != 1 and var.get("reasoning", True):
            v, src = meter if meter is not None else self.meter0(k)
            if v in ("reasoning-caused", "drifted"):
                return ("reasoning", "R-S" if (self.key == "vr" and v == "reasoning-caused") else "R-D", src)
            if v is None and meter is None:
                return ("pending", "meter", "")
        if (fl["h"] == -1 or (fl["h"] == 0 and fl["hb"] == -1)) and var.get("side", True):
            if l0:
                return ("wrong side", "L-P", "")
            cs, src = cause if cause is not None else self.cause0(k)
            return ("wrong side", CAUSE_REPAIR.get(cs, "L-V"), src) if cs else ("pending", "side readout", "")
        if fl["b"] and var["place"] and fl["place_" + var["place"]]:
            return ("wrong place", "L-P", "")
        if fl["b"] and var["size"] and fl["size_" + var["size"]]:
            return ("wrong size", "L-P" if l0 else "L-Z", "")
        if fl["b"] and var["mask"] and fl.get("mask_" + var["mask"]):
            return ("mask", "M-B", "")
        return ("no issue", "none", "")


def main():
    ST = json.loads((P3 / "results/stage/stage_c1.json").read_text())
    report, md = {}, ["# Product mode · label-free walk vs the labelled walk (C1 dev_b; development data)\n",
                      "Bar: per check, sensitivity and precision ≥ 75 % on failures (checks with < 5 labelled "
                      "positives reported, not gated). Successes flagged = cases the product loop would touch although "
                      "they already succeed.\n"]
    for key, nm in MODELS:
        M = LFModel(key)
        coh = M.coh
        fail = {f["key"]: f for f in ST[nm]["cases"]}
        flags = {k: M.flags(k, M.masks[k]["native"], M.own_box(k)) for k in coh}
        walk = lambda k, var: M.walk(k, flags[k], var)
        rows = []
        LABF = {"perception": lambda f: f and f["stage"] == "perception",
                "reasoning": lambda f: f and f["stage"] == "reasoning",
                "wrong side": lambda f: f and f["part"] == "wrong side",
                "place": lambda f: f and f["part"] in ("wrong place", "needs a different box"),
                "size": lambda f: f and f["part"] == "wrong size",
                "mask": lambda f: f and f["stage"] == "mask"}
        CHECK = {"perception": "perception", "place": "wrong place", "size": "wrong size", "mask": "mask"}

        def gate(name, var):
            """Sensitivity / precision of one check against the walk with reference masks, on the failures that reach
            it in the walk with `var` (that no earlier check flags; for perception, every failure)."""
            order = ("perception", "place", "size", "mask")
            off = {**var, **{n: None for n in order[order.index(name):]}}
            reach = list(fail) if name == "perception" else [k for k in fail if walk(k, off)[0] == "no issue"]
            pos = [k for k in reach if LABF[name](fail[k])]
            calls = [k for k in reach if walk(k, var)[0] == CHECK.get(name, name)]
            both = [k for k in pos if k in calls]
            sens = len(both) / len(pos) if pos else None
            prec = sum(bool(LABF[name](fail[k])) for k in calls) / len(calls) if calls else None
            gated = len(pos) >= 5 or len(calls) >= 5          # a quantity counts when its own denominator is >= 5
            ok_s = len(pos) < 5 or (sens is not None and sens >= 0.75)
            ok_p = len(calls) < 5 or (prec is not None and prec >= 0.75)
            return {"labelled_pos": len(pos), "lf_calls": len(calls), "sensitivity": sens, "precision": prec, "gated": gated,
                    "passes": ok_s and ok_p}
        var = {"perception": None, "place": None, "size": None, "mask": None}
        per, chosen = {}, {}
        for name, variants in (("perception", ("r0", "r1")), ("place", ("r0", "r1")), ("size", ("r0", "r1")), ("mask", ("r0",))):
            pick = None
            for v in variants:
                g = gate(name, {**var, name: v}); per[f"{name} {v}"] = g
                if pick is None and g["passes"] and g["lf_calls"] > 0:
                    pick = v
            var[name] = pick; chosen[name] = pick or "no label-free check"
        for name in ("reasoning", "wrong side"):
            if name == "reasoning" and key not in ("vr", "medreasoner"):
                continue
            pos = [k for k in fail if LABF[name](fail[k])]
            calls = [k for k in fail if walk(k, var)[0] == name]
            both = [k for k in pos if k in calls]
            per[name] = {"labelled_pos": len(pos), "lf_calls": len(calls), "sensitivity": len(both) / len(pos) if pos else None,
                         "precision": sum(bool(LABF[name](fail[k])) for k in calls) / len(calls) if calls else None,
                         "gated": len(pos) >= 5 or len(calls) >= 5}
            per[name]["passes"] = (len(pos) < 5 or (per[name]["sensitivity"] or 0) >= 0.75) and (len(calls) < 5 or (per[name]["precision"] or 0) >= 0.75)
        for k, c in coh.items():
            f = fail.get(k)
            wk = walk(k, var)
            rows.append({"key": k, "fail": f is not None, "lf_check": wk[0], "lf_repair": wk[1], "src": wk[2],
                         "lab_repair": labelled_repair(key, f) if f else None, "lab_part": f["part"] if f else None,
                         "lab_stage": f["stage"] if f else None})
        F = [r for r in rows if r["fail"]]
        Sx = [r for r in rows if not r["fail"]]
        ws = [r for r in F if r["lab_part"] == "wrong side" and r["lf_check"] == "wrong side"]
        cause_agree = sum(r["lf_repair"] == r["lab_repair"] for r in ws)
        e2e = sum(r["lf_repair"] == r["lab_repair"] for r in F)
        flagged = sum(r["lf_repair"] != "none" for r in Sx)
        pend = collections.Counter(r["lf_repair"] for r in rows if r["lf_check"] == "pending")
        report[nm] = {"failures": len(F), "successes": len(Sx), "end_to_end_agree": e2e, "checks": per, "chosen": chosen,
                      "cause_repair_agree_on_shared_wrong_side": [cause_agree, len(ws)], "successes_flagged": flagged,
                      "successes_flagged_by": dict(collections.Counter(r["lf_check"] for r in Sx if r["lf_repair"] != "none")),
                      "pending": dict(pend), "size_limits_lf": [M.lo, M.hi],
                      "reuse_check_abs_dS": {k2: [round(float(np.median(v)), 3), round(float(np.max(v)), 3), len(v)] for k2, v in M.reuse_err.items()},
                      "confusion": {f"{a} -> {b}": v for (a, b), v in collections.Counter((r["lab_repair"], r["lf_repair"]) for r in F).most_common()},
                      "rows": rows}
        md.append(f"## {nm}\n")
        md.append(f"End-to-end: the label-free walk picks the labelled walk's matched repair on **{e2e}/{len(F)}** failures "
                  f"({100 * e2e / max(len(F), 1):.0f} %); successes flagged **{flagged}/{len(Sx)}**"
                  + (f"; pending re-reads {dict(pend)}" if pend else "") + ".\n")
        md.append("Chosen variants: " + ", ".join(f"{a} {b}" for a, b in chosen.items()) + "\n")
        md.append("| check | labelled positives | label-free calls | sensitivity | precision | gated | passes |")
        md.append("|---|---|---|---|---|---|---|")
        for name, v in per.items():
            fmt = lambda z: "–" if z is None else f"{z:.2f}"
            md.append(f"| {name} | {v['labelled_pos']} | {v['lf_calls']} | {fmt(v['sensitivity'])} | {fmt(v['precision'])} | "
                      f"{'yes' if v['gated'] else 'no (< 5)'} | {'✓' if v['passes'] else '✗'} |")
        md.append(f"\nSide cause → repair, on failures both walks call wrong side: {cause_agree}/{len(ws)} agree.")
        if M.reuse_err:
            md.append("Reuse check (|ΔS| of reused readouts, median / max / n): "
                      + "; ".join(f"{k2} {v}" for k2, v in report[nm]["reuse_check_abs_dS"].items()) + f" (noise σ {SIGMA[key]}).")
        md.append("")
    (OUT / "labelfree_devb.json").write_text(json.dumps(report, indent=1))
    (OUT / "labelfree_devb.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
