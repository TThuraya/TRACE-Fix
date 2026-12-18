#!/usr/bin/env python3
"""Read the follow-up runs on the design split: the placebo conditions, the edits of the model's own rationale and the
repair predictions on fresh scans. Also holds the helpers that many later scripts import: `frame` (label map and HU
of a condition's image), `rel_half` (the mask's half relative to the target) and `recs` (records by case and
condition).
  placebo   evaluation cohort (`totalseg_c1_devb`), all models: share of cases whose mask changes image half against
            native under the two meaning-preserving changes (qpara, shift) and under the side-word swap (qswap);
            median |Δ Dice|; per organ
  redit     VisionReasoner, MedReasoner, paired organs of the evaluation cohort: half change against native for
            claimswap, sideswap, placebo; effect = change rate minus the placebo's (scan-cluster bootstrap);
            claimswap: share that moves to the newly claimed side
  fresh     the repair-prediction test on the fresh cohort `totalseg_c1fresh_devb` (design-split scans not in the
            evaluation cohort): correct-side share native / mirror (flip) / side-word swap (qswap, against the
            ORIGINAL target) per model x organ, against results/laterality/c1b_predictions.json; direction test on
            the cells the predictions mark as tested (predicted change >= 0.20): the fresh change has the predicted
            sign and a size >= 0.10, pass if >= 80 % of them do; the mean absolute error of the predicted shares;
            success (Dice >= 0.5) of each repair against the original target
Halves: spine midline, 3 % margin (tools/mirror_position.py), each condition in its own image.
Usage: c1b_read.py [placebo|redit|fresh|all]  ->  results/laterality/c1b_<part>.{json,md}
"""
import collections, json, pathlib, random, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix.scoring import dice
from laterality_read import half
from laterality_extra import wilson
from tracefix.issues.claims import image_side_claim

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
PAIRED = ("kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right")
L = P3 / "results/laterality"
B = 2000
_cache = {}


def frame(c, pres, cond):
    """(label map, HU) of a condition's image."""
    k = (c["case_id"], c["z"], pres)
    if k not in _cache:
        _cache[k] = (TS.present(c["case_id"], c["z"], pres)[1], TS.present_hu(c["case_id"], c["z"], pres)[0])
    lab, hu = _cache[k]
    if cond.startswith("flip"):
        return lab[:, ::-1], hu[:, ::-1]
    if cond == "shift":
        ls, hs = np.zeros_like(lab), np.empty_like(hu)
        ls[2:], hs[2:], hs[:2] = lab[:-2], hu[:-2], hu[:1]
        return ls, hs
    return lab, hu


def rel_half(mk, c, pres, cond):
    """Half of the mask relative to the target's half in the ORIGINAL image (+1 on the target's side, -1 opposite,
    0 midline / empty); flip conditions are mapped back."""
    lab, hu = frame(c, pres, "native")
    t = half(lab == TS.label_id(c["target"]), lab, hu)
    lb2, hu2 = frame(c, pres, cond)
    h = half(mk, lb2, hu2)
    return (-h if cond.startswith("flip") else h) * t


def recs(path):
    out = collections.defaultdict(dict)
    if path.exists():
        for l in path.read_text().splitlines():
            r = json.loads(l); out[r["case"]["key"]][r["condition"]] = r
    return out


def boot_diff(rows, a, b, rng):
    """Scan-cluster bootstrap of mean(a) - mean(b) over rows with both; rows: [(case_id, {cond: 0/1})]."""
    by = collections.defaultdict(list)
    for cid, d in rows:
        if a in d and b in d:
            by[cid].append(d[a] - d[b])
    ids = sorted(by)
    if not ids:
        return None, None
    est = float(np.mean([v for i in ids for v in by[i]]))
    bs = []
    for _ in range(B):
        s = [v for i in rng.choices(ids, k=len(ids)) for v in by[i]]
        bs.append(np.mean(s))
    return est, [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def placebo():
    coh = json.loads((P3 / "cohorts/totalseg_c1_devb.json").read_text())["cases"]
    out, md = {}, ["# Placebo noise floor (C1, dev_b)\n",
                   "Share of cases whose mask changes image half against native (readable pairs only). qpara: 'the' → "
                   "'this' in the query; shift: image moved 2 px down; qswap: the side word (or liver ↔ spleen) swapped.\n"]
    for key, name in MODELS:
        R = recs(L / f"{key}_totalseg_c1_devb.jsonl"); pres = TS.PRESENTATION[key]
        rows = []
        for c in coh:
            f = L / f"masks/{key}/{c['key']}.npz"
            if c["key"] not in R or not f.exists():
                continue
            ms = np.load(f)
            if not {"native", "qpara", "shift"} <= set(ms.files):
                continue
            h = {k: rel_half(ms[k], c, pres, k) for k in ("native", "qswap", "qpara", "shift") if k in ms.files}
            dd = {k: abs(R[c["key"]][k]["mask"]["dice"] - R[c["key"]]["native"]["mask"]["dice"]) for k in ("qpara", "shift") if k in R[c["key"]]}
            rows.append({"key": c["key"], "case_id": c["case_id"], "target": c["target"], "halves": h, "ddice": dd})
        if not rows:
            continue
        o = out[name] = {"n": len(rows), "by": {}}
        md.append(f"## {name} · {len(rows)} cases\n")
        md.append("| subset | qpara changes half | shift changes half | side-word swap changes half | qpara \\|ΔDice\\| median | shift \\|ΔDice\\| median |")
        md.append("|---|---|---|---|---|---|")
        for sub in ("all",) + PAIRED + ("liver", "spleen"):
            rs = rows if sub == "all" else [r for r in rows if r["target"] == sub]
            cell = {}
            for k in ("qpara", "shift", "qswap"):
                rd = [r for r in rs if r["halves"].get("native") and r["halves"].get(k)]
                ch = sum(r["halves"][k] != r["halves"]["native"] for r in rd)
                cell[k] = [ch, len(rd), wilson(ch, len(rd))]
            dq = [r["ddice"]["qpara"] for r in rs if "qpara" in r["ddice"]]; ds = [r["ddice"]["shift"] for r in rs if "shift" in r["ddice"]]
            cell["ddice"] = [float(np.median(dq)) if dq else None, float(np.median(ds)) if ds else None]
            o["by"][sub] = cell
            f = lambda k: f"{cell[k][0]}/{cell[k][1]}"
            md.append(f"| {sub} | {f('qpara')} | {f('shift')} | {f('qswap')} | {cell['ddice'][0] or 0:.3f} | {cell['ddice'][1] or 0:.3f} |")
        md.append("")
        o["rows"] = rows
    return out, md


def redit():
    coh = {c["key"]: c for c in json.loads((P3 / "cohorts/totalseg_c1_devb.json").read_text())["cases"]}
    rng = random.Random(2027)
    out, md = {}, ["# Own-rationale edits (C1 paired organs, dev_b)\n",
                   "Half change against the C1 native run. Effect = change rate of the edit minus the placebo's, on the "
                   "cases that have both; 95 % scan-cluster bootstrap.\n"]
    for key, name in MODELS[2:]:
        E = recs(L / f"{key}_redit_totalseg_c1_devb.jsonl"); N = recs(L / f"{key}_totalseg_c1_devb.jsonl")
        if not E:
            continue
        pres = TS.PRESENTATION[key]; rows, moved = [], [0, 0]
        for k, er in E.items():
            c = coh[k]
            em = np.load(L / f"masks/{key}_redit/{k}.npz"); nm = np.load(L / f"masks/{key}/{k}.npz")
            hn = rel_half(nm["native"], c, pres, "native")
            if not hn:
                continue
            d = {}
            for cond in ("claimswap", "sideswap", "placebo"):
                if cond in em.files:
                    he = rel_half(em[cond], c, pres, "native")
                    if he:
                        d[cond] = int(he != hn)
            rows.append((c["case_id"], d))
            if "claimswap" in em.files:                                       # moved to the newly claimed side?
                cl = image_side_claim(N[k]["native"]["reasoning"]["text"])
                lab, hu = frame(c, pres, "native")
                he_img = half(em["claimswap"], lab, hu)
                if cl in ("left", "right") and he_img:
                    moved[1] += 1; moved[0] += he_img == (-1 if cl == "right" else 1)
        o = out[name] = {}
        md.append(f"## {name}\n")
        for cond in ("claimswap", "sideswap", "placebo"):
            rd = [d[cond] for _, d in rows if cond in d]
            o[cond] = [sum(rd), len(rd), wilson(sum(rd), len(rd))]
            md.append(f"- {cond}: changes half in {sum(rd)}/{len(rd)}")
        for cond in ("claimswap", "sideswap"):
            est, ci = boot_diff(rows, cond, "placebo", rng)
            o[cond + "_effect"] = [est, ci]
            if est is not None:
                md.append(f"- effect of {cond} (minus placebo): {est:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        o["claimswap_moved_to_new_claim"] = moved
        md.append(f"- claimswap: mask on the newly claimed side in {moved[0]}/{moved[1]} readable cases\n")
    return out, md


def fresh():
    coh = json.loads((P3 / "cohorts/totalseg_c1fresh_devb.json").read_text())["cases"]
    c1 = {c["case_id"] for c in json.loads((P3 / "cohorts/totalseg_c1_devb.json").read_text())["cases"]}
    assert not {c["case_id"] for c in coh} & c1, "fresh cohort overlaps C1"
    pred = json.loads((L / "c1b_predictions.json").read_text())
    out, md = {}, ["# Repair predictions on fresh dev_b scans\n",
                   "Correct-side share (midline excluded) on the fresh cohort vs the share predicted from C1. Direction "
                   "test on cells with a predicted change ≥ 0.20: fresh change same sign and ≥ 0.10.\n",
                   "| model | organ | native fresh (C1) | mirror fresh (pred.) | side-word swap fresh (pred.) | success native / mirror / swap |",
                   "|---|---|---|---|---|---|"]
    tested = passed = 0; errs = []
    for key, name in MODELS:
        R = recs(L / f"{key}_totalseg_c1fresh_devb.jsonl")
        if not R or name not in pred:
            continue
        pres = TS.PRESENTATION[key]; out[name] = {}
        for o in PAIRED:
            acc = {r: [0, 0] for r in ("native", "mirror", "sideswap")}; succ = {r: [0, 0] for r in acc}
            for c in (c for c in coh if c["target"] == o):
                f = L / f"masks/{key}/{c['key']}.npz"
                if c["key"] not in R or not f.exists():
                    continue
                ms = np.load(f)
                if not {"native", "qswap", "flip"} <= set(ms.files):
                    continue
                lab, _ = frame(c, pres, "native"); labF, _ = frame(c, pres, "flip")
                gt, gtF = lab == TS.label_id(o), labF == TS.label_id(o)
                for r, cond, g in (("native", "native", gt), ("mirror", "flip", gtF), ("sideswap", "qswap", gt)):
                    h = rel_half(ms[cond], c, pres, cond)
                    if h:
                        acc[r][1] += 1; acc[r][0] += h == 1
                    dd = dice(ms[cond], g) or 0.0
                    succ[r][1] += 1; succ[r][0] += dd >= 0.5
            cell = {r: [acc[r][0] / acc[r][1] if acc[r][1] else None, acc[r][1], wilson(*acc[r])] for r in acc}
            cell["success"] = {r: succ[r] for r in succ}
            p = pred[name][o]
            for r in ("mirror", "sideswap"):
                if cell[r][0] is None or cell["native"][0] is None:
                    continue
                errs.append(abs(cell[r][0] - p[r][0]))
                if p[r + "_tested"]:
                    ch = cell[r][0] - cell["native"][0]
                    ok = np.sign(ch) == np.sign(p[r + "_change"]) and abs(ch) >= 0.10
                    tested += 1; passed += bool(ok); cell[r + "_direction_ok"] = bool(ok)
            out[name][o] = cell
            fm = lambda r: f"{cell[r][0]:.2f}" if cell[r][0] is not None else "–"
            mark = lambda r: "" if (r + "_direction_ok") not in cell else (" ✓" if cell[r + "_direction_ok"] else " ✗")
            sc = " / ".join(f"{succ[r][0]}/{succ[r][1]}" for r in ("native", "mirror", "sideswap"))
            md.append(f"| {name} | {o} | {fm('native')} ({p['native'][0]:.2f}) | {fm('mirror')} ({p['mirror'][0]:.2f}){mark('mirror')} | "
                      f"{fm('sideswap')} ({p['sideswap'][0]:.2f}){mark('sideswap')} | {sc} |")
    out["_tests"] = {"direction_passed": passed, "direction_tested": tested, "mae": float(np.mean(errs)) if errs else None}
    md.append(f"\n**Direction test: {passed}/{tested} cells** (pass: ≥ 80 %). Mean |fresh − predicted| share: "
              f"{out['_tests']['mae']:.3f}." if tested else "\nNo tested cells read.")
    return out, md


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("placebo", placebo), ("redit", redit), ("fresh", fresh)):
        if part in (name, "all"):
            o, md = fn()
            (L / f"c1b_{name}.json").write_text(json.dumps(o, default=str))
            (L / f"c1b_{name}.md").write_text("\n".join(md))
            print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
