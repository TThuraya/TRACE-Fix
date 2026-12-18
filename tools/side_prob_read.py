#!/usr/bin/env python3
"""Per-case causes of a wrong side from the geometry-free side probability (side_prob.py). Default cohort: the
evaluation cohort of the design split.
Same decomposition, sigma rule and explanation rule as side_read.py; the checks of this readout:
  f1  fidelity: native battery cells, the readout's greedy x0 = the x0 the model wrote, >= 90 %          (required)
  v1  sign(S) = the half of the actual output, >= 75 % of readable cells                                 (required)
  c1  MedGemma control: sign(S_prob) = sign(S_fixed) where |S_fixed| > sigma_fixed, >= 75 %   (required, all models)
  p1  native |S1| below the median -> the side changes under the placebos more often (bootstrap CI > 0) (supporting)
  v2, v3 (VisionReasoner plants), v5 as in side_read.py.
A model's explanations are used only if f1 and v1 pass for it and c1 passes.
Usage: side_prob_read.py  ->  results/laterality/side_explain_c1_prob.{json,md}
       side_prob_read.py --cohort C (another cohort, e.g. of the validation or test split): sigma is taken from the
       design-split output side_explain_c1_prob.json (no placebo cells are run on C); the per-case explanations by the
       same rule; the checks that need placebos or plants (p1, v3) are skipped, v5 runs only if C has own-rationale
       edits and c1 only if MedGemma's side-preference scores exist for C.
       -> results/laterality/side_explain_c1_prob_<C>.{json,md}
"""
import argparse, collections, json, pathlib, re, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix.issues.claims import image_side_claim
from laterality_read import half
from laterality_extra import wilson
from c1b_read import rel_half, frame, recs
from side_read import decompose, explain, NAMES

MODELS = (("medgemma", "MedGemma-4B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
L = P3 / "results/laterality"
REF = "totalseg_c1_devb"
ORGANS = ("kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right", "liver", "spleen")
EXPL = list(NAMES.values()) + ["undecided", "side correct, failure elsewhere", "twin preferred, no single driver"]


def load(f):
    S, rows = collections.defaultdict(dict), []
    if f.exists():
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        for r in rows:
            if r.get("S") is not None:
                S[(r["key"], r["source"])][r["cond"]] = r["S"]
    return S, rows


def sigma(bat):
    sh = [v[p] - v["native"] for v in bat.values() for p in ("qpara", "shift") if p in v and "native" in v]
    return (float(1.4826 * np.median(np.abs(np.array(sh) - np.median(sh)))) if sh else None), sh


def boot_ci(pairs, rng, n=2000):
    """pairs: [(case_id, group 0/1, flip 0/1)]; scan-cluster bootstrap of rate(group 1) - rate(group 0)."""
    by = collections.defaultdict(list)
    for cid, g, f in pairs:
        by[cid].append((g, f))
    ids = sorted(by)

    def diff(sample):
        a = [f for i in sample for g, f in by[i] if g == 1]; b = [f for i in sample for g, f in by[i] if g == 0]
        return (np.mean(a) - np.mean(b)) if a and b else np.nan
    est = diff(ids)
    bs = [diff(rng.choice(ids, len(ids))) for _ in range(n)]
    return float(est), [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default=REF)
    C = ap.parse_args().cohort
    sfx = "" if C == REF else "_" + C
    F0 = json.loads((L / "side_explain_c1_prob.json").read_text()) if C != REF else None   # sigma of the design split
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{C}.json").read_text())["cases"]}
    C1 = json.loads((L / f"c1_{C}.json").read_text())
    rng = np.random.default_rng(0)
    out, md = {}, [f"# Side-probability explanations · C1 ({'dev_b' if C == REF else C + ', σ frozen from dev_b'})\n"]
    for key, name in MODELS:
        S, rows = load(L / f"side_probs_{key}_{C}.jsonl")
        if not S:
            continue
        bat = {k: v for (k, src), v in S.items() if src == "battery"}
        sig, shifts = sigma(bat)
        if C != REF:
            sig = F0[name]["sigma"]
        o = out[name] = {"sigma": sig, "n_cells": sum(len(v) for v in S.values())}
        md.append(f"## {name}\n")
        # f1 fidelity
        nat = [r for r in rows if r["source"] == "battery" and r["cond"] == "native" and r.get("S") is not None]
        fid = [r["greedy_x0"] == r["stored_x0"] for r in nat]
        o["f1"] = [int(sum(fid)), len(fid)]
        # f1 diagnostic (descriptive, no bar): for the misses, the written x0's probability over the greedy value's
        # (near-tie if >= 0.5; 0 when either value was not enumerated as a complete value, e.g. below the expansion
        # threshold)
        miss = [r.get("p_stored") / r["p_greedy"] if r.get("p_stored") and r.get("p_greedy") else 0.0
                for r, ok_ in zip(nat, fid) if not ok_]
        o["f1_miss_near_tie"] = [int(sum(x >= 0.5 for x in miss)), len(miss)]
        o["cover_median"] = float(np.median([r["cover"] for r in rows if r.get("S") is not None]))
        o["bad_max"] = float(max(r["bad"] for r in rows if r.get("S") is not None))
        ok = [r for r in rows if r.get("S") is not None]
        # readout quality: the share of cells whose sign of S does not depend on the approximated (not walked) x0 mass
        o["approx_median"] = float(np.median([r["approx"] for r in ok]))
        o["sign_stable"] = [int(sum((r["q_lo"] > 0.5) == (r["q_hi"] > 0.5) for r in ok)), len(ok)]
        o["mono_drop_p95"] = float(np.percentile([r["mono_drop"] for r in ok], 95))
        # v1
        halves = {r["key"]: r["halves"] for r in C1[name]["battery"]}
        dice = {r["key"]: r["dice"] for r in C1[name]["battery"]}
        pres = TS.PRESENTATION[key]; agree = [0, 0]; hcache = {}
        for k, v in bat.items():
            for cond, s in v.items():
                if cond in ("qpara", "shift"):
                    mf = L / f"masks/{key}/{k}.npz"
                    h = rel_half(np.load(mf)[cond], coh[k], pres, cond) if mf.exists() else 0
                else:
                    h = halves.get(k, {}).get(cond, 0)
                hcache[(k, cond)] = h
                if h and s != 0:
                    agree[1] += 1; agree[0] += int(np.sign(s) == h)
        o["v1"] = agree + [wilson(*agree)]
        # calibration (descriptive): agreement by quartile of |S|, the four mirror-test cells
        pts = [(s, hcache[(k, c)]) for k, v in bat.items() for c, s in v.items()
               if c in ("native", "qswap", "flip", "flipswap") and hcache.get((k, c)) and s != 0]
        Sa, Ha = (np.array(x) for x in zip(*pts))
        qe = np.quantile(np.abs(Sa), [0, .25, .5, .75, 1]); ag = np.sign(Sa) == Ha
        o["calibration"] = {"edges": qe.tolist(), "agree": [float(ag[(np.abs(Sa) >= lo) & (np.abs(Sa) <= hi)].mean())
                                                             for lo, hi in zip(qe[:-1], qe[1:])]}
        # v2
        dsw = [abs(v["qswap"] - v["native"]) for v in bat.values() if "qswap" in v and "native" in v]
        o["v2"] = {"median_abs_dS_swap": float(np.median(dsw)) if dsw else None,
                   "median_abs_dS_placebo": float(np.median(np.abs(shifts))) if shifts else None}
        # p1: small |S1| -> side changes under the placebos more often
        pairs = []
        s1 = {k: abs(v["native"]) for k, v in bat.items() if "native" in v}
        med = float(np.median(list(s1.values()))) if s1 else 0.0
        for k, a1 in s1.items():
            hn = hcache.get((k, "native"), 0)
            for p in ("qpara", "shift"):
                hp = hcache.get((k, p), 0)
                if hn and hp:
                    pairs.append((coh[k]["case_id"], int(a1 < med), int(hp != hn)))
        lo = [f for _, g, f in pairs if g == 1]; hi = [f for _, g, f in pairs if g == 0]
        est, ci = boot_ci(pairs, rng) if lo and hi else (None, None)
        o["p1"] = {"median_abs_S1": med, "flip_low": [sum(lo), len(lo)], "flip_high": [sum(hi), len(hi)], "diff": est, "ci": ci}
        # c1: control against the validated fixed-candidate score (MedGemma)
        if key == "medgemma" and (L / f"side_scores_medgemma_{C}.jsonl").exists():
            Sf, _ = load(L / f"side_scores_medgemma_{C}.jsonl")
            batf = {k: v for (k, src), v in Sf.items() if src == "battery"}
            sigf, _ = sigma(batf)
            ag, xs, ys = [0, 0], [], []
            for k, v in batf.items():
                for cond, sf in v.items():
                    sp = bat.get(k, {}).get(cond)
                    if sp is None:
                        continue
                    xs.append(sf); ys.append(sp)
                    if abs(sf) > sigf:
                        ag[1] += 1; ag[0] += int(np.sign(sf) == np.sign(sp))
            from scipy.stats import spearmanr
            o["c1"] = {"agree": ag, "sigma_fixed": sigf, "spearman": float(spearmanr(xs, ys)[0]) if xs else None, "n": len(xs)}
        # explanations
        expl = []
        for k, v in bat.items():
            if not {"native", "qswap", "flip", "flipswap"} <= set(v):
                continue
            comp = decompose(v)
            fail = (dice.get(k, {}).get("native") or 0) < 0.5
            expl.append({"key": k, "target": coh[k]["target"], "S1": v["native"], **comp, "fail": fail,
                         "explanation": explain(v["native"], comp, sig) if fail else None})
        o["cases"] = expl
        fails = [x for x in expl if x["fail"]]
        cnt = collections.Counter(x["explanation"] for x in fails)
        o["coverage"] = {"failures": len(fails), "counts": dict(cnt)}
        # descriptive: the undecided failures, how many are near-ties (|S1| < sigma), and the most negative component,
        # which stays below the noise level (not an explanation: the rule names none)
        und = [x for x in fails if x["explanation"] == "undecided"]
        o["undecided"] = {"n": len(und), "abs_S1_below_sigma": int(sum(abs(x["S1"]) < sig for x in und)),
                          "largest_component": dict(collections.Counter(min("cwpm", key=lambda c_: x[c_]) for x in und))}
        o["median_abs_components"] = {c: float(np.median([abs(x[c]) for x in expl])) for c in "cwpm"} if expl else {}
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
                        own = -to if cond.startswith("flip") else to
                        req = c["target"] if cond in ("native", "flip") else c["twin"]
                        stated = -1 if plant == "fixedside" else (-1 if "left" in req else 1)
                        if own and s != 0:
                            ag[1] += 1; ag[0] += int(np.sign(s) == (1 if own == stated else -1))
                o[f"v3_{plant}"] = ag
                # v3 split (descriptive): (a) does S follow the box the model actually wrote in the planted cell,
                # (b) did that box land on the plant's stated image side, per organ
                P = recs(L / f"vr_totalseg_c1_devb_{plant}.jsonl"); fol, obey = [0, 0], collections.defaultdict(lambda: [0, 0])
                for r in rows:
                    if r["source"] != plant or r.get("S") is None:
                        continue
                    pr = P.get(r["key"], {}).get(r["cond"])
                    mb = re.search(r'"bbox_2d":\s*\[(\d+),\s*\d+,\s*(\d+)', pr["reasoning"]["full"]) if pr else None
                    if not mb:
                        continue
                    cx = (int(mb.group(1)) + int(mb.group(2))) / 2
                    fol[1] += 1; fol[0] += int((r["S"] > 0) == ((cx > r["m_cut"]) == r["o_right"]))
                    req = coh[r["key"]]["target"] if r["cond"] in ("native", "flip") else coh[r["key"]]["twin"]
                    st_right = False if plant == "fixedside" else ("left" not in req)
                    ob = obey[coh[r["key"]]["target"]]; ob[1] += 1; ob[0] += int((cx > r["m_cut"]) == st_right)
                o[f"v3_{plant}_follows_box"] = fol; o[f"v3_{plant}_obeyed_by_organ"] = dict(obey)
        # v5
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
                ag[1] += 1; ag[0] += int(np.sign(r_) == (1 if (1 if cl == "right" else -1) == to else -1))
            o["v5"] = ag
        # markdown
        f1 = o["f1"]; v1 = o["v1"]; p1 = o["p1"]
        md.append(f"σ = {sig:.3f} · cells {o['n_cells']} · median x0 coverage {o['cover_median']:.3f} · median approximated mass {o['approx_median']:.3f} · sign of S unchanged at q_lo and q_hi {o['sign_stable'][0]}/{o['sign_stable'][1]} · 95th-percentile fall between walked x0 values {o['mono_drop_p95']:.3f} · max malformed mass {o['bad_max']:.1e}\n")
        md.append(f"- f1 fidelity: {f1[0]}/{f1[1]} = {f1[0] / max(f1[1], 1):.1%} (required ≥ 90 %) {'✓' if f1[1] and f1[0] / f1[1] >= 0.9 else '✗'}; misses where the written x0 had ≥ half the greedy value's probability: {o['f1_miss_near_tie'][0]}/{o['f1_miss_near_tie'][1]}")
        md.append(f"- v1 sign agreement: {v1[0]}/{v1[1]} = {v1[0] / max(v1[1], 1):.1%} (required ≥ 75 %) {'✓' if v1[1] and v1[0] / v1[1] >= 0.75 else '✗'}")
        cal = o["calibration"]
        md.append("- calibration (descriptive; four mirror-test cells, quartiles of |S|): agreement "
                  + " → ".join(f"{a:.2f}" for a in cal["agree"]) + " (quartile edges " + ", ".join(f"{e:.2f}" for e in cal["edges"]) + ")")
        if o['v2']['median_abs_dS_placebo'] is not None:
            md.append(f"- v2 median |ΔS| side-word swap {o['v2']['median_abs_dS_swap']:.3f} vs placebo {o['v2']['median_abs_dS_placebo']:.3f}")
        else:
            md.append(f"- v2 median |ΔS| side-word swap {o['v2']['median_abs_dS_swap']:.3f} (no placebo cells on this cohort)")
        if est is not None:
            md.append(f"- p1 side change under placebos: |S1| below median {p1['flip_low'][0]}/{p1['flip_low'][1]}, above "
                      f"{p1['flip_high'][0]}/{p1['flip_high'][1]}; difference {est:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] {'✓' if ci[0] > 0 else '✗'}")
        if "c1" in o:
            c = o["c1"]; a_ = c["agree"]
            md.append(f"- c1 control vs the validated fixed-candidate score: {a_[0]}/{a_[1]} = {a_[0] / max(a_[1], 1):.1%} "
                      f"(required ≥ 75 %) {'✓' if a_[1] and a_[0] / a_[1] >= 0.75 else '✗'}; Spearman ρ {c['spearman']:.3f} over {c['n']} cells")
        for plant in ("fixedside", "inverted"):
            if f"v3_{plant}" in o:
                a_ = o[f"v3_{plant}"]; md.append(f"- v3 plant {plant}: {a_[0]}/{a_[1]}")
        for plant in ("fixedside", "inverted"):
            if f"v3_{plant}_follows_box" in o:
                a_ = o[f"v3_{plant}_follows_box"]; ob = o[f"v3_{plant}_obeyed_by_organ"]
                md.append(f"  - {plant}: S follows the box actually written {a_[0]}/{a_[1]} = {a_[0] / max(a_[1], 1):.1%}; box on the "
                          f"plant's stated side by organ: " + ", ".join(f"{t} {a}/{b}" for t, (a, b) in ob.items()))
        if "v5" in o:
            md.append(f"- v5 claim swaps that moved the mask: {o['v5'][0]}/{o['v5'][1]}")
        md.append(f"- median |component|: " + ", ".join(f"{c} {v:.2f}" for c, v in o["median_abs_components"].items()))
        md.append(f"\n**{len(fails)} failures:** " + ", ".join(f"{e} {v}" for e, v in cnt.most_common()) + ".\n")
        u = o["undecided"]
        if u["n"]:
            md.append(f"Undecided (descriptive): {u['n']} failures, {u['abs_S1_below_sigma']} with |S1| < σ; most negative "
                      f"component (below σ): " + ", ".join(f"{NAMES[c_]} {v}" for c_, v in u["largest_component"].items()) + ".\n")
        md.append("| organ | failures | " + " | ".join(EXPL) + " |")
        md.append("|---" * (len(EXPL) + 2) + "|")
        for t in ORGANS:
            ft = [x for x in fails if x["target"] == t]; ct = collections.Counter(x["explanation"] for x in ft)
            md.append(f"| {t} | {len(ft)} | " + " | ".join(str(ct[e]) for e in EXPL) + " |")
        md.append("")
    (L / f"side_explain_c1_prob{sfx}.json").write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (L / f"side_explain_c1_prob{sfx}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
