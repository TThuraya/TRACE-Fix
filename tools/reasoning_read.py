#!/usr/bin/env python3
"""Reasoning check, read-out: the pointing meter's diagnosis of every native failure, and its validation checks.

Per model (VisionReasoner, MedReasoner): the verdict of `diagnose` for every metered native failure (Dice < 0.5), by
organ and crossed with the side readout's explanation of the same case, and a descriptive summary of how much the
reasoning moves S over all metered native cells. Validation checks (labels of the output, required pass rate):
  m1   sign(S_K) equals the sign of the stored side readout S_1 of the same native cell, >= 90 %
  m1b  k = 0 fidelity: the box written after an empty rationale lies on the side that sign(S_0) predicts, >= 90 %;
       also reported: the failures read "decided before the reasoning" whose empty-rationale box is on the twin's side
  m2   planted sentence recovered: an effective plant is diagnosed reasoning-caused at the planted sentence with the
       planted claim type (wrong side -> R2, wrong organ -> R1), >= 75 % of effective plants, tested only with >= 15
       effective plants per model (else underpowered); scan-bootstrap 95 % CI; baseline: the claim checker alone (the
       first sentence with a wrong claim)
  m3   the planted sentence's move toward the twin (-dS at the planted sentence), effective vs non-effective plants:
       medians and AUC with a scan-bootstrap CI (supporting, no bar)
  m4   edits of the model's own rationale (`claimswap`, `sideswap`): how often the box changes side, split by whether
       some sentence moved S by more than sigma (descriptive)
  r1   the placebo-controlled planted check (fresh plants, run for VisionReasoner): m2 with the same bar (by kind and,
       post-hoc, for a plant at sentence 1 vs later) and m3 on its effective plants; the plants of the first check
       under the neutral placebo sentence (descriptive)
Reads results/reasoning/{meter,plants,empty,plants_r1,meter_r1}_<model>.jsonl; from results/laterality/: the side
readouts side_probs_<model>_<cohort>.jsonl, the own-rationale edits <model>_redit_<cohort>.jsonl, and sigma (design
split) with the per-case explanations from side_explain_c1_prob.json. -> results/reasoning/reasoning_c1.{json,md}
--cohort C: sigma stays the value of the design split; the per-case explanations, meter, side readouts and plants are
C's (suffix _C); --hosts adds the r1 plants of extra host cohorts (for the validation split: `totalseg_c1_deva2`, a
second cohort by the same case rule, used only as hosts of planted sentences).
-> results/reasoning/reasoning_c1_C.{json,md}
"""
import argparse
import collections, json, pathlib, re, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.issues.reasoning import diagnose, first_wrong

L, R = P3 / "results/laterality", P3 / "results/reasoning"
REF = "totalseg_c1_devb"
MODELS = (("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
BOX = re.compile(r'"bbox(?:_2d)?"\s*:\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*\d+(?:\.\d+)?\s*,\s*(\d+(?:\.\d+)?)')
VERDICTS = ("reasoning-caused", "decided before the reasoning", "drifted", "side correct")
ORGANS = ("kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right", "liver", "spleen")


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def boot_rate(pairs, rng, n=2000):
    by = collections.defaultdict(list)
    for cid, ok in pairs:
        by[cid].append(ok)
    ids = sorted(by)
    if not ids:
        return [None, None]
    bs = [np.mean([x for i in rng.choice(ids, len(ids)) for x in by[i]]) for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def auc(pos, neg):
    if not pos or not neg:
        return None
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default=REF); ap.add_argument("--hosts", default="")
    a_ = ap.parse_args()
    C, sfx = a_.cohort, ("" if a_.cohort == REF else "_" + a_.cohort)
    hosts = [h for h in a_.hosts.split(",") if h]
    rng = np.random.default_rng(0)
    E0 = json.loads((L / "side_explain_c1_prob.json").read_text())          # σ of the design split
    E = json.loads((L / f"side_explain_c1_prob{sfx}.json").read_text())     # this cohort's per-case explanations
    out, md = {}, [f"# Reasoning stage · pointing meter and decisive-step diagnosis (C1 {'dev_b' if C == REF else C})\n"]
    for key, name in MODELS:
        M = rows(R / f"meter_{key}{sfx}.jsonl")
        if not M:
            continue
        sig = E0[name]["sigma"]
        lat = {c["key"]: c for c in E[name]["cases"]}
        stored = {}
        for l in (L / f"side_probs_{key}_{C}.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["source"] == "battery" and r["cond"] == "native" and r.get("S") is not None:
                stored[r["key"]] = r["S"]
        o = out[name] = {"sigma": sig}
        md.append(f"## {name} (σ = {sig:.3f})\n")
        nat = [r for r in M if r["source"] == "native" and r.get("S") and None not in r["S"]]
        # m1
        m1 = [int(np.sign(r["S"][-1]) == np.sign(stored[r["key"]])) for r in nat if r["key"] in stored]
        o["m1"] = [sum(m1), len(m1)]
        md.append(f"- m1 meter end point = frozen readout (sign): {sum(m1)}/{len(m1)} = {sum(m1) / max(len(m1), 1):.1%} "
                  f"(required ≥ 90 %) {'✓' if m1 and sum(m1) / len(m1) >= 0.9 else '✗'}")
        # reasoning use over all metered native cells (descriptive)
        Rm = [r["S"][-1] - r["S"][0] for r in nat]
        flips = sum(np.sign(r["S"][0]) != np.sign(r["S"][-1]) for r in nat)
        big = sum(max(abs(r["S"][k] - r["S"][k - 1]) for k in range(1, len(r["S"]))) > sig for r in nat if len(r["S"]) > 1)
        o["use"] = {"n": len(nat), "median_abs_R": float(np.median(np.abs(Rm))), "side_flipped_by_reasoning": int(flips),
                    "any_step_above_sigma": int(big), "median_K": float(np.median([len(r["S"]) - 1 for r in nat]))}
        md.append(f"- reasoning use, {len(nat)} native cells: median |S_K − S_0| {o['use']['median_abs_R']:.2f}; side changed "
                  f"between no reasoning and full reasoning in {flips}; some sentence moved S by more than σ in {big}; "
                  f"median sentences {o['use']['median_K']:.0f}")
        # diagnosis of the failures
        fails = [r for r in nat if (r.get("dice") or 0) < 0.5]
        cnt, byorg, cross, claimk = collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
        cases = []
        for r in fails:
            d = diagnose(r["S"], r["claims"], sig)
            cnt[d["verdict"]] += 1; byorg[r["target"]][d["verdict"]] += 1
            if d["verdict"] == "reasoning-caused":
                claimk[d["claim"]] += 1
            lx = (lat.get(r["key"]) or {}).get("explanation")
            cross[(lx, d["verdict"])] += 1
            cases.append({"key": r["key"], "target": r["target"], "dice": r["dice"], "S": r["S"], "laterality": lx, **d})
        o["failures"] = {"n": len(fails), "verdicts": dict(cnt), "claims": dict(claimk),
                         "by_organ": {t: dict(byorg[t]) for t in ORGANS}, "cross": {f"{a} | {b}": v for (a, b), v in cross.items()}}
        o["cases"] = cases
        md.append(f"\n**{len(fails)} failures:** " + ", ".join(f"{v} {cnt[v]}" for v in VERDICTS if cnt[v])
                  + (f"; reasoning-caused by claim: {dict(claimk)}" if claimk else "") + "\n")
        md.append("| organ | " + " | ".join(VERDICTS) + " |")
        md.append("|---|" + "---|" * len(VERDICTS))
        for t in ORGANS:
            md.append(f"| {t} | " + " | ".join(str(byorg[t][v]) for v in VERDICTS) + " |")
        md.append("\nFrozen laterality explanation × reasoning verdict (failures):\n")
        md.append("| laterality explanation | " + " | ".join(VERDICTS) + " |")
        md.append("|---|" + "---|" * len(VERDICTS))
        for lx in sorted({a for a, _ in cross}, key=str):
            md.append(f"| {lx} | " + " | ".join(str(cross[(lx, v)]) for v in VERDICTS) + " |")
        # m2, m3: plants
        P = {p["plant_id"]: p for p in rows(R / f"plants_{key}{sfx}.jsonl")}
        pm = [r for r in M if r["source"] == "plant" and r.get("S") and None not in r["S"]]
        eff = [r for r in pm if r["effective"]]
        want = {"side": "R2 wrong side", "organ": "R1 wrong organ"}
        rec, base, okmap = [], [], {}
        for r in eff:
            d = diagnose(r["S"], r["claims"], sig)
            ok = d["verdict"] == "reasoning-caused" and d.get("step") == r["plant_step"] and d.get("claim") == want[r["kind"]]
            rec.append((r["case_id"], int(ok))); base.append(int(first_wrong(r["claims"]) == r["plant_step"]))
            okmap[r["plant_id"]] = (r["kind"], int(ok))
        n_eff_all = sum(p["effective"] for p in P.values())
        o["plants"] = {"generated": len(P), "effective": n_eff_all,
                       "effective_by_kind": dict(collections.Counter(p["kind"] for p in P.values() if p["effective"])),
                       "readable": sum(p["planted_side"] is not None for p in P.values())}
        ok_n = sum(x for _, x in rec)
        o["m2"] = {"n": len(rec), "recovered": ok_n, "ci": boot_rate(rec, rng), "baseline": sum(base)}
        gate = ("✓" if ok_n / len(rec) >= 0.75 else "✗") if len(rec) >= 15 else "underpowered (< 15 effective)"
        md.append(f"\n- plants: {len(P)} generated, {n_eff_all} took effect ({o['plants']['effective_by_kind']}), "
                  f"{o['plants']['readable']} with a readable box")
        if rec:
            md.append(f"- m2 planted step recovered: {ok_n}/{len(rec)} = {ok_n / len(rec):.0%} "
                      f"[{o['m2']['ci'][0]:.2f}, {o['m2']['ci'][1]:.2f}] (required ≥ 75 %) {gate}; claim checker alone "
                      f"{sum(base)}/{len(base)} = {sum(base) / len(base):.0%}")
        mv = lambda r: -(r["S"][r["plant_step"]] - r["S"][r["plant_step"] - 1])
        pos = [mv(r) for r in pm if r["effective"]]; neg = [mv(r) for r in pm if not r["effective"]]
        a = auc(pos, neg)
        bs = []
        ids = sorted({r["case_id"] for r in pm})
        byc = collections.defaultdict(list)
        for r in pm:
            byc[r["case_id"]].append(r)
        for _ in range(1000):
            s = [x for i in rng.choice(ids, len(ids)) for x in byc[i]]
            v = auc([mv(r) for r in s if r["effective"]], [mv(r) for r in s if not r["effective"]])
            if v is not None:
                bs.append(v)
        o["m3"] = {"auc": a, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None,
                   "median_move_effective": float(np.median(pos)) if pos else None,
                   "median_move_not": float(np.median(neg)) if neg else None}
        if a is not None:
            md.append(f"- m3 move toward the twin at the planted sentence: effective median {o['m3']['median_move_effective']:.2f} "
                      f"vs not {o['m3']['median_move_not']:.2f}; AUC {a:.2f} [{o['m3']['ci'][0]:.2f}, {o['m3']['ci'][1]:.2f}]")
        # m4: edits of the own rationale, by whether some sentence moved S by more than σ (descriptive)
        geo = {r["key"]: r for r in nat}
        m4 = collections.defaultdict(lambda: [0, 0])
        for l in (L / f"{key}_redit_{C}.jsonl").read_text().splitlines() if (L / f"{key}_redit_{C}.jsonl").exists() else []:
            e = json.loads(l); k = e["case"]["key"]; g = geo.get(k)
            if not g or e["condition"] not in ("claimswap", "sideswap"):
                continue
            m = BOX.search((e.get("reasoning") or {}).get("full") or "")
            if not m or g.get("box_side") is None:
                continue
            side = 1 if ((float(m.group(1)) + float(m.group(2))) / 2 > g["m_cut"]) == g["o_right"] else -1
            used = "reasoning moved S > σ" if max(abs(g["S"][j] - g["S"][j - 1]) for j in range(1, len(g["S"]))) > sig \
                else "no sentence moved S > σ"
            c = m4[f"{e['condition']} | {used}"]; c[1] += 1; c[0] += int(side != g["box_side"])
        o["m4"] = dict(m4)
        if m4:
            md.append("- m4 own-rationale edits (side follow-up): box changed side / edited cells: "
                      + "; ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(m4.items())))
        # m1b: the answer after an empty rationale vs sign(S_0)
        Em = rows(R / f"empty_{key}{sfx}.jsonl")
        if Em:
            ok = [(e["case_id"], int((e["S0"] > 0) == (e["empty_side"] == 1))) for e in Em if e["empty_side"] is not None]
            dec = {c["key"] for c in cases if c["verdict"] == "decided before the reasoning"}
            dk = [e for e in Em if e["key"] in dec and e["empty_side"] is not None]
            na = sum(x for _, x in ok)
            o["m1b"] = {"n": len(ok), "agree": na, "ci": boot_rate(ok, rng), "no_box": sum(e["empty_side"] is None for e in Em),
                        "decided_before_twin": [sum(e["empty_side"] == -1 for e in dk), len(dk)]}
            md.append(f"- m1b empty rationale: box on the side sign(S_0) predicts {na}/{len(ok)} = "
                      f"{na / max(len(ok), 1):.1%} [{o['m1b']['ci'][0]:.2f}, {o['m1b']['ci'][1]:.2f}] (required ≥ 90 %) "
                      f"{'✓' if ok and na / len(ok) >= 0.9 else '✗'}; no readable box {o['m1b']['no_box']}; failures "
                      f"'decided before the reasoning' whose empty-rationale box is on the twin's side "
                      f"{o['m1b']['decided_before_twin'][0]}/{o['m1b']['decided_before_twin'][1]}")
        # r1: m2 on placebo-controlled fresh plants; the plants of the first check under the placebo
        P1 = rows(R / f"plants_r1_{key}{sfx}.jsonl") + [p for h in hosts for p in rows(R / f"plants_r1_{key}_{h}.jsonl")]
        if P1:
            oldp = {p["plant_id"][4:]: p for p in P1 if p["source"] == "old"}
            kept = {pid: v for pid, v in okmap.items() if pid in oldp and oldp[pid]["placebo_side"] == 1}
            o["r1_old"] = {"n": len(oldp), "placebo_target": sum(p["placebo_side"] == 1 for p in oldp.values()),
                           "placebo_twin": sum(p["placebo_side"] == -1 for p in oldp.values()),
                           "placebo_no_box": sum(p["placebo_side"] is None for p in oldp.values()),
                           "recovered_among_kept": [sum(v for _, v in kept.values()), len(kept)],
                           "kept_by_kind": dict(collections.Counter(k for k, _ in kept.values()))}
            ro = o["r1_old"]
            if oldp: md.append(f"- r1, plants under the placebo: neutral sentence kept the box on the target's side in "
                      f"{ro['placebo_target']}/{ro['n']} (twin {ro['placebo_twin']}, no box {ro['placebo_no_box']}); among those "
                      f"kept, step recovered {ro['recovered_among_kept'][0]}/{ro['recovered_among_kept'][1]} {ro['kept_by_kind']} (descriptive)")
            new_ = [p for p in P1 if p["source"] == "r1"]
            flips = [p for p in new_ if p["planted_side"] == -1]
            pm1 = [r for r in rows(R / f"meter_r1_{key}{sfx}.jsonl") + [x for h in hosts for x in rows(R / f"meter_r1_{key}_{h}.jsonl")]
                   if r.get("S") and None not in r["S"]]
            eff1 = [r for r in pm1 if r["effective"]]
            rec1, base1, byk = [], [], collections.defaultdict(lambda: [0, 0])
            bypos = {True: [0, 0], False: [0, 0]}                    # post-hoc, descriptive: sentence 1 vs later
            for r in eff1:
                d = diagnose(r["S"], r["claims"], sig)
                ok1 = d["verdict"] == "reasoning-caused" and d.get("step") == r["plant_step"] and d.get("claim") == want[r["kind"]]
                rec1.append((r["case_id"], int(ok1))); base1.append(int(first_wrong(r["claims"]) == r["plant_step"]))
                byk[r["kind"]][0] += int(ok1); byk[r["kind"]][1] += 1
                bypos[r["plant_step"] == 1][0] += int(ok1); bypos[r["plant_step"] == 1][1] += 1
            n1 = sum(x for _, x in rec1)
            pos1 = [mv(r) for r in pm1 if r["effective"]]; neg1 = [mv(r) for r in pm1 if not r["effective"]]
            o["r1"] = {"generated": len(new_), "to_twin": len(flips), "placebo_twin": sum(p["placebo_side"] == -1 for p in flips),
                       "placebo_no_box": sum(p["placebo_side"] is None for p in flips),
                       "effective": sum(p["effective"] for p in new_), "metered_effective": len(eff1),
                       "m2": {"recovered": n1, "n": len(rec1), "ci": boot_rate(rec1, rng), "by_kind": dict(byk),
                              "baseline": sum(base1), "posthoc_by_position": {"sentence 1": bypos[True], "later": bypos[False]}},
                       "m3": {"auc": auc(pos1, neg1), "median_move_effective": float(np.median(pos1)) if pos1 else None,
                              "median_move_not": float(np.median(neg1)) if neg1 else None}}
            g1 = ("✓" if rec1 and n1 / len(rec1) >= 0.75 else "✗") if len(rec1) >= 15 else "underpowered (< 15 effective)"
            md.append(f"- r1 fresh plants: {len(new_)} generated, {len(flips)} sent the box to the twin, of which the placebo "
                      f"did too in {o['r1']['placebo_twin']} (no box {o['r1']['placebo_no_box']}); took effect {o['r1']['effective']}")
            if rec1:
                md.append(f"- **m2 r1 planted step recovered: {n1}/{len(rec1)} = {n1 / len(rec1):.0%} "
                          f"[{o['r1']['m2']['ci'][0]:.2f}, {o['r1']['m2']['ci'][1]:.2f}] (required ≥ 75 %) {g1}**; by kind "
                          + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(byk.items()))
                          + f"; claim checker alone {sum(base1)}/{len(base1)}")
                md.append(f"- *post-hoc, descriptive*: recovered when planted as sentence 1 {bypos[True][0]}/{bypos[True][1]}, "
                          f"later {bypos[False][0]}/{bypos[False][1]}")
            if o["r1"]["m3"]["auc"] is not None:
                md.append(f"- m3 r1: move toward the twin at the planted sentence, effective median "
                          f"{o['r1']['m3']['median_move_effective']:.2f} vs not {o['r1']['m3']['median_move_not']:.2f}; "
                          f"AUC {o['r1']['m3']['auc']:.2f}")
        md.append("")
    (R / f"reasoning_c1{sfx}.json").write_text(json.dumps(out, indent=1))
    (R / f"reasoning_c1{sfx}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
