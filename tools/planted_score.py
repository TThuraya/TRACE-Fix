#!/usr/bin/env python3
"""Score the planted faults under the swap-based attribution rule: does it recover the planted stage?

The rule (`tracefix.attribution.attribute`) reads the oracle swaps (true box, oracle rationale). Per (host, fault) it
gets the same inputs as in the survey: native, oracle-rationale and true-box Dice; the image-side claim of the native
rationale; what the native mask landed on (label map); δ_sham, the replay noise measured on the development survey
cohort (`totalseg_dev`, validation-split scans; results/survey/attribution_totalseg_dev.json); and the perception read
(under F2 for the F2 fault, untouched otherwise). A fault is EFFECTIVE when the faulted native Dice < 0.5; accuracy is
scored on effective faults, with a host-level bootstrap interval. Two variants of the rule are scored, v2 and
v2-interventional (reasoning only when the oracle rationale repairs the output), by their macro accuracy over the
planted stages, per model and pooled.

The perception read rule is chosen here: for each candidate (pointing, top-3 pointing, the case AUROC against the
organ's 5th percentile), its true-positive rate on F2 and its false-alarm rate on the untouched eligible hosts; the
rule with the highest balanced accuracy is selected, and every accuracy is reported under it (and under each
candidate, for transparency).
Usage: planted_score.py  ->  results/planted/validation.{md,json}
"""
import collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix import records as REC
from tracefix.attribution import attribute, FAIL
from tracefix.data import totalseg as TS
from survey_claims import image_side_claim, true_side
from survey_identity import read as land

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
RATIONALE = {"vr", "medreasoner"}
EXPECT = {"F2": "perception", "F4": "reasoning", "F5-miss": "localisation:miss", "F5-extent": "localisation:extent", "F6": "mask"}
RULES = ("pointing", "top3", "auroc_rule")
OUT = P3 / "results/planted"


def boot(hits, groups, n=2000, seed=0):
    """Host-level percentile bootstrap of a mean of 0/1 hits; groups = host keys."""
    if not hits:
        return None
    by = collections.defaultdict(list)
    for h, g in zip(hits, groups):
        by[g].append(h)
    keys, rng = list(by), np.random.default_rng(seed)
    stats = [np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(n)]
    return [round(float(np.percentile(stats, 2.5)), 3), round(float(np.percentile(stats, 97.5)), 3)]


def out_rule(out, row):
    """The chosen read rule of the model a row belongs to."""
    return next(n["chosen_rule"] for n in out.values() if isinstance(n, dict) and row in n.get("rows", []))


def main():
    att = json.loads((P3 / "results/survey/attribution_totalseg_dev.json").read_text())
    out, md = {}, ["# Planted-fault validation (dev_b; development data)\n",
                   "Effective = the fault drove native Dice below 0.5. Accuracy = the attribution names the planted stage; stage family "
                   "= it names the planted stage's family (localisation: miss and extent are one family). Intervals: host-level "
                   "bootstrap, 95 %.\n"]
    for key, name in MODELS:
        p = OUT / f"{key}.jsonl"
        if not p.exists():
            continue
        delta = att[name]["delta_sham"] if key in RATIONALE else 0.0
        per = json.loads((OUT / f"perception_{key}.json").read_text())["cases"]
        by = collections.defaultdict(dict)
        for r in REC.read(p):
            by[r["case"]["key"]][r["condition"]] = r
        # read rules: true positives on F2, false alarms on untouched eligible hosts
        hosts = sorted({v["native"]["case"]["host_key"] for v in by.values()})
        rule_stats = {}
        for rule in RULES:
            fa = np.mean([not per[h]["untouched"][rule] for h in hosts])
            tp = np.mean([not per[h]["F2"][rule] for h in hosts])
            rule_stats[rule] = {"tpr_F2": round(float(tp), 3), "false_alarm_untouched": round(float(fa), 3),
                                "balanced_accuracy": round(float((tp + 1 - fa) / 2), 3)}
        chosen = max(RULES, key=lambda r: rule_stats[r]["balanced_accuracy"])
        rows = []
        for k, v in by.items():
            n = v["native"]; c = n["case"]
            rgb, gt = TS.render(c["case_id"], c["z"], c["target"])
            lab = TS.to_display(TS.volume(c["case_id"])[1][:, :, c["z"]])
            mk = np.load(OUT / f"masks/{key}/{k}.npz")["native"]
            ident = land(mk, lab, c["target"])
            ts = true_side(gt)
            cl = image_side_claim((n["reasoning"] or {}).get("text")) if key in RATIONALE else None
            verdict = None if key not in RATIONALE or ts is None else ("none" if cl is None else "mixed" if cl == "both" else "right" if cl == ts else "wrong")
            row = {"key": k, "host": c["host_key"], "fault": c["fault"], "target": c["target"], "dice": n["mask"]["dice"],
                   "effective": n["mask"]["dice"] < FAIL, "outcome": ident["outcome"], "claim": verdict}
            for rule in RULES:
                ok = per[c["host_key"]]["F2" if c["fault"] == "F2" else "untouched"][rule]
                for tag, iv in (("", False), ("_iv", True)):
                    row[f"stage{tag}_{rule}"] = attribute(n["mask"]["dice"], v["swap:localisation:gt_box"]["mask"]["dice"],
                                                          v.get("swap:reasoning:oracle", {}).get("mask", {}).get("dice"), delta,
                                                          verdict, cl if cl in ("left", "right") else None, ident.get("side"),
                                                          ident["outcome"].split(":")[0], ok, iv)[0]
            rows.append(row)
        out[name] = {"read_rules": rule_stats, "chosen_rule": chosen, "rows": rows}
        md.append(f"## {name} · {len(hosts)} hosts · read rule chosen: **{chosen}**\n")
        md.append("| read rule | true positives on F2 | false alarms, untouched hosts | balanced accuracy |\n|---|---|---|---|")
        md += [f"| {r} | {s['tpr_F2']} | {s['false_alarm_untouched']} | {s['balanced_accuracy']} |" for r, s in rule_stats.items()]
        md.append("\n| planted | run | effective | accuracy (chosen rule) | 95 % CI | stage family | attributed as | accuracy: pointing / top3 / auroc |")
        md.append("|---|---|---|---|---|---|---|---|")
        for f, exp in EXPECT.items():
            rs = [r for r in rows if r["fault"] == f]
            if not rs:
                continue
            ef = [r for r in rs if r["effective"]]
            hit = [r[f"stage_{chosen}"] == exp for r in ef]
            got = collections.Counter(r[f"stage_{chosen}"] for r in ef)
            alt = " / ".join(f"{np.mean([r[f'stage_{x}'] == exp for r in ef]):.2f}" if ef else "–" for x in RULES)
            fam = np.mean([(r[f"stage_{chosen}"] or "").split(":")[0] == exp.split(":")[0] for r in ef]) if ef else None
            md.append(f"| {f} → {exp} | {len(rs)} | {len(ef)} | {np.mean(hit):.2f} | {boot(hit, [r['host'] for r in ef])} | {fam:.2f} | "
                      f"{', '.join(f'{s} {n}' for s, n in got.most_common())} | {alt} |" if ef else
                      f"| {f} → {exp} | {len(rs)} | 0 | – | – | – | – | – |")
        for tag, lab in (("", "v2"), ("_iv", "v2-interventional")):
            acc = [np.mean([r[f"stage{tag}_{chosen}"] == EXPECT[f] for r in rows if r["fault"] == f and r["effective"]])
                   for f in EXPECT if any(r["fault"] == f and r["effective"] for r in rows)]
            md.append(f"Rule {lab}: macro accuracy over planted stages {np.mean(acc):.3f} (per stage: "
                      + ", ".join(f"{a:.2f}" for a in acc) + ").")
        md.append("")
    pooled = {}
    for tag, lab in (("", "v2"), ("_iv", "v2-interventional")):
        acc = []
        for f in EXPECT:
            ef = [r for n in out.values() for r in n["rows"] if r["fault"] == f and r["effective"]]
            if ef:
                acc.append(np.mean([r[f"stage{tag}_{out_rule(out, r)}"] == EXPECT[f] for r in ef]))
        pooled[lab] = float(np.mean(acc))
    md.append(f"**Pooled macro accuracy (all models, each model's chosen read rule):** v2 {pooled['v2']:.3f}, "
              f"v2-interventional {pooled['v2-interventional']:.3f}.")
    out["_pooled_macro_accuracy"] = pooled
    (OUT / "validation.json").write_text(json.dumps(out))
    (OUT / "validation.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
