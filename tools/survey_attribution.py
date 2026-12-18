#!/usr/bin/env python3
"""Stage attribution on the development survey with the early, oracle-based rule (`tracefix/attribution.py`), and the
rationale-to-action coupling, which tells whether a repair at the reasoning stage could change the mask at all.
Development data, descriptive.

Coupling: on failing cases, how often the oracle rationale (which names the target and its image side) changes what
the mask landed on (the outcome of `survey_identity.py`), and the mean Dice it adds. A model whose action ignores
its rationale cannot be repaired at the reasoning stage, whatever its rationale says.
The rule's reasoning threshold (`delta_sham` in the output) is the 95th percentile of the Dice change when the model's
own rationale is fed back to it. `planted_score.py` reads this file.
Inputs: the survey records, results/survey/{identity,claims}_<cohort>.json (run survey_identity.py and
survey_claims.py first) and, where present, results/survey/perception_<model>_<cohort>.json (perception_probe.py;
read = pointing) and results/planted/validation.json (planted_score.py: the read rule and rule variant chosen on the
design split).
Usage: survey_attribution.py [--cohort totalseg_dev]  ->  results/survey/attribution_<cohort>.{json,md}
"""
import argparse, collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix import records as REC
from tracefix.attribution import attribute, FAIL

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
RATIONALE = {"vr", "medreasoner"}
STAGES = ("perception", "reasoning", "localisation:miss", "localisation:extent", "mask", "unattributed")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="totalseg_dev"); a = ap.parse_args()
    ident = json.loads((P3 / f"results/survey/identity_{a.cohort}.json").read_text())
    claims = json.loads((P3 / f"results/survey/claims_{a.cohort}.json").read_text())
    # the read rule and rule variant chosen on the design split (planted_score.py); before that, pointing and plain v2
    vp = P3 / "results/planted/validation.json"
    val = json.loads(vp.read_text()) if vp.exists() else {}
    pooled = val.get("_pooled_macro_accuracy", {})
    iv = bool(pooled) and pooled["v2-interventional"] >= pooled["v2"]           # ties go to interventional
    rule_of = {n: d["chosen_rule"] for n, d in val.items() if isinstance(d, dict) and "chosen_rule" in d}
    out, md = {}, [f"# Survey stage attribution {'v2-interventional' if iv else 'v2'} · {a.cohort} (development, descriptive)\n",
                   "Rule: `tracefix/attribution.py`" + (" (interventional variant, chosen on dev_b planted data)" if iv else "") +
                   ". Perception = the read test, with each model's read rule chosen on dev_b (pointing where none was chosen); "
                   "for a model without it, *localisation: miss* reads \"perception or localisation\". Failing cases only "
                   "(native Dice < 0.5).\n",
                   "| model | form | fails | perception | reasoning | localisation: miss | localisation: extent | mask | unattributed | inconsistent |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
    coup, reads = [], []
    for key, name in MODELS:
        p = P3 / f"results/survey/{key}_{a.cohort}.jsonl"
        if not p.exists() or name not in ident:
            continue
        by = collections.defaultdict(dict)
        for r in REC.read(p):
            by[r["case"]["key"]][r["condition"]] = r
        own = [abs(v["swap:reasoning:own"]["mask"]["dice"] - v["native"]["mask"]["dice"]) for v in by.values() if "swap:reasoning:own" in v]
        delta = float(np.percentile(own, 95)) if own and key in RATIONALE else 0.0
        idr = {r["key"]: r for r in ident[name]}
        clr = {r["key"]: r for r in claims.get(name, [])}
        pp = P3 / f"results/survey/perception_{key}_{a.cohort}.json"
        per = json.loads(pp.read_text())["cases"] if pp.exists() else {}
        rows = []
        for k, v in by.items():
            if k not in idr:
                continue
            c, i = clr.get(k, {}), idr[k]
            s, inc = attribute(v["native"]["mask"]["dice"], v["swap:localisation:gt_box"]["mask"]["dice"],
                               v.get("swap:reasoning:oracle", {}).get("mask", {}).get("dice"), delta,
                               c.get("verdict") if key in RATIONALE else None, c.get("claim"),
                               i["native"].get("side"), i["native"]["outcome"].split(":")[0],
                               per[k][rule_of.get(name, "pointing")] if k in per else None, iv)
            rows.append({"key": k, "form": v["native"]["case"]["form"], "target": v["native"]["case"]["target"],
                         "stage": s, "inconsistent": inc, "read": per.get(k, {}).get(rule_of.get(name, "pointing")),
                         "read_auroc": per.get(k, {}).get("auroc"), "dice": v["native"]["mask"]["dice"]})
        out[name] = {"delta_sham": round(delta, 3), "read_rule": rule_of.get(name, "pointing"), "interventional": iv, "cases": rows}
        if per:
            def rate(sel):
                rs = [r for r in rows if sel(r)]
                au = [r["read_auroc"] for r in rs if r["read_auroc"] is not None]
                return f"{np.mean([r['read'] for r in rs]):.2f} / {np.median(au):.3f} (n={len(rs)})" if rs else "–"
            reads.append(f"| {name} | {rate(lambda r: r['dice'] >= FAIL)} | {rate(lambda r: r['dice'] < FAIL)} | "
                         f"{rate(lambda r: True)} |")
        for form in ("explicit", "implicit", "all"):
            fs = [r for r in rows if r["stage"] and (form == "all" or r["form"] == form)]
            n = collections.Counter(r["stage"] for r in fs)
            md.append(f"| {name if form == 'explicit' else ''} | {form} | {len(fs)} | " + " | ".join(str(n[s]) for s in STAGES) +
                      f" | {sum(r['inconsistent'] for r in fs)} |")
        if "swap:reasoning:oracle" in next(iter(by.values())):
            fails = [k for k, v in by.items() if k in idr and v["native"]["mask"]["dice"] < FAIL]
            moved = sum(idr[k]["native"]["outcome"].split(":")[0] != idr[k]["swap:reasoning:oracle"]["outcome"].split(":")[0] for k in fails)
            gain = np.mean([by[k]["swap:reasoning:oracle"]["mask"]["dice"] - by[k]["native"]["mask"]["dice"] for k in fails])
            fixed = sum(by[k]["swap:reasoning:oracle"]["mask"]["dice"] >= FAIL for k in fails)
            coup.append(f"| {name} | {len(fails)} | {moved} ({moved / len(fails):.0%}) | {gain:+.3f} | {fixed} | {delta:.3f} |")
    if reads:
        md += ["\n## Perception read (pointing rate / median case AUROC)\n",
               "| model | succeeded (Dice ≥ 0.5) | failed | all |", "|---|---|---|---|"] + reads
    md += ["\n## Rationale → action coupling (failing cases, oracle rationale)\n",
           "| model | fails | mask outcome changed | mean Dice change | fixed (Dice ≥ 0.5) | δ_sham |", "|---|---|---|---|---|---|"] + coup
    (P3 / f"results/survey/attribution_{a.cohort}.json").write_text(json.dumps(out))
    (P3 / f"results/survey/attribution_{a.cohort}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
