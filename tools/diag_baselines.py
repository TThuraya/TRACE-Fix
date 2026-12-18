#!/usr/bin/env python3
"""The output-only rules against TRACE-Fix's diagnosis on the design split (development data, descriptive).

  natural   the failures of the evaluation cohort on the design split: TRACE-Fix's stage walk
            (results/stage/stage_c1.json) against the output-only rules, with reference masks (the output's half
            relative to the target and the geometry class of the localisation check) and without (the output's half
            relative to the side given by the convention, against the midline found without labels). Agreement at
            the stage level and at the issue-group level.
  planted   the planted faults (known stage): stage accuracy on effective faults of TRACE-Fix's stage rule
            (`tracefix.diagnose.stage_cause`; inputs results/planted/cause_<model>.jsonl from planted_cause.py) and of
            the output-only rules; the results of the swap-based attribution rule (`tracefix.attribution`;
            results/planted/validation.json from planted_score.py) are copied beside them. Family level
            (localisation: miss and extent are one family), macro over the planted stages, host-level bootstrap.
The LLM judge is scored by tools/llm_judge.py (whose read shows these results beside the judge's) and
tools/planted_compare.py.
Usage: diag_baselines.py  ->  results/stage/baselines_devb.{json,md}
"""
import collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix import diagnose as DG

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
EXPECT = {"F2": "perception", "F4": "reasoning", "F5-miss": "localisation", "F5-extent": "localisation", "F6": "mask"}
GROUP = {"wrong side": "wrong side", "wrong place": "wrong place", "wrong size": "wrong size",
         "prompt-limited (M1)": "mask", "decoder-limited (M2)": "mask", "needs a different box": "wrong place",
         "not encoded": "perception", "drifted": "reasoning", "decisive sentence": "reasoning"}
OUT = P3 / "results/stage"


def boot(hits, groups, n=2000, seed=0):
    if not hits:
        return None
    by = collections.defaultdict(list)
    for h, g in zip(hits, groups):
        by[g].append(h)
    keys, rng = list(by), np.random.default_rng(seed)
    st = [np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(n)]
    return [round(float(np.percentile(st, 2.5)), 3), round(float(np.percentile(st, 97.5)), 3)]


def natural():
    S = json.loads((OUT / "stage_c1.json").read_text())
    coh = {c["key"]: c for c in json.loads((P3 / "cohorts/totalseg_c1_devb.json").read_text())["cases"]}
    res = {}
    for key, nm in MODELS:
        pres = TS.PRESENTATION[key]
        rows = []
        for f in S[nm]["cases"]:
            c = coh[f["key"]]
            mk = np.load(P3 / f"results/laterality/masks/{key}/{f['key']}.npz")["native"]
            hu = TS.present_hu(c["case_id"], c["z"], pres)[0]
            m, _ = RP.image_midline(hu)
            hlf = RP.half_lf(mk, m) * RP.conv_sign(c["target"])
            lab, lf = DG.output_only(f["output_half"], f["box_class"], hlf)
            tf_stage, tf_group = f["stage"], GROUP.get(f["part"], f["part"])
            rows.append({"key": f["key"], "tf": [tf_stage, tf_group], "oo": list(lab), "oo_lf": list(lf)})
        n = len(rows)
        st = sum(r["tf"][0] == r["oo"][0] for r in rows)
        gr = sum(r["tf"][1] == r["oo"][1] for r in rows)
        ws_tf = [r for r in rows if r["tf"][1] == "wrong side"]
        lf_hit = sum(r["oo_lf"][1] == "wrong side" for r in ws_tf)
        lf_calls = sum(r["oo_lf"][1] == "wrong side" for r in rows)
        conf = collections.Counter((r["tf"][1], r["oo"][1]) for r in rows)
        res[nm] = {"failures": n, "stage_agree": st, "group_agree": gr, "tf_wrong_side": len(ws_tf),
                   "lf_wrong_side_calls": lf_calls, "lf_finds_tf_wrong_side": lf_hit,
                   "lf_no_call": sum(r["oo_lf"][1] == "no call" for r in rows),
                   "confusion": {f"{a} -> {b}": v for (a, b), v in sorted(conf.items(), key=lambda x: -x[1])}}
    return res


def planted():
    V = json.loads((P3 / "results/planted/validation.json").read_text())
    res = {}
    for key, nm in MODELS:
        f = P3 / f"results/planted/cause_{key}.jsonl"
        if not f.exists():
            res[nm] = {"status": "cause inputs pending (planted_cause.py)"}
            continue
        per = json.loads((P3 / f"results/planted/perception_{key}.json").read_text())["cases"]
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        out = collections.defaultdict(lambda: {"tf_cause": [], "oo": [], "groups": [], "tf_cause_labels": collections.Counter(),
                                               "oo_labels": collections.Counter()})
        for r in rows:
            exp = EXPECT[r["fault"]]
            pr = per.get(r["host_key"], {})
            read = (pr.get("F2") if r["fault"] == "F2" else pr.get("untouched") or {}).get("top3")
            st, _ = DG.stage_cause(read, r.get("meter"), r["half"], r["class"], r.get("search_best"), r.get("true_box_dice"))
            lab, _ = DG.output_only(r["half"], r["class"])
            o = out[r["fault"]]
            o["tf_cause"].append(int(st == exp)); o["oo"].append(int(lab[0] == exp)); o["groups"].append(r["host_key"])
            o["tf_cause_labels"][st] += 1; o["oo_labels"][lab[0]] += 1
        rep = {}
        for fault, o in out.items():
            rep[fault] = {"effective": len(o["groups"]),
                          "tf_cause_acc": round(float(np.mean(o["tf_cause"])), 3), "tf_cause_ci": boot(o["tf_cause"], o["groups"]),
                          "oo_acc": round(float(np.mean(o["oo"])), 3), "oo_ci": boot(o["oo"], o["groups"]),
                          "tf_cause_as": dict(o["tf_cause_labels"]), "oo_as": dict(o["oo_labels"])}
        old = (V.get(nm) or {}).get("faults", {}) if isinstance(V.get(nm), dict) else {}
        res[nm] = {"faults": rep,
                   "macro_tf_cause": round(float(np.mean([v["tf_cause_acc"] for v in rep.values()])), 3) if rep else None,
                   "macro_oo": round(float(np.mean([v["oo_acc"] for v in rep.values()])), 3) if rep else None,
                   "swap_rule_reported": old or "see results/planted/validation.md"}
    return res


def main():
    nat, pl = natural(), planted()
    md = ["# A1 diagnosis baselines vs TRACE-Fix (dev_b; development data, descriptive)\n",
          "## Natural failures (C1 dev_b)\n",
          "Output-only rules never name perception or reasoning: they cannot see inside the model.\n",
          "| model | failures | stage agrees | issue group agrees | TRACE-Fix wrong side | label-free rule finds it | label-free no call |",
          "|---|---|---|---|---|---|---|"]
    for nm, v in nat.items():
        md.append(f"| {nm} | {v['failures']} | {v['stage_agree']} | {v['group_agree']} | {v['tf_wrong_side']} | "
                  f"{v['lf_finds_tf_wrong_side']} | {v['lf_no_call']} |")
    md += ["\n## Planted faults (known stage; effective faults; family level)\n",
           "| model | fault → stage | effective | TRACE-Fix, cause-based | output-only (labelled) | named as (cause-based) | named as (output-only) |",
           "|---|---|---|---|---|---|---|"]
    for nm, v in pl.items():
        if "faults" not in v:
            md.append(f"| {nm} | {v['status']} | | | | | |"); continue
        for fault, r in v["faults"].items():
            md.append(f"| {nm} | {fault} → {EXPECT[fault]} | {r['effective']} | {r['tf_cause_acc']:.2f} {r['tf_cause_ci']} | "
                      f"{r['oo_acc']:.2f} {r['oo_ci']} | {r['tf_cause_as']} | {r['oo_as']} |")
        md.append(f"| {nm} | **macro** | | **{v['macro_tf_cause']}** | **{v['macro_oo']}** | | |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baselines_devb.json").write_text(json.dumps({"natural": nat, "planted": pl}, indent=1))
    (OUT / "baselines_devb.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
