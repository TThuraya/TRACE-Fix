#!/usr/bin/env python3
"""Planted faults: how often each diagnosis method names the planted stage, on all effective plants.

Per plant: TRACE-Fix's stage rule and the output-only rules (computed exactly as in `diag_baselines.planted`) and the
two LLM judges (gpt-6.3-astra and GPT-4o, answers from `tools/llm_judge.py`). For the 144 box faults of the three box
models the judges' answers are taken from the re-judged set planted:f5box (the image drawn with the box the decoder
received); every other answer is the one of the first run. A judge answer that could not be parsed counts as a miss.
Family level (localisation: miss and extent are one family). Intervals: 2,000-resample bootstrap of whole scans
(pooled over models); the interval from resampling host cases, as pre-specified, is reported beside it.
No API call, no model run: stored records only.  ->  results/judge/planted_compare.{json,md}
"""
import collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix import diagnose as DG
from llm_judge import ISSUES, EXPECT, MODELS, NAME, BOXES, OUT

JUDGES = (("judge_astra", "gpt-6.3-astra"), ("judge_4o", "gpt-4o"))
METHODS = ("tracefix", "judge_astra", "judge_4o", "output_only")
STAGES = ("perception", "reasoning", "localisation", "mask")
BOXF = ("F5-miss", "F5-extent")


def plants():
    """One record per effective plant, with a 0/1 hit for every method."""
    P = {}
    for key, nm in MODELS:
        per = json.loads((P3 / f"results/planted/perception_{key}.json").read_text())["cases"]
        for r in map(json.loads, (P3 / f"results/planted/cause_{key}.jsonl").read_text().splitlines()):
            exp = EXPECT[r["fault"]]
            pr = per.get(r["host_key"], {})
            read = (pr.get("F2") if r["fault"] == "F2" else pr.get("untouched") or {}).get("top3")
            st, _ = DG.stage_cause(read, r.get("meter"), r["half"], r["class"], r.get("search_best"), r.get("true_box_dice"))
            lab, _ = DG.output_only(r["half"], r["class"])
            pid = (key, f"{r['host_key']}__{r['fault']}")
            assert pid not in P, pid
            P[pid] = {"model": nm, "fault": r["fault"], "stage": exp, "host": r["host_key"], "scan": r["host_key"].split("_")[0],
                      "rejudged": key in BOXES and r["fault"] in BOXF, "tracefix": int(st == exp), "output_only": int(lab[0] == exp)}
    info = {}
    for col, judge in JUDGES:
        nerr = nswap = 0
        for key, nm in MODELS:
            rows = {r["key"]: r for r in map(json.loads, (OUT / f"planted_{key}_labelled__{judge}.jsonl").read_text().splitlines())}
            fx = OUT / f"planted-f5box_{key}_labelled__{judge}.jsonl"
            fixed = {r["key"]: r for r in map(json.loads, fx.read_text().splitlines())} if fx.exists() else {}
            mine = {k for (m, k) in P if m == key}
            assert set(rows) == mine, (judge, key, len(rows), len(mine), sorted(set(rows) ^ mine)[:3])
            for k, r in rows.items():
                p = P[(key, k)]
                if p["rejudged"]:
                    assert k in fixed, (judge, key, k)                       # each box fault of a box model re-judged
                    p[col + "_first_run"] = int("error" not in r["answer"] and
                                                ISSUES.get(r["answer"]["issue"], ("none",))[0] == p["stage"])
                    r = fixed[k]; nswap += 1
                assert r["truth"]["fault"] == p["fault"] and r["truth"]["host_key"] == p["host"]
                err = "error" in r["answer"]
                nerr += err
                p[col] = 0 if err else int(ISSUES.get(r["answer"]["issue"], ("none",))[0] == p["stage"])
                p[col + "_named"] = "error" if err else ISSUES.get(r["answer"]["issue"], ("none",))[0]
        info[col] = {"judge": judge, "answers_replaced_by_rejudged": nswap, "parse_errors_counted_as_miss": nerr}
    return list(P.values()), info


def boot(vals, groups, n=2000, seed=0):
    """Percentile interval of the mean of vals, resampling whole groups."""
    by = collections.defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    keys, rng = list(by), np.random.default_rng(seed)
    st = [np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(n)]
    return [round(float(np.percentile(st, 2.5)), 3), round(float(np.percentile(st, 97.5)), 3)]


def table(rows):
    o = {"n": len(rows)}
    for m in METHODS:
        o[m] = int(sum(r[m] for r in rows))
    return o


def main():
    R, info = plants()
    res = {"n": len(R), "judges": info, "rejudged_box_faults": sum(r["rejudged"] for r in R),
           "scans": len({r["scan"] for r in R}), "hosts": len({r["host"] for r in R}),
           "by_fault": {s: table([r for r in R if r["stage"] == s]) for s in STAGES},
           "all": table(R),
           "subsets": {"not_rejudged": table([r for r in R if not r["rejudged"]]), "rejudged": table([r for r in R if r["rejudged"]])},
           "by_model": {nm: {"all": table([r for r in R if r["model"] == nm]),
                             **{s: table([r for r in R if r["model"] == nm and r["stage"] == s]) for s in STAGES
                                if any(r["model"] == nm and r["stage"] == s for r in R)}} for _, nm in MODELS}}
    res["first_run_on_rejudged"] = {c: int(sum(r[c + "_first_run"] for r in R if r["rejudged"])) for c, _ in JUDGES}
    scans, hosts = [r["scan"] for r in R], [r["host"] for r in R]
    res["accuracy"] = {m: {"acc": round(float(np.mean([r[m] for r in R])), 4), "ci_scan": boot([r[m] for r in R], scans),
                           "ci_host": boot([r[m] for r in R], hosts)} for m in METHODS}
    res["macro_over_stages"] = {m: round(float(np.mean([np.mean([r[m] for r in R if r["stage"] == s]) for s in STAGES])), 4)
                                for m in METHODS}
    res["difference_tracefix_minus"] = {}
    for m in METHODS[1:]:
        d = [r["tracefix"] - r[m] for r in R]
        res["difference_tracefix_minus"][m] = {"diff": round(float(np.mean(d)), 4), "ci_scan": boot(d, scans), "ci_host": boot(d, hosts),
                                               "only_tracefix": int(sum(x == 1 for x in d)), "only_other": int(sum(x == -1 for x in d))}
    res["named_as"] = {c: {s: dict(collections.Counter(r[c + "_named"] for r in R if r["stage"] == s).most_common())
                           for s in STAGES} for c, _ in JUDGES}
    (OUT / "planted_compare.json").write_text(json.dumps(res, indent=1))
    lab = {"tracefix": "TRACE-Fix stage rule", "judge_astra": "LLM judge gpt-6.3-astra", "judge_4o": "LLM judge GPT-4o",
           "output_only": "output-only rules"}
    md = ["# Planted faults: who names the planted stage (all effective plants)\n",
          f"{res['n']} effective plants on {res['hosts']} host cases from {res['scans']} scans (design split). For the "
          f"{res['rejudged_box_faults']} box faults of the box models the judges' answers are the re-judged ones. "
          "Counts are plants whose planted stage is named (family level).\n",
          "| planted stage | n | " + " | ".join(lab[m] for m in METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for s in STAGES:
        t = res["by_fault"][s]
        md.append(f"| {s} | {t['n']} | " + " | ".join(f"{t[m]} ({100 * t[m] / t['n']:.1f} %)" for m in METHODS) + " |")
    t = res["all"]
    md.append(f"| all | {t['n']} | " + " | ".join(f"{t[m]} ({100 * t[m] / t['n']:.1f} %)" for m in METHODS) + " |")
    md += ["", "| | " + " | ".join(lab[m] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS),
           "| accuracy [scan bootstrap] | " + " | ".join(f"{res['accuracy'][m]['acc']:.3f} {res['accuracy'][m]['ci_scan']}" for m in METHODS) + " |",
           "| accuracy [host bootstrap] | " + " | ".join(f"{res['accuracy'][m]['acc']:.3f} {res['accuracy'][m]['ci_host']}" for m in METHODS) + " |",
           "| mean over the four stages | " + " | ".join(f"{res['macro_over_stages'][m]:.3f}" for m in METHODS) + " |", "",
           "| TRACE-Fix minus | difference [scan bootstrap] | [host bootstrap] | only TRACE-Fix right | only the other right |", "|---|---|---|---|---|"]
    for m in METHODS[1:]:
        d = res["difference_tracefix_minus"][m]
        md.append(f"| {lab[m]} | {d['diff']:+.3f} {d['ci_scan']} | {d['ci_host']} | {d['only_tracefix']} | {d['only_other']} |")
    md += ["", f"The {res['rejudged_box_faults']} re-judged box faults, judges' first run (image drawn with the emitted box, superseded): "
           + ", ".join(f"{lab[c]} {v}" for c, v in res["first_run_on_rejudged"].items()) + "."]
    md += ["", "Subsets: " + "; ".join(f"{k.replace('_', ' ')} n={v['n']}: " + ", ".join(f"{lab[m]} {v[m]}" for m in METHODS)
                                      for k, v in res["subsets"].items()) + ".", "",
           "| model | n | " + " | ".join(lab[m] for m in METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for nm, v in res["by_model"].items():
        md.append(f"| {nm} | {v['all']['n']} | " + " | ".join(str(v['all'][m]) for m in METHODS) + " |")
    md += ["", "What the judges named, by planted stage: " + json.dumps(res["named_as"]), ""]
    (OUT / "planted_compare.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
