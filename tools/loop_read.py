#!/usr/bin/env python3
"""Read-out of the loop: the pre-specified tests H1, H2 and H4, the per-failure agreement A3, and the cost.

From the runs with reference masks (results/loop/<cohort>_<model>.jsonl, `loop_run.py --mode audit`):
  H1  failures resolved within 3 rounds, matched minus each control (mismatched, self-consistency, self-refine,
      re-run without repair), paired, 95 % bootstrap interval resampling whole scans, pooled over models; per model;
      per stage named before round 1 where n >= 30. The test holds if the lower end of the interval is above 0
  A3  per-failure agreement between diagnosis and outcome: confirmed (matched resolves, mismatched does not),
      contradicted (the reverse), undecided; counts per stage and issue
  H4  matched policy: failures resolved by round (cumulative) and the stage named before each round (descriptive)
  cost generations and decoder calls of the repairs per failure and policy; the meter re-reads of the re-check
      separately
From the runs without reference masks (results/loop/<cohort>_<model>_product.jsonl, `loop_run.py --mode product`):
  H2  failures resolved per policy; TRACE-Fix minus self-consistency and minus self-refine (paired, scan bootstrap,
      pooled); harm = successes broken / successes; net gain = (resolved - broken) / cases; coverage (failures the walk
      flags), successes flagged, pending. H2 holds if both intervals lie above 0, harm <= 0.05 and net gain > 0
Usage: loop_read.py [--cohort C]  ->  results/loop/read_<cohort>.{json,md}
"""
import collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
OUT = P3 / "results/loop"
CONTROLS = ("mismatched", "sc", "sr", "rr")


def jl(f):
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def boot_diff(a, b, scans, n=2000, seed=0):
    """Paired difference of means a - b, resampling scans (clusters) with replacement -> [lo, hi]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = collections.defaultdict(list)
    for i, s in enumerate(scans):
        idx[s].append(i)
    keys, rng = list(idx), np.random.default_rng(seed)
    st = []
    for _ in range(n):
        ii = [i for s in rng.choice(keys, len(keys)) for i in idx[s]]
        st.append(a[ii].mean() - b[ii].mean())
    return [round(float(np.percentile(st, 2.5)), 3), round(float(np.percentile(st, 97.5)), 3)]


def cost(rows):
    g = sum((r.get("info") or {}).get("n_gen", 0) for r in rows)
    d = sum((r.get("info") or {}).get("n_dec", 0) for r in rows)
    m = sum((r.get("recheck_cost") or {}).get("meter", 0) for r in rows)
    return g, d, m


def audit(cohort, coh):
    per = {}                                                     # (model, key) -> policy -> summary
    for key, nm in MODELS:
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in jl(OUT / f"{cohort}_{key}.jsonl"):
            by[r["key"]][r["policy"]].append(r)
        for k, pols in by.items():
            for p, rows in pols.items():
                rows = sorted(rows, key=lambda r: r["round"])
                res_round = next((r["round"] for r in rows if r.get("resolved")), None)
                per.setdefault((nm, k), {})[p] = {"resolved": res_round is not None, "round": res_round,
                                                   "stage0": rows[0].get("stage0"), "issue0": rows[0].get("issue_before"),
                                                   "issues": [r.get("issue_before") for r in rows],
                                                   "stages_after": [r.get("stage_after") for r in rows],
                                                   "stops": [r.get("stop") for r in rows],
                                                   "cost": cost(rows), "stop": rows[-1].get("stop"), "scan": coh[k]["case_id"]}
    out = {"H1": {}, "A3": {}, "H4": {}, "cost": {}}
    md = ["## Labelled audit (H1, A3, H4)\n"]
    if not per:
        return out, md + ["No audit rows yet.\n"]
    # H1
    md += ["| control | n (paired) | matched resolved | control resolved | matched − control [95 % CI, scan bootstrap] |",
           "|---|---|---|---|---|"]
    for c in CONTROLS:
        P = [(mk, v) for mk, v in per.items() if "matched" in v and c in v]
        if not P:
            continue
        a = [v["matched"]["resolved"] for _, v in P]; b = [v[c]["resolved"] for _, v in P]
        ci = boot_diff(a, b, [v["matched"]["scan"] for _, v in P])
        out["H1"][c] = {"n": len(P), "matched": int(sum(a)), "control": int(sum(b)), "diff": round(float(np.mean(a) - np.mean(b)), 3),
                        "ci": ci, "holds": bool(ci[0] > 0),
                        "per_model": {nm: [int(sum(v["matched"]["resolved"] for (m2, _), v in P if m2 == nm)),
                                           int(sum(v[c]["resolved"] for (m2, _), v in P if m2 == nm)),
                                           sum(1 for (m2, _), _v in P if m2 == nm)] for _, nm in MODELS},
                        "per_stage": {}}
        for st in sorted({v["matched"]["stage0"] for _, v in P if v["matched"]["stage0"]}):
            Q = [v for _, v in P if v["matched"]["stage0"] == st]
            if len(Q) >= 30:
                a2 = [v["matched"]["resolved"] for v in Q]; b2 = [v[c]["resolved"] for v in Q]
                out["H1"][c]["per_stage"][st] = {"n": len(Q), "diff": round(float(np.mean(a2) - np.mean(b2)), 3),
                                                 "ci": boot_diff(a2, b2, [v["matched"]["scan"] for v in Q])}
        md.append(f"| {c} | {len(P)} | {sum(a)} | {sum(b)} | {np.mean(a) - np.mean(b):+.3f} {ci} |")
    # A3
    cells = collections.defaultdict(collections.Counter)
    for (nm, k), v in per.items():
        if "matched" in v and "mismatched" in v:
            m, x = v["matched"]["resolved"], v["mismatched"]["resolved"]
            cells[(v["matched"]["stage0"], v["matched"]["issue0"])]["confirmed" if m and not x else "contradicted" if x and not m else "undecided"] += 1
    out["A3"] = {f"{s} | {i}": dict(c) for (s, i), c in sorted(cells.items(), key=lambda z: str(z[0]))}
    tot = sum((c for c in cells.values()), collections.Counter())
    if tot:
        md.append(f"\nA3 (matched vs mismatched per failure): confirmed {tot['confirmed']}, contradicted {tot['contradicted']}, "
                  f"undecided {tot['undecided']} of {sum(tot.values())}.")
    # H4
    M = [v["matched"] for v in per.values() if "matched" in v]
    if M:
        n = len(M)
        cum = [sum(1 for v in M if v["round"] and v["round"] <= r) for r in (1, 2, 3)]
        named = {r: dict(collections.Counter(v["issues"][r - 1] for v in M if len(v["issues"]) >= r)) for r in (1, 2, 3)}

        def stage_before(v, r):
            """Stage of the issue named before round r: at round 1 the stage walk on the model's own output, later the
            re-check; a stop row (no generation) is kept apart so that 'still open' and 'stopped' read separately."""
            st = v["stage0"] if r == 1 else v["stages_after"][r - 2]
            return f"stopped: {v['stops'][r - 1]}" if v["stops"][r - 1] else (st or "unknown")
        staged = {r: dict(collections.Counter(stage_before(v, r) for v in M if len(v["issues"]) >= r)) for r in (1, 2, 3)}
        per_model = {}
        for _, nm in MODELS:
            Mm = [v["matched"] for (m2, _), v in per.items() if m2 == nm and "matched" in v]
            if Mm:
                per_model[nm] = {"n": len(Mm), "resolved_by_round": [sum(1 for v in Mm if v["round"] and v["round"] <= r)
                                                                      for r in (1, 2, 3)],
                                 "by_stage0": {st: [sum(1 for v in Mm if v["stage0"] == st and v["resolved"]),
                                                    sum(1 for v in Mm if v["stage0"] == st)]
                                               for st in sorted({v["stage0"] for v in Mm}, key=str)}}
        out["H4"] = {"n": n, "resolved_by_round": cum, "issue_named_before_round": named,
                     "stage_named_before_round": staged, "per_model": per_model,
                     "stops": dict(collections.Counter(v["stop"] for v in M if v["stop"]))}
        md.append(f"\nH4 (matched): resolved by round 1 / 2 / 3: {cum[0]} / {cum[1]} / {cum[2]} of {n}; "
                  f"stops without resolution: {out['H4']['stops']}.")
    # cost
    for p in ("matched",) + CONTROLS:
        C = [v[p]["cost"] for v in per.values() if p in v]
        if C:
            out["cost"][p] = {"generations": round(float(np.mean([c[0] for c in C])), 2),
                              "decoder_calls": round(float(np.mean([c[1] for c in C])), 2),
                              "meter_reads": round(float(np.mean([c[2] for c in C])), 2), "n": len(C)}
    md.append("\nCost per failure (mean generations / decoder calls / meter re-reads): "
              + "; ".join(f"{p} {c['generations']}/{c['decoder_calls']}/{c['meter_reads']}" for p, c in out["cost"].items()))
    return out, md


def product(cohort, coh):
    per = {}
    for key, nm in MODELS:
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in jl(OUT / f"{cohort}_{key}_product.jsonl"):
            by[r["key"]][r["policy"]].append(r)
        for k, pols in by.items():
            for p, rows in pols.items():
                rows = sorted(rows, key=lambda r: r["round"])
                succ = bool(rows[0]["native_success"])
                fin = rows[-1]["dice"] >= 0.5
                per.setdefault((nm, k), {})[p] = {"success0": succ, "final": fin, "flagged": rows[0]["check_before"] not in ("no issue", "pending"),
                                                   "pending": rows[0]["check_before"] == "pending", "scan": coh[k]["case_id"],
                                                   "cost": cost(rows)}
    out, md = {}, ["\n## Product mode (H2)\n"]
    if not per:
        return out, md + ["No product rows yet.\n"]
    md += ["| policy | cases | failures resolved | successes broken | harm | net gain |", "|---|---|---|---|---|---|"]
    for p in ("tracefix", "sc", "sr", "rr"):
        V = [v[p] for v in per.values() if p in v]
        if not V:
            continue
        F = [v for v in V if not v["success0"]]; S = [v for v in V if v["success0"]]
        res = sum(v["final"] for v in F); brk = sum(not v["final"] for v in S)
        out[p] = {"cases": len(V), "failures": len(F), "resolved": res, "successes": len(S), "broken": brk,
                  "harm": round(brk / max(len(S), 1), 3), "net_gain": round((res - brk) / max(len(V), 1), 3),
                  "failures_flagged": sum(v["flagged"] for v in F), "successes_flagged": sum(v["flagged"] for v in S),
                  "pending": sum(v["pending"] for v in V)}
        md.append(f"| {p} | {len(V)} | {res}/{len(F)} | {brk}/{len(S)} | {out[p]['harm']:.3f} | {out[p]['net_gain']:+.3f} |")
    for c in ("sc", "sr"):
        P = [v for v in per.values() if "tracefix" in v and c in v and not v["tracefix"]["success0"]]
        if P:
            a = [v["tracefix"]["final"] for v in P]; b = [v[c]["final"] for v in P]
            ci = boot_diff(a, b, [v["tracefix"]["scan"] for v in P])
            out[f"tracefix_minus_{c}"] = {"n": len(P), "diff": round(float(np.mean(a) - np.mean(b)), 3), "ci": ci, "holds": bool(ci[0] > 0)}
            md.append(f"\nTRACE-Fix − {c} (failures resolved): {np.mean(a) - np.mean(b):+.3f} {ci}, n {len(P)}.")
    if "tracefix" in out:
        t = out["tracefix"]
        out["H2_holds"] = bool(all(out.get(f"tracefix_minus_{c}", {}).get("holds") for c in ("sc", "sr"))
                               and t["harm"] <= 0.05 and t["net_gain"] > 0)
        md.append(f"\nTRACE-Fix: coverage {t['failures_flagged']}/{t['failures']} failures flagged, "
                  f"{t['successes_flagged']}/{t['successes']} successes flagged, pending {t['pending']}. H2 holds: {out['H2_holds']}.")
    return out, md


def main():
    cohort = sys.argv[sys.argv.index("--cohort") + 1] if "--cohort" in sys.argv else "totalseg_c1_devb"
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    a, md_a = audit(cohort, coh)
    p, md_p = product(cohort, coh)
    md = [f"# Read-out ({cohort})\n"] + md_a + md_p
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"read_{cohort}.json").write_text(json.dumps({"audit": a, "product": p}, indent=1))
    (OUT / f"read_{cohort}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
