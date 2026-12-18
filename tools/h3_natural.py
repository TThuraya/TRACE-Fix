#!/usr/bin/env python3
"""Test H3, natural half: on failures decided before the reasoning, a repair before the decision against one after it.

The failures are those that the stage walk places at localisation, wrong side, and that the pointing meter calls
"decided before the reasoning". Anchor the convention (`ra`) acts before the decision and Edit the sentence (`rs`)
after it. Round 1, greedy, one run each, with the repair library's own code (`repair_run.arm_ra` / `arm_rs`):
  ra  "<think> " + the anchoring sentence (the wording chosen on the design split), the model continues
  rs  the model's own rationale up to its first wrong-side claim (found by the claim checker of the meter,
      results/reasoning/meter_*), that sentence's image-side claims rewritten to the side given by the convention,
      the model continues
Edit the sentence acts only where the rationale carries a wrong-side claim. The test set is those failures (both
repairs act); the failures with no wrong-side claim are reported with Anchor the convention only. Failures where the
meter's sentence split and the repair library's disagree are left out. Prediction: Anchor the convention resolves
more failures than Edit the sentence on the test set (scan-bootstrap 95 % CI of the difference above 0).
Primary outcome: resolved (Dice >= 0.5); the mask back on the target's half is also reported.
Records of Anchor the convention with the chosen wording are reused from the repair runs of the same cohort
(results/repair/<cohort>_<model>.jsonl) where they exist.
Usage: h3_natural.py <vr|medreasoner> [--cohort C] [--stage S] [--dry]  |  h3_natural.py --read [--cohort C]
       -> results/repair/h3nat_<cohort>_<model>.jsonl, results/repair/h3nat_<cohort>.{json,md}
"""
import argparse, collections, json, pathlib, sys, time
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix.issues.reasoning import sentence_bounds

MODELS = (("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
NAME = dict(MODELS)
REF = "totalseg_c1_devb"
OUT = P3 / "results/repair"


def meter_file(key, cohort):
    return P3 / f"results/reasoning/meter_{key}{'' if cohort == REF else '_' + cohort}.jsonl"


def ra_choice():
    f = OUT / "devb_choices.json"
    if not f.exists():
        raise SystemExit("devb_choices.json missing: run tools/repair_read.py after the choosing runs")
    return json.loads(f.read_text())["choices"]["ra"]["choice"]


def test_set(key, cohort, stage):
    """[(failure, k, the meter's sentences)] for the wrong-side failures decided before the reasoning; k is the
    1-based sentence of the first wrong-side claim, or None."""
    nm = NAME[key]
    S = json.loads((P3 / stage).read_text())[nm]["cases"]
    M = {r["key"]: r for r in map(json.loads, meter_file(key, cohort).read_text().splitlines()) if r.get("source") == "native"}
    out = []
    for f in S:
        if not (f["stage"] == "localisation" and f["part"] == "wrong side" and f.get("meter") == "decided before the reasoning"):
            continue
        sides = [c["side"] for c in M[f["key"]]["claims"]]
        k = next((i + 1 for i, s in enumerate(sides) if s == "wrong"), None)
        out.append((f, k, M[f["key"]]["sentences"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(NAME)); ap.add_argument("--cohort", default=REF)
    ap.add_argument("--stage", default="results/stage/stage_c1.json"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    key, cohort = a.model, a.cohort
    w = "a" if a.dry and not (OUT / "devb_choices.json").exists() else ra_choice()
    T = test_set(key, cohort, a.stage)
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    nat = {}
    for l in (P3 / f"results/laterality/{key}_{cohort}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            nat[r["case"]["key"]] = r
    # alignment: the meter's sentence k must be the repair library's sentence k of the same native rationale
    bad = []
    for f, k, sents in T:
        if k is None:
            continue
        full = nat[f["key"]]["reasoning"]["full"]
        _, spans = sentence_bounds(full)
        if k > len(spans) or sents[k - 1].strip()[:30] not in full[spans[k - 1][0]:spans[k - 1][1]]:
            bad.append(f["key"])
    fo = OUT / f"h3nat_{cohort}_{key}.jsonl"
    done = {(r["key"], r["arm"]) for r in map(json.loads, fo.read_text().splitlines())} if fo.exists() else set()
    reuse = {}
    ch = OUT / f"{cohort}_{key}.jsonl"
    if ch.exists():
        for r in map(json.loads, ch.read_text().splitlines()):
            if r["arm"] == "ra" and r["variant"] == w:
                reuse[r["key"]] = r
    todo = [(f, k, arm) for f, k, _ in T for arm in ("ra", "rs")
            if (f["key"], arm) not in done and not (arm == "rs" and k is None) and f["key"] not in bad]
    print(f"{NAME[key]}: {len(T)} decided-before wrong-side failures; wrong-side claim in {sum(k is not None for _, k, _ in T)} "
          f"(first at sentence {dict(sorted(collections.Counter(k for _, k, _ in T if k).items()))}); "
          f"sentence split disagrees on {bad}; R-A wording {w}, reused for {sum((f['key'] in reuse) for f, _, _ in T)}; "
          f"generations to run {dict(collections.Counter(arm for f, _, arm in todo if not (arm == 'ra' and f['key'] in reuse)))}",
          flush=True)
    if a.dry or not todo:
        return
    import repair_run as RR
    model = None
    pm = np.load(OUT / f"probe_maps_{key}{'' if cohort == REF else '_' + cohort}.npz")
    pres = TS.PRESENTATION[key]
    for f, k, arm in todo:
        kk = f["key"]
        row = {"key": kk, "target": f["target"], "arm": arm, "variant": w if arm == "ra" else "first wrong claim", "k": k,
               "native_dice": f["dice"], "issue": f["issue"]}
        if arm == "ra" and kk in reuse:
            r = reuse[kk]
            row.update({"dice": r["dice"], "half_lf": r["half_lf"], "half_lab": r.get("half_lab"), "src": "choosing run"})
        else:
            if model is None:
                model = RR.Model(key)
            cs = RR.Case(coh[kk], key, pres, nat[kk], np.load(P3 / f"results/laterality/masks/{key}/{kk}.npz")["native"], pm[kk])
            t0 = time.time()
            mk, info = RR.arm_ra(model, cs, w) if arm == "ra" else RR.arm_rs(model, cs, k)
            row.update({**RR.score(cs, mk), "src": "run", "info": {x: y for x, y in info.items()},
                        "secs": round(time.time() - t0, 1)})
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(kk, arm, k, round(row["dice"], 3), row["src"], flush=True)
    print(f"H3 NATURAL {key} {cohort} complete", flush=True)


def read(cohort):
    rng = np.random.default_rng(0)
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    out, md = {}, [f"# H3 natural half: R-A (before the decision) vs R-S (after it) on decided-before failures ({cohort})\n",
                   "Round 1, greedy, one each. Test set: failures whose rationale carries a wrong-side claim (both arms act). "
                   "Prediction: R-A resolves more than R-S. Resolved = Dice ≥ 0.5.\n",
                   "| model | decided-before | test set | R-A resolved | R-S resolved | R-A only | R-S only | R-A − R-S [95 % CI, scan bootstrap] | R-A side | R-S side | no-claim set: R-A resolved |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, nm in MODELS:
        fo = OUT / f"h3nat_{cohort}_{key}.jsonl"
        if not fo.exists():
            continue
        by = collections.defaultdict(dict)
        for r in map(json.loads, fo.read_text().splitlines()):
            by[r["key"]][r["arm"]] = r
        pairs = [(k, v) for k, v in by.items() if "ra" in v and "rs" in v]
        noclaim = [v["ra"] for k, v in by.items() if "rs" not in v and "ra" in v and v["ra"]["k"] is None]
        if not pairs:
            continue
        ra = np.array([v["ra"]["dice"] >= 0.5 for _, v in pairs]); rs = np.array([v["rs"]["dice"] >= 0.5 for _, v in pairs])
        scans = sorted({coh[k]["case_id"] for k, _ in pairs})
        idx = {s: [i for i, (k, _) in enumerate(pairs) if coh[k]["case_id"] == s] for s in scans}
        bs = []
        for _ in range(2000):
            ii = [i for s in rng.choice(scans, len(scans)) for i in idx[s]]
            bs.append((ra[ii].mean() - rs[ii].mean()) if ii else 0.0)
        ci = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
        sra = sum(v["ra"]["half_lf"] == 1 for _, v in pairs); srs = sum(v["rs"]["half_lf"] == 1 for _, v in pairs)
        n_db = len(by)
        out[nm] = {"decided_before": n_db, "test_set": len(pairs), "ra": int(ra.sum()), "rs": int(rs.sum()),
                   "ra_only": int((ra & ~rs).sum()), "rs_only": int((rs & ~ra).sum()),
                   "diff": round(float(ra.mean() - rs.mean()), 3), "ci": ci, "ra_side": int(sra), "rs_side": int(srs),
                   "noclaim_n": len(noclaim), "noclaim_ra": int(sum(r["dice"] >= 0.5 for r in noclaim)),
                   "prediction_holds": bool(ci[0] > 0)}
        md.append(f"| {nm} | {n_db} | {len(pairs)} | {ra.sum()} | {rs.sum()} | {(ra & ~rs).sum()} | {(rs & ~ra).sum()} | "
                  f"{ra.mean() - rs.mean():+.2f} {ci} | {sra} | {srs} | {out[nm]['noclaim_ra']}/{len(noclaim)} |")
    (OUT / f"h3nat_{cohort}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"h3nat_{cohort}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if "--read" in sys.argv:
        c = sys.argv[sys.argv.index("--cohort") + 1] if "--cohort" in sys.argv else REF
        read(c)
    else:
        main()
