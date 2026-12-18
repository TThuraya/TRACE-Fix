#!/usr/bin/env python3
"""Test H5 against the output-only rules: does TRACE-Fix's diagnosis pick the repair that resolves more failures?

Per failure of the stage walk:
  baseline repair  the output-only rules with reference masks (`tracefix.diagnose.output_only`: own mask on the
                   twin's half -> wrong side; mostly on another structure or on unlabelled tissue -> wrong place; size
                   outside the model's success range -> wrong size; otherwise mask), mapped to the repair matched to
                   that issue: wrong side -> the side repair chosen on the design split (`tools/h5_side_best.py`,
                   results/repair/h5side_devb.json), wrong place -> Move the box (`lp`), wrong size -> Re-fit the box
                   (`lz`), mask -> Search nearby boxes (`mb`)
  matched repair   TRACE-Fix's repair matched to the issue named by the stage walk (`loop_run.matched_arm`); where
                   that issue has no repair, the failure stays as it is
  set              the failures where the two repairs differ (the diagnosis changes the repair); round 1, one repair
                   each, resolved = Dice >= 0.5
The read pools the models: matched minus baseline resolved rate with a scan-bootstrap 95 % CI (H5 holds when the CI
is above 0), and reports each model and each (stage, matched repair, baseline repair) cell.
Results are reused where the same repair already ran on the same failure with the same variant (the repairs are
deterministic): round 1 of the loop (results/loop/<cohort>_<model>.jsonl, matched and mismatched policies), the runs
of `tools/repair_run.py` on the cohort, the side-repair runs of `tools/h5_side_best.py` and this script's own runs;
Flip and check (`lf`) is read from the stored run on the mirrored image of the side readout. Missing ones run here.
Usage: h5_run.py <model> [--cohort C] [--stage S] [--dry]   |   h5_run.py --read [--cohort C] [--stage S]
       -> results/repair/h5run_<cohort>_<model>.jsonl, results/repair/h5_<cohort>.{json,md}
Off the design split the stage file defaults to results/stage/stage_c1_<cohort>.json, and the rows of Re-fit the box
carry the version they ran with (`--lz`: "extent", the default, places the box from the probe's extent; "fixed" uses
the model's median success size). On the design split these rows keep the label "fixed" of the original run with the
fixed size, which `--lz fixed` reproduces.
"""
import argparse, collections, json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix import diagnose as DG
from tracefix.scoring import dice

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
NAME = dict(MODELS)
REF = "totalseg_c1_devb"
OUT = P3 / "results/repair"
OO_ARM = {"wrong place": "lp", "wrong size": "lz", "mask": "mb"}


DRY = "--dry" in sys.argv
LZ = sys.argv[sys.argv.index("--lz") + 1] if "--lz" in sys.argv else "extent"   # "fixed": the design-split H5 run


def choices():
    f = OUT / "devb_choices.json"
    if not f.exists() and DRY:
        print("(dry run: devb_choices.json missing, default variants)")
        return {"ra": "a", "lw": "a", "lp": "top3", "rd": "4"}
    if not f.exists():
        raise SystemExit("devb_choices.json missing: run tools/repair_read.py after the choosing runs")
    C = json.loads(f.read_text())["choices"]
    return {a: C[a]["choice"] for a in ("ra", "lw", "lp", "rd") if a in C}


def side_best(nm):
    f = OUT / "h5side_devb.json"
    if not f.exists() and DRY:
        return "lw"                                                   # dry run placeholder
    if not f.exists():
        raise SystemExit("h5side_devb.json missing: run tools/h5_side_best.py --read")
    return json.loads(f.read_text())[nm]["best"]


def variant(arm, ch, cohort=REF):
    if arm == "lz" and cohort != REF:                                # off the design split: the lz version run
        return LZ
    return {"lw": ch.get("lw"), "lp": ch.get("lp"), "ra": ch.get("ra"), "rd": ch.get("rd"), "rs": "k*"}.get(arm, "fixed")


def stage_default(cohort):
    return "results/stage/stage_c1.json" if cohort == REF else f"results/stage/stage_c1_{cohort}.json"


def arms_for(key, f, ch):
    from loop_run import matched_arm
    oo = DG.output_only(f["output_half"], f["box_class"])[0][1]
    base = side_best(NAME[key]) if oo == "wrong side" else OO_ARM[oo]
    return matched_arm(key, f["issue"]), base, oo


def known(key, cohort, ch):
    """(failure key, arm) -> (dice, half_lf, source) from earlier runs with the chosen variant."""
    got = {}
    lp = P3 / f"results/loop/{cohort}_{key}.jsonl"
    if lp.exists():
        for r in map(json.loads, lp.read_text().splitlines()):
            if r.get("round") == 1 and r.get("policy") in ("matched", "mismatched") and r.get("arm"):
                got.setdefault((r["key"], r["arm"]), (r["dice"], r.get("half_lf"), f"loop {r['policy']} round 1"))
    for fn, src in ((OUT / f"{cohort}_{key}.jsonl", "choosing run"), (OUT / f"h5side_{cohort}_{key}.jsonl", "h5 side run"),
                    (OUT / f"h5run_{cohort}_{key}.jsonl", "h5 run")):
        if fn.exists():
            for r in map(json.loads, fn.read_text().splitlines()):
                if r["variant"] == variant(r["arm"], ch, cohort):      # the chosen variant only
                    got.setdefault((r["key"], r["arm"]), (r["dice"], r.get("half_lf"), src))
    return got


def lf_stored(key, c):
    z = np.load(P3 / f"results/laterality/masks/{key}/{c['key']}.npz")
    nat, flp = z["native"], z["flip"][:, ::-1]
    lab = TS.present(c["case_id"], c["z"], TS.PRESENTATION[key])[1]
    hu = TS.present_hu(c["case_id"], c["z"], TS.PRESENTATION[key])[0]
    m, _ = RP.image_midline(hu); s = RP.conv_sign(c["target"])
    pick = flp if (RP.half_lf(flp, m) * s == 1 and RP.half_lf(nat, m) * s != 1) else nat
    return float(dice(pick, lab == TS.label_id(c["target"]))), int(RP.half_lf(pick, m) * s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(NAME)); ap.add_argument("--cohort", default=REF)
    ap.add_argument("--stage", default=""); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--lz", choices=("extent", "fixed"), default="extent")
    a = ap.parse_args()
    key, nm, cohort = a.model, NAME[a.model], a.cohort
    a.stage = a.stage or stage_default(cohort)
    ch = choices()
    S = json.loads((P3 / a.stage).read_text())[nm]["cases"]
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    got = known(key, cohort, ch)
    D = []
    for f in S:
        m, b, oo = arms_for(key, f, ch)
        if m != b:
            D.append((f, m, b, oo))
    need = []
    for f, m, b, oo in D:
        for arm in (m, b):
            if arm and (f["key"], arm) not in got and arm != "lf":
                need.append((f, arm))
    need = list({(f["key"], arm): (f, arm) for f, arm in need}.values())
    print(f"{nm}: {len(S)} failures; the diagnosis changes the repair on {len(D)} "
          f"(matched -> baseline {dict(collections.Counter((m, b) for _, m, b, _ in D).most_common(8))}); "
          f"to run {dict(collections.Counter(arm for _, arm in need))}", flush=True)
    if a.dry or not need:
        return
    import repair_run as RR
    model = RR.Model(key)
    nat = {}
    for l in (P3 / f"results/laterality/{key}_{cohort}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            nat[r["case"]["key"]] = r
    pm = np.load(OUT / f"probe_maps_{key}{'' if cohort == REF else '_' + cohort}.npz")
    sizes = json.loads((OUT / f"sizes_{key}.json").read_text())
    fo = OUT / f"h5run_{cohort}_{key}.jsonl"
    for f, arm in need:
        k = f["key"]
        cs = RR.Case(coh[k], key, TS.PRESENTATION[key], nat[k], np.load(P3 / f"results/laterality/masks/{key}/{k}.npz")["native"], pm[k])
        t0 = time.time()
        if arm == "lp":
            mk, info = RR.arm_lp(model, cs, ch["lp"], sizes)
        elif arm == "lz":
            mk, info = RR.arm_lz(model, cs, sizes) if LZ == "fixed" else RR.arm_lz_extent(model, cs)   # see LZ
        elif arm == "mb":
            mk, info = RR.arm_mb(model, cs)
        elif arm == "lv":
            mk, info = RR.arm_lv(model, cs)
        elif arm == "lw":
            mk, info = RR.arm_lw(model, cs, ch["lw"])
        elif arm == "pz":
            mk, info = RR.arm_pz(model, cs)
        elif arm == "ra":
            mk, info = RR.arm_ra(model, cs, ch["ra"])
        elif arm == "rs":
            mk, info = RR.arm_rs(model, cs, RR._kstar(f))
        elif arm == "rd":
            res, info = RR.arm_rd(model, cs); mk = res[int(ch["rd"])][0]
        else:
            continue
        row = {"key": k, "arm": arm, "variant": variant(arm, ch, cohort), **RR.score(cs, mk), "issue": f["issue"],
               "native_dice": f["dice"], "info": {x: y for x, y in info.items() if x not in ("text", "texts", "samples")},
               "secs": round(time.time() - t0, 1)}
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(k, arm, round(row["dice"], 3), f"{row['secs']}s", flush=True)
    print(f"H5 RUN {key} {cohort} complete", flush=True)


def read(cohort, stage=None):
    stage = stage or stage_default(cohort)
    ch = choices()
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    rng = np.random.default_rng(0)
    out, pooled = {}, []
    md = [f"# H5 (A1): TRACE-Fix's matched repair vs the output-only baseline's repair ({cohort})\n",
          "Set: failures where the output-only diagnosis picks a different repair than TRACE-Fix. Round 1, one repair each. "
          "Resolved = Dice ≥ 0.5.\n",
          "| model | failures | repair differs | both available | matched resolved | baseline resolved | matched only | baseline only | missing |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, nm in MODELS:
        S = json.loads((P3 / stage).read_text())[nm]["cases"]
        got = known(key, cohort, ch)
        rows, miss = [], 0
        for f in S:
            m, b, oo = arms_for(key, f, ch)
            if m == b:
                continue
            res = []
            for arm in (m, b):
                if arm == "lf":
                    res.append(lf_stored(key, coh[f["key"]])[0])
                elif arm is None:
                    res.append(f["dice"])                       # no repair: the failure stays as it is
                elif (f["key"], arm) in got:
                    res.append(got[(f["key"], arm)][0])
                else:
                    res.append(None)
            if None in res:
                miss += 1
                continue
            rows.append({"key": f["key"], "scan": coh[f["key"]]["case_id"], "matched": m, "baseline": b, "oo": oo,
                         "stage": f["stage"], "m": res[0] >= 0.5, "b": res[1] >= 0.5})
        n_diff = len(rows) + miss
        mm, bb = sum(r["m"] for r in rows), sum(r["b"] for r in rows)
        out[nm] = {"failures": len(S), "differs": n_diff, "available": len(rows), "matched": mm, "baseline": bb,
                   "matched_only": sum(r["m"] and not r["b"] for r in rows), "baseline_only": sum(r["b"] and not r["m"] for r in rows),
                   "missing": miss, "by_cell": {}}
        for r in rows:                                           # stage | matched vs baseline -> [matched, baseline, n]
            c = out[nm]["by_cell"].setdefault(f"{r['stage']} | {r['matched']} vs {r['baseline']}", [0, 0, 0])
            c[0] += r["m"]; c[1] += r["b"]; c[2] += 1
        md.append(f"| {nm} | {len(S)} | {n_diff} | {len(rows)} | {mm} | {bb} | {out[nm]['matched_only']} | {out[nm]['baseline_only']} | {miss} |")
        pooled += rows
    if pooled:
        scans = sorted({r["scan"] for r in pooled})
        idx = collections.defaultdict(list)
        for i, r in enumerate(pooled):
            idx[r["scan"]].append(i)
        m = np.array([r["m"] for r in pooled]); b = np.array([r["b"] for r in pooled])
        bs = []
        for _ in range(2000):
            ii = [i for s in rng.choice(scans, len(scans)) for i in idx[s]]
            bs.append(m[ii].mean() - b[ii].mean())
        ci = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
        out["pooled"] = {"n": len(pooled), "matched": int(m.sum()), "baseline": int(b.sum()),
                         "diff": round(float(m.mean() - b.mean()), 3), "ci": ci, "holds": bool(ci[0] > 0)}
        md.append(f"\nPooled: matched {m.sum()}/{len(pooled)} vs baseline {b.sum()}/{len(pooled)}; difference "
                  f"{m.mean() - b.mean():+.3f} {ci} (scan bootstrap).")
    (OUT / f"h5_{cohort}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"h5_{cohort}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--read":
        read(sys.argv[sys.argv.index("--cohort") + 1] if "--cohort" in sys.argv else REF,
             sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else None)
    else:
        main()
