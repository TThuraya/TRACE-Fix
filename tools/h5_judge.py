#!/usr/bin/env python3
"""Test H5 against the LLM judge: does TRACE-Fix's diagnosis pick the repair that resolves more failures?

Same protocol as against the output-only rules (`tools/h5_run.py`). Per failure of the stage walk:
  baseline repair  the judge's answer with reference masks (`tools/llm_judge.py`, variant 'labelled'), mapped to the
                   repair matched to the issue it names (`loop_run.matched_arm`); Edit the sentence (`rs`) acts on the
                   sentence it names. No usable answer (not JSON, or an issue not offered): no repair, the failure
                   stays as it is
  matched repair   TRACE-Fix's repair matched to the issue named by the stage walk (Edit the sentence on k*)
  set              the failures where the two repairs differ; round 1, one repair each; resolved = Dice >= 0.5;
                   paired; matched minus baseline resolved rate with a scan-bootstrap 95 % CI, pooled over models
                   (H5 holds if the CI is above 0; the test is read on the validation split)
Reuse: the repairs are deterministic, so a result is taken from an earlier run of the same repair and variant on the
same failure (`h5_run.known`: round 1 of the loop, the repair runs of the cohort, the side-repair runs, the H5 runs
against the output-only rules; Flip and check from the stored run on the mirrored image) or from this script's own
runs. Edit the sentence on a sentence other than k* runs here (variant "k=<n>"). Failures without a judge answer are
counted as missing.
Usage: h5_judge.py <model> --judge <id> [--cohort C] [--stage S] [--judge-dir D] [--dry]
       h5_judge.py --read --judge <id> [--cohort C] [--stage S] [--judge-dir D] [--out DIR]
       -> results/repair/h5judge_<cohort>_<model>.jsonl, results/repair/h5judge_<cohort>__<judge>.{json,md}
"""
import argparse, collections, json, os, pathlib, re, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
import h5_run as H5
from loop_run import matched_arm

OUT = P3 / "results/repair"


def slug(j):
    return re.sub(r"[^A-Za-z0-9._-]", "_", j)


def kstar(issue):
    m = re.search(r"sentence (\d+)", issue)
    return int(m.group(1)) if m else 1                                        # = repair_run._kstar


def answers(cohort, model, judge, jdir):
    f = jdir / f"natural-{cohort}_{model}_labelled__{slug(judge)}.jsonl"
    if not f.exists():
        return None
    return {r["key"]: r["answer"] for r in map(json.loads, f.read_text().splitlines())}


def pair(model, f, ans, ch, cohort):
    """((matched repair, variant), (the judge's repair, variant)), repairs by key; variants as the stored rows
    label them."""
    m = matched_arm(model, f["issue"])
    b = None if (ans is None or "error" in ans) else ans.get("arm")
    vm = H5.variant(m, ch, cohort) if m else None
    vb = H5.variant(b, ch, cohort) if b else None
    if b == "rs" and ans.get("k") != kstar(f["issue"]):
        vb = f"k={ans.get('k')}"                                              # the judge's own sentence
    return (m, vm), (b, vb)


def own(cohort, model):
    f = OUT / f"h5judge_{cohort}_{model}.jsonl"
    got = {}
    if f.exists():
        for r in map(json.loads, f.read_text().splitlines()):
            got.setdefault((r["key"], r["arm"], r["variant"]), (r["dice"], r.get("half_lf"), "h5 judge run"))
    return got


def result(model, cohort, f, arm, var, coh, got, mine):
    if arm is None:
        return f["dice"]                                                      # no repair: the failure stays as it is
    if arm == "lf":
        return H5.lf_stored(model, coh[f["key"]])[0]
    if (f["key"], arm, var) in mine:
        return mine[(f["key"], arm, var)][0]
    if not var.startswith("k=") and (f["key"], arm) in got:
        return got[(f["key"], arm)][0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(H5.NAME)); ap.add_argument("--judge", required=True)
    ap.add_argument("--cohort", default=H5.REF); ap.add_argument("--stage", default="")
    ap.add_argument("--judge-dir", default=str(P3 / "results/judge")); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    key, nm, cohort = a.model, H5.NAME[a.model], a.cohort
    stage = a.stage or H5.stage_default(cohort)
    ch = H5.choices()
    S = json.loads((P3 / stage).read_text())[nm]["cases"]
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    A = answers(cohort, key, a.judge, pathlib.Path(a.judge_dir))
    if A is None:
        raise SystemExit(f"no labelled judge answers for {key} on {cohort} by {a.judge}")
    got, mine = H5.known(key, cohort, ch), own(cohort, key)
    D, need = [], {}
    for f in S:
        (m, vm), (b, vb) = pair(key, f, A.get(f["key"]), ch, cohort)
        if (m, vm) == (b, vb):
            continue
        D.append((f, m, b))
        for arm, var in ((m, vm), (b, vb)):
            if arm and arm != "lf" and result(key, cohort, f, arm, var, coh, got, mine) is None:
                need[(f["key"], arm, var)] = f
    print(f"{nm}: {len(S)} failures; the judge's diagnosis changes the repair on {len(D)} "
          f"(matched -> judge {dict(collections.Counter((m, b) for _, m, b in D).most_common(8))}); "
          f"to run {dict(collections.Counter(arm for (_, arm, _) in need))}", flush=True)
    if a.dry or not need:
        return
    import repair_run as RR
    model = RR.Model(key)
    nat = {}
    for l in (P3 / f"results/laterality/{key}_{cohort}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            nat[r["case"]["key"]] = r
    pm = np.load(OUT / f"probe_maps_{key}{'' if cohort == H5.REF else '_' + cohort}.npz")
    sizes = json.loads((OUT / f"sizes_{key}.json").read_text())
    fo = OUT / f"h5judge_{cohort}_{key}.jsonl"
    for (k, arm, var), f in need.items():
        cs = RR.Case(coh[k], key, TS.PRESENTATION[key], nat[k], np.load(P3 / f"results/laterality/masks/{key}/{k}.npz")["native"], pm[k])
        t0 = time.time()
        if arm == "lp":
            mk, info = RR.arm_lp(model, cs, ch["lp"], sizes)
        elif arm == "lz":
            mk, info = RR.arm_lz(model, cs, sizes) if H5.LZ == "fixed" else RR.arm_lz_extent(model, cs)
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
            mk, info = RR.arm_rs(model, cs, int(var[2:]) if var.startswith("k=") else kstar(f["issue"]))
        elif arm == "rd":
            res, info = RR.arm_rd(model, cs); mk = res[int(ch["rd"])][0]
        else:
            continue
        row = {"key": k, "arm": arm, "variant": var, **RR.score(cs, mk), "issue": f["issue"], "native_dice": f["dice"],
               "judge": a.judge, "info": {x: y for x, y in info.items() if x not in ("text", "texts", "samples")},
               "secs": round(time.time() - t0, 1)}
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(k, arm, var, round(row["dice"], 3), f"{row['secs']}s", flush=True)
    print(f"H5 JUDGE {key} {cohort} complete", flush=True)


def read(cohort, judge, stage=None, jdir=None, out_dir=None):
    stage = stage or H5.stage_default(cohort)
    jdir = pathlib.Path(jdir or P3 / "results/judge")
    ch = H5.choices()
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
    rng = np.random.default_rng(0)
    out, pooled = {}, []
    md = [f"# H5 (A1a): TRACE-Fix's matched repair vs the LLM judge's repair ({cohort}; judge `{judge}`)\n",
          "Set: failures where the judge's labelled diagnosis picks a different repair than TRACE-Fix. Round 1, one "
          "repair each. Resolved = Dice ≥ 0.5.\n",
          "| model | failures | judged | repair differs | both available | matched resolved | judge resolved | matched only | judge only | missing |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, nm in H5.MODELS:
        S = json.loads((P3 / stage).read_text())[nm]["cases"]
        A = answers(cohort, key, judge, jdir)
        if A is None:
            md.append(f"| {nm} | {len(S)} | not run | | | | | | | |")
            continue
        got, mine = H5.known(key, cohort, ch), own(cohort, key)
        rows, miss = [], 0
        for f in S:
            (m, vm), (b, vb) = pair(key, f, A.get(f["key"]), ch, cohort)
            if (m, vm) == (b, vb):
                continue
            res = [result(key, cohort, f, m, vm, coh, got, mine), result(key, cohort, f, b, vb, coh, got, mine)]
            if None in res or f["key"] not in A:
                miss += 1
                continue
            rows.append({"key": f["key"], "scan": coh[f["key"]]["case_id"], "matched": m, "judge": b, "stage": f["stage"],
                         "m": res[0] >= 0.5, "b": res[1] >= 0.5})
        mm, bb = sum(r["m"] for r in rows), sum(r["b"] for r in rows)
        out[nm] = {"failures": len(S), "judged": sum(f["key"] in A for f in S), "differs": len(rows) + miss,
                   "available": len(rows), "matched": mm, "judge": bb,
                   "matched_only": sum(r["m"] and not r["b"] for r in rows), "judge_only": sum(r["b"] and not r["m"] for r in rows),
                   "missing": miss, "by_cell": {}}
        for r in rows:
            c = out[nm]["by_cell"].setdefault(f"{r['stage']} | {r['matched']} vs {r['judge']}", [0, 0, 0])
            c[0] += r["m"]; c[1] += r["b"]; c[2] += 1
        md.append(f"| {nm} | {len(S)} | {out[nm]['judged']} | {out[nm]['differs']} | {len(rows)} | {mm} | {bb} | "
                  f"{out[nm]['matched_only']} | {out[nm]['judge_only']} | {miss} |")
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
        out["pooled"] = {"n": len(pooled), "matched": int(m.sum()), "judge": int(b.sum()),
                         "diff": round(float(m.mean() - b.mean()), 3), "ci": ci, "holds": bool(ci[0] > 0)}
        md.append(f"\nPooled: matched {m.sum()}/{len(pooled)} vs judge {b.sum()}/{len(pooled)}; difference "
                  f"{m.mean() - b.mean():+.3f} {ci} (scan bootstrap).")
    base, od = f"h5judge_{cohort}__{slug(judge)}", pathlib.Path(out_dir or OUT)   # judge ids may contain dots
    (od / f"{base}.json").write_text(json.dumps(out, indent=1))
    (od / f"{base}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--read":
        g = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
        read(g("--cohort", H5.REF), g("--judge"), g("--stage"), g("--judge-dir"), g("--out"))
    else:
        main()
