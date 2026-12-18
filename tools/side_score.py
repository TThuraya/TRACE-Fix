#!/usr/bin/env python3
"""Side-preference scores (tracefix/issues/sidepref.py) for every stored condition of one model: the laterality
battery (native, qswap, flip, flipswap and the placebos qpara, shift), VisionReasoner's planted rationales and the
own-rationale edits. Each condition is scored in its own image with its own text; candidates are the expert masks of
the case's target o and its twin o' in that image. The checks use this score for LENS; the box models are read with
the side probability (side_prob.py).
Records results/laterality/side_scores_<model>_<cohort>.jsonl (resumable). For LENS, `fidelity` is the Dice between
the re-run mask and the stored one (check v4 of side_read.py).
Usage: side_score.py <vr|lens|medreasoner|medgemma> [--cohort totalseg_c1_devb] [--limit N] [--check N]
                     [--sources battery,redit,...] [--fails]
  --sources  only these sources (battery, fixedside, inverted, redit; default: all whose records exist); lets the
             plants, needed only for check v3, run last
  --check N  score the battery cells of the first N cases with and without the shared-prefix cache, print the
             differences and timings, write nothing (equivalence check of the faster path)
"""
import argparse, json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "tools"))
import split_guard  # noqa: E402  (test-split guard)
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "backbones"))
from tracefix.data import totalseg as TS
from tracefix.scoring import dice
from tracefix.issues.sidepref import Scorer

BATTERY = ("native", "qswap", "flip", "flipswap", "qpara", "shift")


def sources(model, cohort):
    """[(source, jsonl path, conditions, mask dir)]"""
    L = P3 / "results/laterality"
    out = [("battery", L / f"{model}_{cohort}.jsonl", BATTERY, L / f"masks/{model}")]
    if model == "vr":
        out += [(p, L / f"vr_{cohort}_{p}.jsonl", BATTERY[:4], L / f"masks/vr_{p}") for p in ("fixedside", "inverted")]
    if model in ("vr", "medreasoner"):
        out += [("redit", L / f"{model}_redit_{cohort}.jsonl", ("claimswap", "sideswap", "placebo"), L / f"masks/{model}_redit")]
    return [s for s in out if s[1].exists()]


def cell(cond, rgb, lb):
    """(image array, label map) of a condition."""
    if cond.startswith("flip"):
        return np.ascontiguousarray(rgb[:, ::-1]), np.ascontiguousarray(lb[:, ::-1])
    if cond == "shift":
        rs, ls = np.empty_like(rgb), np.zeros_like(lb)
        rs[2:], rs[:2], ls[2:] = rgb[:-2], rgb[:1], lb[:-2]
        return rs, ls
    return rgb, lb


def query(cond, c):
    if cond in ("qswap", "flipswap"):
        return c["twin_query"]
    if cond == "qpara":
        return "this " + c["query"][4:]
    return c["query"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--cohort", default="totalseg_c1_devb")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--sources", default="")
    ap.add_argument("--fails", action="store_true",
                    help="only the native failures (Dice < 0.5, results/laterality/c1_<cohort>.json): the cases whose side "
                         "explanation the walk uses")
    a = ap.parse_args()
    if a.model == "vr":
        from tracefix.adapters.vr import VisionReasonerStages as M
    elif a.model == "lens":
        from tracefix.adapters.lens import LENSStages as M
    elif a.model == "medreasoner":
        from tracefix.adapters.hf_models import MedReasonerStages as M
    else:
        from tracefix.adapters.hf_models import MedGemmaStages as M
    cases = json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]
    split_guard.check(a.cohort, cases)                                    # test-split guard
    cases = cases[: a.limit or None]
    if a.fails:
        nm = {"medgemma": "MedGemma-4B", "lens": "LENS-3B", "vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B"}[a.model]
        dn = {b["key"]: b["dice"].get("native") for b in
              json.loads((P3 / f"results/laterality/c1_{a.cohort}.json").read_text())[nm]["battery"]}
        cases = [c for c in cases if (dn.get(c["key"]) or 0) < 0.5]
        print(f"--fails: {len(cases)} native failures", flush=True)
    recs = {}
    keep = set(a.sources.split(",")) if a.sources else None
    for src, path, conds, md in sources(a.model, a.cohort):
        if keep and src not in keep:
            continue
        for l in path.read_text().splitlines():
            r = json.loads(l)
            if r["condition"] in conds:
                recs[(r["case"]["key"], src, r["condition"])] = (r, md)
    outp = P3 / f"results/laterality/side_scores_{a.model}_{a.cohort}.jsonl"
    done = set()
    if outp.exists():
        for l in outp.read_text().splitlines():
            r = json.loads(l); done.add((r["key"], r["source"], r["cond"]))
    pres = TS.PRESENTATION[a.model]
    sc = Scorer(a.model, M())
    if a.check:
        ds, tt = [], [0.0, 0.0]
        for c in cases[: a.check]:
            rgb, lb = TS.present(c["case_id"], c["z"], pres)
            io, it = TS.label_id(c["target"]), TS.label_id(c["twin"])
            for (key, src, cond), (r, md) in sorted(recs.items()):
                if key != c["key"] or src != "battery":
                    continue
                im, ll = cell(cond, rgb, lb); out = []
                for j, flag in enumerate((False, True)):
                    sc.cached = flag; t0 = time.time()
                    out.append(sc.score(Image.fromarray(im), query(cond, c), r["reasoning"]["full"] if r.get("reasoning") else None, ll == io, ll == it))
                    tt[j] += time.time() - t0
                if out[0] and out[1]:
                    ds.append(out[1]["S"] - out[0]["S"])
                    print(key[:28], cond, f"S uncached {out[0]['S']:.3f} cached {out[1]['S']:.3f}", flush=True)
        print(f"CHECK {a.model}: {len(ds)} cells, max |dS| {max(map(abs, ds)):.4f}, median |dS| {float(np.median(np.abs(ds))):.4f}; "
              f"seconds uncached {tt[0]:.0f} cached {tt[1]:.0f}")
        return
    for c in cases:
        todo = [(k, v) for k, v in recs.items() if k[0] == c["key"] and k not in done]
        if not todo:
            continue
        t0 = time.time()
        rgb, lb = TS.present(c["case_id"], c["z"], pres)
        io, it = TS.label_id(c["target"]), TS.label_id(c["twin"])
        with open(outp, "a") as f:
            for (key, src, cond), (r, md) in sorted(todo, key=lambda x: (x[0][1], x[0][2])):
                im, ll = cell(cond, rgb, lb)
                s = sc.score(Image.fromarray(im), query(cond, c), r["reasoning"]["full"] if r.get("reasoning") else None, ll == io, ll == it)
                row = {"key": key, "source": src, "cond": cond, "target": c["target"], "case_id": c["case_id"]}
                if s is None:
                    row["S"] = None
                else:
                    mk = s.pop("mask", None)
                    if mk is not None and (md / f"{key}.npz").exists():
                        stored = np.load(md / f"{key}.npz")
                        if cond in stored.files:
                            row["fidelity"] = dice(mk, stored[cond])
                    row.update(s)
                f.write(json.dumps(row) + "\n")
        print(c["key"], f"{len(todo)} cells", f"{time.time() - t0:.1f}s", flush=True)
    print(f"SIDE SCORES {a.model}/{a.cohort} complete")


if __name__ == "__main__":
    main()
