#!/usr/bin/env python3
"""The side repair of the output-only rules for test H5, chosen per model on the design split.

The output-only rules name no cause for a wrong side, so they receive the side repair that resolves the most failures
over ALL wrong-side failures of the design split (a tuned, and therefore strong, baseline). Per model:
  set         the design-split failures that the output-only rules with reference masks call wrong side (own mask
              on the twin's half)
  candidates  the three side repairs: Restate the side (`lw`, the wording chosen on the design split), Flip and check
              (`lf`, from the stored runs on the mirrored image of the side readout, mapped back, kept only if on the
              side given by the convention while the native output is not), Verify the side (`lv`, the mirrored box,
              taken only if the probe reads the organ inside it)
  best        most failures resolved (Dice >= 0.5); tie -> higher mean Dice; still tied -> Restate the side
Runs reuse the repair runs on the design split (results/repair/totalseg_c1_devb_<model>.jsonl) where a repair already
ran on a failure; the rest run here -> results/repair/h5side_totalseg_c1_devb_<model>.jsonl (resumable).
Usage: h5_side_best.py <model> [--dry]   |   h5_side_best.py --read  -> results/repair/h5side_devb.{json,md}
"""
import collections, json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix.scoring import dice

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
NAME = dict(MODELS)
COH = "totalseg_c1_devb"
OUT = P3 / "results/repair"
ARMS = ("lw", "lf", "lv")


def wrong_side(nm):
    S = json.loads((P3 / "results/stage/stage_c1.json").read_text())[nm]["cases"]
    return [f for f in S if f["output_half"] == -1]


def lw_choice():
    f = OUT / "devb_choices.json"
    if not f.exists():
        raise SystemExit("devb_choices.json missing: run tools/repair_read.py after the choosing runs")
    return json.loads(f.read_text())["choices"]["lw"]["choice"]


def have(key, w):
    """(key, arm) -> (dice, source) already available: the repair runs on the design split (where the repair variants
    are chosen), then this script's own records."""
    got = {}
    for fn, src in ((OUT / f"{COH}_{key}.jsonl", "choosing run"), (OUT / f"h5side_{COH}_{key}.jsonl", "h5 run")):
        if fn.exists():
            for l in fn.read_text().splitlines():
                r = json.loads(l)
                if (r["arm"] == "lw" and r["variant"] == w) or (r["arm"] == "lv"):
                    got[(r["key"], r["arm"])] = (r["dice"], src)
    return got


def lf_stored(key, f, coh):
    c = coh[f["key"]]
    z = np.load(P3 / f"results/laterality/masks/{key}/{f['key']}.npz")
    nat, flp = z["native"], z["flip"][:, ::-1]
    lab = TS.present(c["case_id"], c["z"], TS.PRESENTATION[key])[1]
    hu = TS.present_hu(c["case_id"], c["z"], TS.PRESENTATION[key])[0]
    m, _ = RP.image_midline(hu); s = RP.conv_sign(c["target"])
    pick = flp if (RP.half_lf(flp, m) * s == 1 and RP.half_lf(nat, m) * s != 1) else nat
    return float(dice(pick, lab == TS.label_id(c["target"])))


def run(key, dry):
    nm = NAME[key]
    w = lw_choice()
    fs = wrong_side(nm)
    got = have(key, w)
    todo = [(f, a) for f in fs for a in ("lw", "lv") if (f["key"], a) not in got]
    print(f"{nm}: {len(fs)} wrong-side failures (output-only); L-W wording {w}; reused {len(fs) * 2 - len(todo)}; "
          f"to run {collections.Counter(a for _, a in todo)}", flush=True)
    if dry or not todo:
        return
    import repair_run as RR
    model = RR.Model(key)
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{COH}.json").read_text())["cases"]}
    nat = {}
    for l in (P3 / f"results/laterality/{key}_{COH}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            nat[r["case"]["key"]] = r
    pm = np.load(OUT / f"probe_maps_{key}.npz")
    fo = OUT / f"h5side_{COH}_{key}.jsonl"
    for f, a in todo:
        k = f["key"]
        cs = RR.Case(coh[k], key, TS.PRESENTATION[key], nat[k], np.load(P3 / f"results/laterality/masks/{key}/{k}.npz")["native"], pm[k])
        t0 = time.time()
        mk, info = RR.arm_lw(model, cs, w) if a == "lw" else RR.arm_lv(model, cs)
        row = {"key": k, "arm": a, "variant": w if a == "lw" else "fixed", **RR.score(cs, mk), "issue": f["issue"],
               "native_dice": f["dice"], "info": {x: y for x, y in info.items() if x != "text"}, "secs": round(time.time() - t0, 1)}
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(k, a, round(row["dice"], 3), f"{row['secs']}s", flush=True)
    print(f"H5SIDE {key} complete", flush=True)


def read():
    w = lw_choice()
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{COH}.json").read_text())["cases"]}
    out, md = {}, ["# H5 baseline-chosen side repair (dev_b; development data)\n",
                   "Output-only \"wrong side\" has no cause; the baseline takes the side repair best on dev_b over all "
                   f"wrong-side failures. L-W wording {w}.\n",
                   "| model | wrong-side failures | L-W resolved | L-F resolved | L-V resolved | best | missing |", "|---|---|---|---|---|---|---|"]
    for key, nm in MODELS:
        fs = wrong_side(nm)
        got = have(key, w)
        d = {a: [] for a in ARMS}
        miss = 0
        for f in fs:
            for a in ("lw", "lv"):
                if (f["key"], a) in got:
                    d[a].append(got[(f["key"], a)][0])
                else:
                    miss += 1
            d["lf"].append(lf_stored(key, f, coh))
        res = {a: sum(x >= 0.5 for x in v) for a, v in d.items()}
        mean = {a: float(np.mean(v)) if v else 0.0 for a, v in d.items()}
        best = max(ARMS, key=lambda a: (res[a], round(mean[a], 6), a == "lw"))
        out[nm] = {"n": len(fs), "resolved": res, "mean_dice": mean, "best": best, "missing": miss}
        md.append(f"| {nm} | {len(fs)} | {res['lw']} | {res['lf']} | {res['lv']} | **{best.upper()}** | {miss} |")
    (OUT / "h5side_devb.json").write_text(json.dumps(out, indent=1))
    (OUT / "h5side_devb.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--read":
        read()
    else:
        run(sys.argv[1], "--dry" in sys.argv)
