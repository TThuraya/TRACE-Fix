#!/usr/bin/env python3
"""Planted faults on the design split: a fault of known stage is planted into cases that the model gets right.

Development data; the test split is never read. Faults (`tracefix/faults.py`): F2 perception, F4 reasoning
(VisionReasoner, MedReasoner; targets off the image centre), F5-miss and F5-extent localisation, F6 mask.
  hosts     design-split scans NOT in the perception probe cohort (`totalseg_probe_devb`), per target k scans that
            pass the quality filters of `tools/totalseg_cohort.py`, the largest-area slice, explicit request
            -> cohorts/totalseg_hosts.json (same case format as the survey). Step 1 is
            `survey.py <model> --cohort totalseg_hosts --native-only`; hosts the model segments (Dice >= 0.5) are
            eligible.
  sigma M   the F6 operator for the decoder of model M, chosen BEFORE any attribution is scored: the first candidate
            in F6_LADDER at which the true-box Dice falls below TAU_MASK on >= 90 % of eligible hosts (none: F6 is
            not planted for M) -> results/planted/<M>_f6_sigma.json
  run M     every applicable fault on up to --max-hosts eligible hosts (seeded sample); per fault the runs the stage
            tests need: native, the oracle rationale (VisionReasoner, MedReasoner) and the true box, each under the
            fault where it acts (F2: every language-model call; F4: the native run, given the forced rationale; F5:
            every box the model emits, not the true box; LENS, which emits no box: the box of its own mask from the
            survey, transformed; F6: every decoder call) -> results/planted/<M>.jsonl (+ masks; resumable)
Usage: planted.py hosts [--k 20] | sigma <model> | run <model> [--max-hosts 40]
"""
import argparse, hashlib, json, os, pathlib, sys, time, zlib
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 2 and sys.argv[2] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)                  # LENS runs only in its own environment
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from totalseg_cohort import quality, SEED

HOSTS = P3 / "cohorts/totalseg_hosts.json"
OUT = P3 / "results/planted"
F6_LADDER = (("noise", 0.1), ("noise", 0.2), ("noise", 0.4), ("noise", 0.8), ("shuffle", None))   # tried in this order
TAU_MASK, ELIGIBLE = 0.5, 0.5
FAULTS = {"vr": ("F2", "F4", "F5-miss", "F5-extent", "F6"), "medreasoner": ("F2", "F4", "F5-miss", "F5-extent", "F6"),
          "lens": ("F2", "F5-miss", "F5-extent", "F6"), "medgemma": ("F2", "F5-miss", "F5-extent", "F6")}
REASONING = {"vr", "medreasoner"}


def load_model(model):
    if model == "vr":
        from tracefix.adapters.vr import VisionReasonerStages as M
    elif model == "lens":
        from tracefix.adapters.lens import LENSStages as M
    elif model == "medreasoner":
        from tracefix.adapters.hf_models import MedReasonerStages as M
    else:
        from tracefix.adapters.hf_models import MedGemmaStages as M
    return M()


def eligible(model, max_hosts=0):
    """Hosts the unfaulted model segments (native Dice >= 0.5), in cohort order; a seeded sample if capped."""
    from tracefix import records as REC
    nat = {r["case"]["key"]: r["mask"]["dice"] for r in REC.read(P3 / f"results/survey/{model}_totalseg_hosts.jsonl")
           if r["condition"] == "native"}
    cases = [c for c in json.loads(HOSTS.read_text())["cases"] if nat.get(c["key"], 0) >= ELIGIBLE]
    if max_hosts and len(cases) > max_hosts:
        keep = set(np.random.default_rng(SEED + 5).choice(len(cases), max_hosts, replace=False).tolist())
        cases = [c for i, c in enumerate(cases) if i in keep]
    return cases


def gt_action(m, model, img, gt):
    from tracefix import oracle as OR
    box = OR.box(gt)
    if model == "vr":
        return m.with_action(img, [box], [OR.interior_point(gt)])
    if model == "medreasoner":
        return m.with_action(img, box, OR.two_interior_points(gt))
    return m.with_action(img, box)


def seed_of(key):
    return SEED + zlib.crc32(key.encode()) % 100000


def sigma(model):
    from tracefix import faults as FA
    from tracefix.scoring import dice
    m, cases = load_model(model), eligible(model)
    res, chosen = {}, None
    for op in F6_LADDER:
        d = []
        for c in cases:
            rgb, gt = TS.render(c["case_id"], c["z"], c["target"])
            with FA.decoder(m, op, seed_of(c["key"])):
                d.append(dice(gt_action(m, model, Image.fromarray(rgb), gt)["mask_array"], gt))
        name = f"{op[0]}:{op[1]}"
        res[name] = {"n": len(d), "share_below_tau": float(np.mean(np.array(d) < TAU_MASK)), "median_dice": float(np.median(d))}
        print(f"{model} F6 {name}: true-box Dice < {TAU_MASK} on {res[name]['share_below_tau']:.2f} of {len(d)} hosts", flush=True)
        if res[name]["share_below_tau"] >= 0.9:
            chosen = list(op)
            break
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{model}_f6_sigma.json").write_text(json.dumps({"model": model, "rule": "first operator in the noise ladder with true-box Dice < tau on >= 90 % of eligible hosts",
                                                            "tried": res, "chosen": chosen}, indent=1))
    print(f"{model}: F6 operator = {chosen}")


def flipped_rationale(gt, name):
    """The oracle rationale with the target's image side flipped: the F4 forced rationale."""
    from tracefix import oracle as OR
    text, d = OR.rationale_target(gt, name)
    other = "right" if d["side"] == "left" else "left"
    return text.replace(f"{d['vertical']} {d['side']} part", f"{d['vertical']} {other} part")


def run(model, max_hosts):
    from tracefix import faults as FA, oracle as OR, records as REC
    from tracefix.scoring import contra_mask, score_loc, score_mask, dice
    from survey_claims import true_side
    sg = json.loads((OUT / f"{model}_f6_sigma.json").read_text())["chosen"]
    m = load_model(model)
    W = REC.Writer(OUT / f"{model}.jsonl")
    MD = OUT / f"masks/{model}"; MD.mkdir(parents=True, exist_ok=True)
    cases = eligible(model, max_hosts)
    print(f"{model}: {len(cases)} eligible hosts; F6 operator {sg}", flush=True)
    for c in cases:
        rgb, gt = TS.render(c["case_id"], c["z"], c["target"]); img = Image.fromarray(rgb)
        q, name, contra = c["query"], TS.TARGETS[c["target"]][0], contra_mask(c)
        oracle_text = OR.rationale_target(gt, name)[0]
        for fault in FAULTS[model]:
            key = f"{c['key']}__{fault}"
            if W.has(key, "native") or (fault == "F6" and sg is None) or (fault == "F4" and true_side(gt) is None):
                continue
            t0, out = time.time(), {}
            if fault == "F2":
                with FA.perception(m, gt, rgb):
                    out["native"] = m.native(img, query=q)
                    if model in REASONING:
                        out["swap:reasoning:oracle"] = m.with_rationale(img, oracle_text, query=q)
                out["swap:localisation:gt_box"] = gt_action(m, model, img, gt)
            elif fault == "F4":
                out["native"] = m.with_rationale(img, flipped_rationale(gt, name), query=q)
                out["swap:reasoning:oracle"] = m.with_rationale(img, oracle_text, query=q)
                out["swap:localisation:gt_box"] = gt_action(m, model, img, gt)
            elif fault.startswith("F5"):
                kind = fault.split("-")[1]
                if model == "lens":                      # no box action: the box of its own mask, transformed
                    own = np.load(P3 / f"results/survey/masks/lens/{c['key']}.npz")["native"]
                    out["native"] = m.with_action(img, [int(round(v)) for v in FA.transform_box(OR.box(own), *img.size, kind)])
                else:
                    with FA.action(m, kind):
                        out["native"] = m.native(img, query=q)
                        if model in REASONING:
                            out["swap:reasoning:oracle"] = m.with_rationale(img, oracle_text, query=q)
                out["swap:localisation:gt_box"] = gt_action(m, model, img, gt)
            else:                                        # F6
                with FA.decoder(m, tuple(sg), seed_of(c["key"])):
                    out["native"] = m.native(img, query=q)
                    if model in REASONING:
                        out["swap:reasoning:oracle"] = m.with_rationale(img, oracle_text, query=q)
                    out["swap:localisation:gt_box"] = gt_action(m, model, img, gt)
            sec = round(time.time() - t0, 1)
            case = {**c, "key": key, "host_key": c["key"], "fault": fault}
            np.savez_compressed(MD / f"{key}.npz", **{k.replace(":", "__"): o["mask_array"] for k, o in out.items()})
            for cond, o in out.items():
                W.write(REC.record(case, cond, m.name, reasoning=o["reasoning"], localisation=score_loc(o["localisation"], gt),
                                   mask=score_mask(o["mask_array"], gt, contra), extra={"seconds": sec} if cond == "native" else None))
            print(key, {k: round(dice(o["mask_array"], gt), 3) for k, o in out.items()}, f"{sec}s", flush=True)
    print(f"PLANTED {model} complete")


def hosts(k):
    dev = json.loads((P3 / "cohorts/totalseg_dev.json").read_text())
    idx = json.loads((P3 / "data/totalseg_dev_index.json").read_text())
    probe = {r["case_id"] for r in json.loads((P3 / "cohorts/totalseg_probe_devb.json").read_text())["slices"]}
    pool_b = [s for s in dev["dev_b"] if s not in probe]
    rng = np.random.default_rng(SEED + 4)
    cases, short, rejected = [], {}, 0
    for t, (explicit, _) in TS.TARGETS.items():
        pick = []
        for sid in rng.permutation([s for s in pool_b if idx[s][t]]):
            if quality(str(sid), t, idx[sid][t][0][1]):
                rejected += 1
                continue
            pick.append(str(sid))
            if len(pick) == k:
                break
        if len(pick) < k:
            short[t] = len(pick)
        for sid in sorted(pick):
            cat, z, area = idx[sid][t][0]
            cases.append({"key": f"{sid}_{t}_{cat}_z{z:03d}_explicit", "case_id": sid, "domain": "totalseg", "split": "dev_b",
                          "target": t, "side": TS.SIDE[t], "category": cat, "z": z, "area_px": area, "form": "explicit",
                          "query": explicit})
    HOSTS.write_text(json.dumps({"seed": SEED + 4, "k": k, "excluded": "dev_b scans in the perception probe cohort",
                                 "n_pool": len(pool_b), "short_of_k": short, "rejected": rejected, "cases": cases}, indent=1))
    print(f"{len(cases)} host cases from {len({c['case_id'] for c in cases})} dev_b scans (pool {len(pool_b)}, probe scans "
          f"excluded); rejected {rejected}; short of k: {short}; sha256 {hashlib.sha256(HOSTS.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("hosts", "sigma", "run")); ap.add_argument("model", nargs="?")
    ap.add_argument("--k", type=int, default=20); ap.add_argument("--max-hosts", type=int, default=40)
    a = ap.parse_args()
    {"hosts": lambda: hosts(a.k), "sigma": lambda: sigma(a.model), "run": lambda: run(a.model, a.max_hosts)}[a.cmd]()
