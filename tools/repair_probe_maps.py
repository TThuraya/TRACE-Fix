#!/usr/bin/env python3
"""Per-case token maps of the model's own organ probe: the label-free evidence for Move the box (`lp`), Verify the side
(`lv`) and the label-free perception and place checks.

The probes are those of the perception check (`perception_probe.read_b`: fitted on the train fold of the design-split
probe cohort, in the model's presentation), applied to the merged-token features of the design split's evaluation
cohort (`surveyC1_merged`). Logits (w.x + b); 0 = probability 0.5. Grid row-major, laid uniformly over the whole image
(`cell_counts`). A regression check requires the maps to reproduce the cohort's stored top-3 read
(results/survey/perception_<model>_<cohort>.json) and prints a warning if they do not.
Usage: repair_probe_maps.py <model|all>
       ->  results/repair/probe_maps_<model>.npz {key: [gh, gw] logits of the target's organ}
       [--cohort C] (e.g. the validation split's evaluation cohort): the same design-split probes on C's features
       (survey_C_merged) -> probe_maps_<model>_C.npz; the regression check reproduces C's top-3 read
       (perception_<model>_C.json)
"""
import argparse
import json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
import perception_probe as PP
from tracefix.data import totalseg as TS


def fit(model):
    sys.path.insert(0, str(PP.P2T)); from linear_probe import Probe
    pres = TS.PRESENTATION[model]
    fold = {r["key"]: r["fold"] for r in json.loads(PP.PROBE_COH.read_text())["slices"]}
    sl = PP.slices(P3 / f"features/{model}/{'probe' if pres == 'c1+native' else 'probeB'}_{PP.READ}.npz")
    tr = [k for k in sl if fold[k] == "train"]
    Xtr, Ytr = np.concatenate([sl[k][0] for k in tr]), np.concatenate([sl[k][1] for k in tr])
    return {o: Probe().fit(Xtr[None], Ytr[None, :, oi]) for oi, o in enumerate(PP.ORGANS)}


REF = "totalseg_c1_devb"


def main(model, C=REF):
    probes = fit(model)
    sv = PP.slices(P3 / f"features/{model}/{'surveyC1' if C == REF else 'survey_' + C}_{PP.READ}.npz")
    out, chk = {}, []
    for c in json.loads((P3 / f"cohorts/{C}.json").read_text())["cases"]:
        xs, _, (gh, gw) = sv[f"{c['case_id']}_z{c['z']:03d}"]
        s = probes[PP.ORGAN_OF[c["target"]]].scores(xs[None])[0]
        out[c["key"]] = s.reshape(gh, gw).astype(np.float32)
        # regression check: the stored top-3 read must be reproduced from these maps
        _, per_t = PP.labels(c["case_id"], c["z"], (gh, gw), TS.PRESENTATION[model])
        own = per_t[c["target"]] > 0
        twin = np.zeros_like(own)
        for t in TS.TARGETS:
            if PP.ORGAN_OF[t] == PP.ORGAN_OF[c["target"]] and t != c["target"]:
                twin |= per_t[t] > 0
        order = np.argsort(np.where(own | (~own & ~twin), s, -np.inf))[::-1]
        chk.append((c["key"], bool(own[order[:3]].any())))
    frozen = json.loads((P3 / f"results/survey/perception_{model}_{C}.json").read_text())["cases"]
    agree = sum(frozen[k]["top3"] == v for k, v in chk if k in frozen)
    print(f"{model}: {len(out)} maps; frozen top-3 read reproduced {agree}/{len(chk)}")
    if agree != len(chk):
        print(f"WARNING {model}: probe maps do not reproduce the top-3 read in {len(chk) - agree} cases", flush=True)
    np.savez_compressed(P3 / f"results/repair/probe_maps_{model}{'' if C == REF else '_' + C}.npz", **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--cohort", default=REF)
    a = ap.parse_args()
    for m in (("medgemma", "lens", "vr", "medreasoner") if a.model == "all" else (a.model,)):
        main(m, a.cohort)
