#!/usr/bin/env python3
"""Localisation check, request following ("the box does not follow the request", L0) for the box models, on the native
failures of the design split's evaluation cohort.
Each failure slice is asked for up to 4 other labelled organs present on it (largest first, >= 200 px, organs with a
request wording in `QUERY` only). Per case: L0 = the box for the original request is closer to the model's own boxes
for the other requests (median centre distance) than to the requested organ's centroid. Per model: R^2 of box centre
on the requested organ's centroid over all requests, against a shuffled-request control (requests permuted within
each case; 95th percentile of 200 permutations).
Planted check: the original box replaced by the model's mean box over all requests must be flagged L0 (>= 75 %).
Post-hoc, descriptive: a specificity control (the failure box kept, the other boxes placed exactly on their organs,
as for a model that follows every request) and the follow rate, the share of the other requests whose box centre lies
nearest the organ asked for (among the requested organs and the target), with a scan-bootstrap CI and its chance
level. The per-case flag passes its planted check but fails the specificity control, so L0 is assigned per model,
from the follow rate.
Usage: loc_condition.py <medgemma|vr|medreasoner> | --read
       -> results/localisation/condition_<model>.jsonl, condition_c1.{json,md}
"""
import collections, json, pathlib, sys, time
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from c1b_read import frame

L, OUT = P3 / "results/laterality", P3 / "results/localisation"
NAME = {"medgemma": "MedGemma-4B", "vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B"}
QUERY = {"aorta": "the aorta", "colon": "the colon", "duodenum": "the duodenum", "esophagus": "the esophagus",
         "gallbladder": "the gallbladder", "heart": "the heart", "inferior_vena_cava": "the inferior vena cava",
         "kidney_left": "the left kidney", "kidney_right": "the right kidney", "liver": "the liver",
         "lung_lower_lobe_left": "the lower lobe of the left lung", "lung_lower_lobe_right": "the lower lobe of the right lung",
         "lung_middle_lobe_right": "the middle lobe of the right lung", "lung_upper_lobe_left": "the upper lobe of the left lung",
         "lung_upper_lobe_right": "the upper lobe of the right lung", "pancreas": "the pancreas", "small_bowel": "the small bowel",
         "spleen": "the spleen", "stomach": "the stomach", "urinary_bladder": "the urinary bladder"}


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def run(model):
    if model == "vr":
        from tracefix.adapters.vr import VisionReasonerStages as M
    else:
        from tracefix.adapters import hf_models as H
        M = H.MedGemmaStages if model == "medgemma" else H.MedReasonerStages
    cases = {c["key"]: c for c in json.loads((P3 / "cohorts/totalseg_c1_devb.json").read_text())["cases"]}
    dice = {b["key"]: b["dice"].get("native") for b in json.loads((L / "c1_totalseg_c1_devb.json").read_text())[NAME[model]]["battery"]}
    fo = OUT / f"condition_{model}.jsonl"
    done = {json.loads(l)["key"] for l in fo.read_text().splitlines()} if fo.exists() else set()
    m, pres = M(), TS.PRESENTATION[model]
    for k, c in cases.items():
        if (dice.get(k) or 0) >= 0.5 or k in done:
            continue
        t0 = time.time()
        rgb, _ = TS.present(c["case_id"], c["z"], pres)
        lab, _ = frame(c, pres, "native")
        names = TS.classes()
        present = sorted(((int((lab == i + 1).sum()), n) for i, n in enumerate(names) if n in QUERY and n != c["target"]),
                         reverse=True)
        reqs = [n for a, n in present if a >= 200][:4]
        img = Image.fromarray(rgb); row = {"key": k, "case_id": c["case_id"], "target": c["target"], "requests": {}}
        for n in reqs:
            o = m.native(img, QUERY[n])
            bx = o["localisation"]["boxes"]
            ys, xs = np.nonzero(lab == TS.label_id(n))
            row["requests"][n] = {"box": [float(v) for v in bx[0]] if bx else None, "centroid": [float(xs.mean()), float(ys.mean())]}
        ys, xs = np.nonzero(lab == TS.label_id(c["target"]))
        row["target_centroid"] = [float(xs.mean()), float(ys.mean())]
        row["secs"] = round(time.time() - t0, 1)
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(k, len(reqs), "requests", f"{row['secs']}s", flush=True)
    print(f"CONDITION {model} complete")


def flagged(own, others, req_centroid):
    d_req = np.linalg.norm(centre(own) - np.array(req_centroid))
    d_self = np.median([np.linalg.norm(centre(own) - centre(b)) for b in others])
    return bool(d_self < d_req)


def r2(pairs):
    if len(pairs) < 3:
        return None
    P = np.array([p for p, _ in pairs]); T = np.array([t for _, t in pairs])
    X = np.c_[np.ones(len(T)), T]
    res = P - X @ np.linalg.lstsq(X, P, rcond=None)[0]
    return float(1 - (res ** 2).sum() / ((P - P.mean(0)) ** 2).sum())


def read():
    rng = np.random.default_rng(0)
    out, md = {}, ["# Localisation · L0 target conditioning (C1 dev_b failures)\n"]
    for model, name in NAME.items():
        f = OUT / f"condition_{model}.jsonl"
        if not f.exists():
            continue
        recs = {}
        for l in (L / f"{model}_totalseg_c1_devb.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["condition"] == "native":
                recs[r["case"]["key"]] = r
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        flags, planted, pairs, groups = [], [], [], []
        null, follow = [], collections.defaultdict(list)                     # post-hoc, no pass criterion
        for r in rows:
            own = (recs[r["key"]]["localisation"].get("boxes") or [None])[0]
            others = [v["box"] for v in r["requests"].values() if v["box"]]
            if own is None or len(others) < 2:
                continue
            flags.append((r["case_id"], flagged(own, others, r["target_centroid"])))
            got = {n: v for n, v in r["requests"].items() if v["box"]}
            null.append(flagged(own, [list(v["centroid"]) * 2 for v in got.values()], r["target_centroid"]))
            cents = {n: np.array(v["centroid"]) for n, v in r["requests"].items()} | {"": np.array(r["target_centroid"])}
            follow[r["case_id"]] += [(min(cents, key=lambda k: np.linalg.norm(centre(v["box"]) - cents[k])) == n, 1 / len(cents))
                                     for n, v in got.items()]
            mean = list(np.mean([own] + others, axis=0))
            planted.append(flagged(mean, others, r["target_centroid"]))
            g = [(centre(own), r["target_centroid"])] + [(centre(v["box"]), v["centroid"]) for v in r["requests"].values() if v["box"]]
            groups.append(g); pairs += g
        real = r2(pairs)
        shuf = []
        for _ in range(200):
            sp = []
            for g in groups:
                perm = rng.permutation(len(g))
                sp += [(g[i][0], g[j][1]) for i, j in enumerate(perm)]
            shuf.append(r2(sp))
        nf = sum(x for _, x in flags)
        ids = sorted(follow)
        fr = float(np.mean([h for i in ids for h, _ in follow[i]]))
        bs = [np.mean([h for i in rng.choice(ids, len(ids)) for h, _ in follow[i]]) for _ in range(2000)]
        out[name] = {"cases": len(flags), "L0_flagged": nf, "planted_flagged": [int(sum(planted)), len(planted)],
                     "r2": real, "r2_shuffled_p95": float(np.percentile(shuf, 95)) if shuf else None,
                     "posthoc_null_flagged": [int(sum(null)), len(null)],
                     "follow_rate": [fr, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     "follow_chance": float(np.mean([c for i in ids for _, c in follow[i]]))}
        md.append(f"## {name}\n")
        md.append(f"- failures with ≥ 2 other requests: {len(flags)}; L0 (box follows its own other boxes more than the "
                  f"requested organ): {nf} = {nf / max(len(flags), 1):.0%}")
        pf = out[name]["planted_flagged"]
        md.append(f"- planted check (mean box): flagged {pf[0]}/{pf[1]} = {pf[0] / max(pf[1], 1):.0%} (required ≥ 75 %) "
                  f"{'✓' if pf[1] and pf[0] / pf[1] >= 0.75 else '✗'}")
        if real is not None:
            md.append(f"- R² of box centre on the requested organ's centroid: {real:.2f} (shuffled requests, 95th pct "
                      f"{out[name]['r2_shuffled_p95']:.2f})")
        pn, (f0, f1, f2) = out[name]["posthoc_null_flagged"], out[name]["follow_rate"]
        md.append(f"- *post-hoc specificity control (not a pass criterion)*: same failure box, other boxes placed exactly on "
                  f"their organs (a perfectly target-conditioned model) → flagged {pn[0]}/{pn[1]} = {pn[0] / max(pn[1], 1):.0%}")
        md.append(f"- *post-hoc*: other requests on the same slice whose box lands nearest the organ asked: {f0:.0%} "
                  f"[{f1:.0%}, {f2:.0%}] (chance {out[name]['follow_chance']:.0%})\n")
    (OUT / "condition_c1.json").write_text(json.dumps(out, indent=1))
    (OUT / "condition_c1.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--read":
        read()
    else:
        run(sys.argv[1])
