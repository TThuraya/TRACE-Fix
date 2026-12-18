#!/usr/bin/env python3
"""Localisation and mask checks by intervention: boxes passed to the model's own decoder for the box-model failures of
an evaluation cohort (default: the evaluation cohort of the design split), as classed by loc_geometry.py.
For every failure with an output, (c) the target's tight box (the true box of the mask check). For every failure the
geometry read did not put on the twin (L3, L4, box right / mask failed, L2, L2u), also:
  (a) the target's tight-box size at the model's own box centre      -> rescues if the issue is size (L3 / L4)
  (b) the model's own box size at the target's centre                 -> rescues if the issue is place (L2 / L2u)
For "box right, mask failed", the 27 nearby boxes of the mask check (the model's box with its centre shifted by -10,
0 or +10 % of its width and of its height, at scales 0.9, 1.0 and 1.1).
Point prompts (VisionReasoner one, MedReasoner two; MedGemma none) sit at the model's own box centre for (a), at the
target's interior point nearest its box centre for (b) and (c), and at the centre of each nearby box. Rescue =
Dice >= 0.5.
The read-out (--read), per model: the mask step (true box rescues or fails, per class; for "box right, mask failed":
M1 a nearby box works (limited by the prompt), else M2 if the true box fails too (limited by the decoder), else needs a
different box); the outcomes of (a) and (b) per class; the agreement of the geometry class with the intervention
where exactly one of (a), (b) rescues (required >= 75 %); rescue(a) - rescue(b) for the size and the place classes,
with a scan-bootstrap 95 % CI.
Usage: loc_intervene.py <medgemma|vr|medreasoner> | --read
       -> results/localisation/intervene_<model>.jsonl, intervene_c1.{json,md}
       [--cohort C] (e.g. the validation split's evaluation cohort): C's geometry read (with the size limits of the
       design split) and records; outputs intervene_<model>_C.jsonl, intervene_c1_C.{json,md}; the files of the
       design split stay untouched.
"""
import collections, json, pathlib, sys, time
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix.scoring import dice
from c1b_read import frame

L, OUT = P3 / "results/laterality", P3 / "results/localisation"
REF = "totalseg_c1_devb"
NAME = {"medgemma": "MedGemma-4B", "vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B"}
SIZE, PLACE = ("L3 too large", "L4 too small"), ("L2 other structure", "L2u unlabelled")


def clip(b, w, h):
    return [max(0, min(w - 1, b[0])), max(0, min(h - 1, b[1])), max(1, min(w, b[2])), max(1, min(h, b[3]))]


def centred(cx, cy, bw, bh):
    return [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]


def interior(gt, x, y):
    ys, xs = np.nonzero(gt)
    i = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
    return float(xs[i]), float(ys[i])


def run(model, C=REF):
    sfx = "" if C == REF else "_" + C
    if model == "vr":
        from tracefix.adapters.vr import VisionReasonerStages as M
    else:
        from tracefix.adapters import hf_models as H
        M = H.MedGemmaStages if model == "medgemma" else H.MedReasonerStages
    G = json.loads((OUT / f"geometry_c1{sfx}.json").read_text())[NAME[model]]
    cases = {c["key"]: c for c in json.loads((P3 / f"cohorts/{C}.json").read_text())["cases"]}
    recs = {}
    for l in (L / f"{model}_{C}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            recs[r["case"]["key"]] = r
    fo = OUT / f"intervene_{model}{sfx}.jsonl"
    done = {json.loads(l)["key"] for l in fo.read_text().splitlines()} if fo.exists() else set()
    m, pres = M(), TS.PRESENTATION[model]
    for f in G["cases"]:
        if f["class"] == "no output" or f["key"] in done:
            continue
        c = cases[f["key"]]; t0 = time.time()
        rgb, _ = TS.present(c["case_id"], c["z"], pres)
        lab, _ = frame(c, pres, "native")
        gt = lab == TS.label_id(c["target"]); h, w = gt.shape
        ys, xs = np.nonzero(gt); tb = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        ob = [float(v) for v in recs[f["key"]]["localisation"]["boxes"][0]]
        ocx, ocy = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
        tcx, tcy = interior(gt, (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2)
        ba = clip(centred(ocx, ocy, tb[2] - tb[0], tb[3] - tb[1]), w, h)
        bb = clip(centred(tcx, tcy, ob[2] - ob[0], ob[3] - ob[1]), w, h)
        img = Image.fromarray(rgb); row = {"key": f["key"], "case_id": c["case_id"], "target": c["target"], "class": f["class"]}
        def decode(b, px, py):
            pts = [[px, py]] if model == "vr" else [[px, py], [px, py]]
            o = m.with_action(img, [b], pts) if model == "vr" else m.with_action(img, b, pts if model == "medreasoner" else None)
            return float(dice(o["mask_array"], gt))
        arms = [("c", clip([float(v) for v in tb], w, h), (tcx, tcy))]                 # mask check: the true box
        if f["class"] in SIZE + PLACE + ("box right, mask failed",):
            arms += [("a", ba, (ocx, ocy)), ("b", bb, (tcx, tcy))]
        for tag, b, (px, py) in arms:
            row[f"dice_{tag}"] = decode(b, px, py); row[f"box_{tag}"] = [float(v) for v in b]
        if f["class"] == "box right, mask failed":                                     # bounded best-box search
            bw, bh = ob[2] - ob[0], ob[3] - ob[1]
            row["search"] = [decode(clip(centred(ocx + dx * bw, ocy + dy * bh, bw * s, bh * s), w, h), ocx + dx * bw, ocy + dy * bh)
                             for dx in (-0.1, 0.0, 0.1) for dy in (-0.1, 0.0, 0.1) for s in (0.9, 1.0, 1.1)]
        row["secs"] = round(time.time() - t0, 1)
        with open(fo, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f["key"], f["class"], {k: round(v, 3) for k, v in row.items() if k.startswith("dice_")}, f"{row['secs']}s", flush=True)
    print(f"INTERVENE {model} complete")


def read(C=REF):
    sfx = "" if C == REF else "_" + C
    rng = np.random.default_rng(0)
    out, md = {}, [f"# Localisation · size-or-place intervention (C1 {'dev_b' if C == REF else C})\n",
                   "(a) target's size at the model's own centre; (b) model's own size at the target's centre; rescue = Dice ≥ 0.5\n"]
    for model, name in NAME.items():
        f = OUT / f"intervene_{model}{sfx}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        by = collections.defaultdict(lambda: collections.Counter())
        agree, n1 = 0, 0
        mask = collections.Counter()
        for r in rows:
            tb_ok = r["dice_c"] >= 0.5
            if r["class"] == "box right, mask failed":
                best = max(r.get("search") or [0.0])
                mask["M1 a nearby plausible box works" if best >= 0.5 else ("M2 decoder-limited" if not tb_ok else "needs a different box")] += 1
            mask[("true box rescues" if tb_ok else "true box fails (decoder-limited)") + f" | {r['class']}"] += 1
        out_mask = dict(mask)
        for r in rows:
            if "dice_a" not in r:
                continue
            a, b = r["dice_a"] >= 0.5, r["dice_b"] >= 0.5
            by[r["class"]][("a" if a else "-") + ("b" if b else "-")] += 1
            if a != b and r["class"] in SIZE + PLACE:
                n1 += 1; agree += int((a and r["class"] in SIZE) or (b and r["class"] in PLACE))
        def diff(cls):
            sub = [r for r in rows if r["class"] in cls and "dice_a" in r]
            ids = sorted({r["case_id"] for r in sub})
            if not ids:
                return None
            byc = collections.defaultdict(list)
            for r in sub:
                byc[r["case_id"]].append((r["dice_a"] >= 0.5) - (r["dice_b"] >= 0.5))
            est = float(np.mean([x for v in byc.values() for x in v]))
            bs = [np.mean([x for i in rng.choice(ids, len(ids)) for x in byc[i]]) for _ in range(2000)]
            return [est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(sub)]
        out[name] = {"mask_step": out_mask, "outcomes": {k: dict(v) for k, v in by.items()}, "agreement": [agree, n1],
                     "size_a_minus_b": diff(SIZE), "place_a_minus_b": diff(PLACE)}
        md.append(f"## {name}\n")
        md.append("| geometry class | n | only (a) rescues | only (b) | both | neither |")
        md.append("|---|---|---|---|---|---|")
        for k, v in by.items():
            md.append(f"| {k} | {sum(v.values())} | {v['a-']} | {v['-b']} | {v['ab']} | {v['--']} |")
        gate = ("✓" if n1 and agree / n1 >= 0.75 else "✗") if n1 else "no discordant cases"
        md.append("\nMask step: " + "; ".join(f"{k} {v}" for k, v in sorted(out_mask.items())))
        md.append(f"\n- agreement where exactly one rescues: {agree}/{n1}" + (f" = {agree / n1:.0%} (required ≥ 75 %) {gate}" if n1 else ""))
        for lab_, d in (("size classes", out[name]["size_a_minus_b"]), ("place classes", out[name]["place_a_minus_b"])):
            if d:
                md.append(f"- {lab_}: rescue(a) − rescue(b) = {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] (n {d[3]})")
        md.append("")
    (OUT / f"intervene_c1{sfx}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"intervene_c1{sfx}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("what", help="medgemma | vr | medreasoner | --read")
    ap.add_argument("--cohort", default=REF)
    a, _ = ap.parse_known_args([x for x in sys.argv[1:] if x != "--read"] + (["read"] if "--read" in sys.argv else []))
    if a.what == "read":
        read(a.cohort)
    else:
        assert a.what in NAME, a.what
        run(a.what, a.cohort)
