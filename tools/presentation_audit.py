#!/usr/bin/env python3
"""Presentation audit on the design split: does the way the CT slice is presented to a model drive its failures?
It fixes each model's presentation, hard-coded afterwards as PRESENTATION in tracefix/data/totalseg.py.

Presentations, window × geometry:
  c1    the 3-window colour composite, the default (lung, mediastinal, soft tissue as R, G, B)
  soft  soft-tissue grey, W400 / L40, on all three channels
  mg3   MedGemma's documented CT encoding (MedGemma only, `run-extra`)
  native   the slice at its own size (≈255 × 265 px)
  crop512  body crop (HU > −500, 8 px margin), padded to a square, resized to 512 px (bicubic image, nearest labels)
P0 = c1 + native is the presentation of the host screen (survey.py <model> --cohort totalseg_hosts --native-only),
whose records are reused. Native runs only; Dice is scored in the presented frame. Cohort: 10 cases per target, a
seeded sample of the candidate hosts for planted faults (cohorts/totalseg_hosts.json, design split), explicit query.

  run M        model M on the audit cohort under the three other presentations -> results/presentation/<M>.jsonl
               (+ masks)
  run-extra M  model M under its extra presentations (EXTRA: mg3 + native for MedGemma), same outputs
  summary      per model × presentation: mean Dice, success rate (Dice >= 0.5), paired gain over P0 with a 95 %
               scan-level bootstrap interval, and the chosen presentation: the highest mean Dice among presentations
               whose gain interval lies above zero, else P0 -> results/presentation/summary.{md,json}
Usage: presentation_audit.py run <model> | run-extra <model> | summary
"""
import argparse, collections, json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 2 and sys.argv[2] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)                  # LENS runs only in its own environment
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from totalseg_cohort import SEED

OUT = P3 / "results/presentation"
WINDOWS = {"c1": TS.WINDOWS, "soft": ((400, 40),) * 3, "mg3": TS.PRESENT_WINDOWS["mg3"]}
PRESENTATIONS = ("c1+native", "soft+native", "c1+crop512", "soft+crop512")
NEW = PRESENTATIONS[1:]
EXTRA = {"medgemma": ("mg3+native",)}            # MedGemma's documented CT encoding, judged by the same rule
MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
PER_TARGET, MARGIN, SIZE = 10, 8, 512


def cohort():
    hosts = json.loads((P3 / "cohorts/totalseg_hosts.json").read_text())["cases"]
    rng, out = np.random.default_rng(SEED + 6), []
    for t in TS.TARGETS:
        cs = [c for c in hosts if c["target"] == t]
        keep = sorted(rng.choice(len(cs), min(PER_TARGET, len(cs)), replace=False).tolist())
        out += [cs[i] for i in keep]
    return out


def present(sid, z, target, presentation):
    """(rgb uint8, gt bool, label slice) in the presented frame."""
    window, geom = presentation.split("+")
    ct, lab = TS.volume(sid)
    hu, lb = TS.to_display(ct[:, :, z]), TS.to_display(lab[:, :, z]).astype(np.uint8)
    rgb = np.stack([(np.clip((hu - (l - w / 2)) / w, 0, 1) * 255).astype(np.uint8) for w, l in WINDOWS[window]], -1)
    if geom == "crop512":
        ys, xs = np.nonzero(hu > -500)
        h, w = hu.shape
        y0, y1 = max(0, ys.min() - MARGIN), min(h, ys.max() + MARGIN + 1)
        x0, x1 = max(0, xs.min() - MARGIN), min(w, xs.max() + MARGIN + 1)
        rgb, lb = rgb[y0:y1, x0:x1], lb[y0:y1, x0:x1]
        s = max(rgb.shape[:2])
        py, px = (s - rgb.shape[0]) // 2, (s - rgb.shape[1]) // 2
        sq, sl = np.zeros((s, s, 3), np.uint8), np.zeros((s, s), np.uint8)
        sq[py:py + rgb.shape[0], px:px + rgb.shape[1]] = rgb
        sl[py:py + lb.shape[0], px:px + lb.shape[1]] = lb
        rgb = np.asarray(Image.fromarray(sq).resize((SIZE, SIZE), Image.BICUBIC))
        lb = np.asarray(Image.fromarray(sl).resize((SIZE, SIZE), Image.NEAREST))
    return rgb, lb == TS.label_id(target), lb


def run(model, extra=False):
    from planted import load_model
    from tracefix import records as REC
    from tracefix.scoring import contralateral, dice, score_loc, score_mask
    m = load_model(model)
    W = REC.Writer(OUT / f"{model}.jsonl")
    MD = OUT / f"masks/{model}"; MD.mkdir(parents=True, exist_ok=True)
    for c in cohort():
        for p in (EXTRA.get(model, ()) if extra else NEW):
            key = f"{c['key']}__{p}"
            if W.has(key, "native"):
                continue
            t0 = time.time()
            rgb, gt, lb = present(c["case_id"], c["z"], c["target"], p)
            con = contralateral(c["target"])
            contra = np.isin(lb, [TS.label_id(t) for t in con]) if con else None
            o = m.native(Image.fromarray(rgb), query=c["query"])
            np.savez_compressed(MD / f"{key}.npz", native=o["mask_array"])
            case = {**c, "key": key, "host_key": c["key"], "presentation": p}
            W.write(REC.record(case, "native", m.name, reasoning=o["reasoning"], localisation=score_loc(o["localisation"], gt),
                               mask=score_mask(o["mask_array"], gt, contra), extra={"seconds": round(time.time() - t0, 1)}))
            print(key, round(dice(o["mask_array"], gt), 3), f"{time.time() - t0:.1f}s", flush=True)
    print(f"AUDIT {model} complete")


def boot_ci(diff, scans, n=4000, seed=0):
    by = collections.defaultdict(list)
    for d, s in zip(diff, scans):
        by[s].append(d)
    keys, rng = list(by), np.random.default_rng(seed)
    st = [np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(n)]
    return float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def summary():
    from tracefix import records as REC
    keys = {c["key"]: c for c in cohort()}
    out, md = {}, ["# Presentation audit (dev_b hosts, explicit query; development data)\n",
                   "Mean Dice and success (Dice ≥ 0.5) per presentation; gain = paired mean difference over the current "
                   "presentation (c1+native) with a 95 % scan-level bootstrap interval.\n"]
    for key, name in MODELS:
        p0 = {r["case"]["key"]: r["mask"]["dice"] for r in REC.read(P3 / f"results/survey/{key}_totalseg_hosts.jsonl")
              if r["condition"] == "native" and r["case"]["key"] in keys}
        f = OUT / f"{key}.jsonl"
        new = collections.defaultdict(dict)
        if f.exists():
            for r in REC.read(f):
                new[r["case"]["presentation"]][r["case"]["host_key"]] = r["mask"]["dice"]
        rows = {}
        for p in PRESENTATIONS + EXTRA.get(key, ()):
            d = p0 if p == "c1+native" else new.get(p, {})
            common = [k for k in keys if k in d and k in p0]
            if not common:
                continue
            v = np.array([d[k] for k in common]); v0 = np.array([p0[k] for k in common])
            row = {"n": len(common), "dice": round(float(v.mean()), 3), "success": round(float((v >= 0.5).mean()), 3)}
            if p != "c1+native":
                lo, hi = boot_ci(v - v0, [keys[k]["case_id"] for k in common])
                row.update(gain=round(float((v - v0).mean()), 3), ci=[round(lo, 3), round(hi, 3)])
            rows[p] = row
        # selection rule: the highest mean Dice among presentations whose paired gain interval lies above zero, else P0
        better = [p for p, r in rows.items() if r.get("ci", [0])[0] > 0]
        best = (max(better, key=lambda p: rows[p]["dice"]) if better else "c1+native",)
        per_t = {}
        for p in PRESENTATIONS:
            d = p0 if p == "c1+native" else new.get(p, {})
            for t in TS.TARGETS:
                vs = [d[k] for k, c in keys.items() if c["target"] == t and k in d]
                if vs:
                    per_t.setdefault(t, {})[p] = round(float(np.mean(vs)), 2)
        out[name] = {"presentations": rows, "chosen": best[0], "per_target": per_t}
        md.append(f"## {name} · chosen: **{best[0]}**\n")
        md.append("| presentation | n | mean Dice | success | gain over c1+native [95 % CI] |\n|---|---|---|---|---|")
        for p, r in rows.items():
            md.append(f"| {p} | {r['n']} | {r['dice']} | {r['success']} | " +
                      (f"{r['gain']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if "gain" in r else "–") + " |")
        md.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    (OUT / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "run-extra", "summary")); ap.add_argument("model", nargs="?")
    a = ap.parse_args()
    run(a.model) if a.cmd == "run" else run(a.model, extra=True) if a.cmd == "run-extra" else summary()
