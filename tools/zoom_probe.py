#!/usr/bin/env python3
"""Zoom probe on the design split: do the models fail on small targets for lack of resolution or of recognition?

Cases: the presentation-audit cases (presentation_audit.cohort) whose target covers < 769 px on the slice (explicit
query). Oracle window centred on the box of the target's reference mask, side max(64, 2 x the larger side of that
box) px (at most the slice size), shifted to lie inside the slice, resized to 512 px (bicubic image, nearest
labels), in each model's chosen intensity window. Dice in the window frame, paired against the model's chosen
presentation (results/presentation/<M>.jsonl, or the host screen when the choice is c1+native). An upper bound:
location and side are given away.

  run M     -> results/zoom/<M>.jsonl (+ masks/<M>/<key>.npz)
  summary   per model: success and mean Dice, chosen presentation -> zoom, the paired gain in success with a 95 %
            scan-level bootstrap interval, and a reading: gain >= 0.25 resolution, < 0.10 recognition, else mixed
            -> results/zoom/summary.{md,json}
Usage: zoom_probe.py run <model> | summary
"""
import argparse, collections, json, os, pathlib, sys, time
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 2 and sys.argv[2] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
import presentation_audit as PA

OUT = P3 / "results/zoom"
SMALL, MIN_SIDE, SIZE = 769, 64, 512


def cases():
    return [c for c in PA.cohort() if c["area_px"] < SMALL]


def window_frame(sid, z, target, window):
    """(rgb 512, label slice 512, window box y0 y1 x0 x1) of the oracle zoom."""
    ct, lab = TS.volume(sid)
    hu, lb = TS.to_display(ct[:, :, z]), TS.to_display(lab[:, :, z]).astype(np.uint8)
    ys, xs = np.nonzero(lb == TS.label_id(target))
    h, w = hu.shape
    side = int(min(max(MIN_SIDE, 2 * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)), h, w))
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    y0 = int(np.clip(round(cy - side / 2), 0, h - side)); x0 = int(np.clip(round(cx - side / 2), 0, w - side))
    rgb = TS.window_rgb(hu[y0:y0 + side, x0:x0 + side], window)
    sl = lb[y0:y0 + side, x0:x0 + side]
    return (np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BICUBIC)),
            np.asarray(Image.fromarray(sl).resize((SIZE, SIZE), Image.NEAREST)), (y0, y0 + side, x0, x0 + side))


def run(model):
    from planted import load_model
    from tracefix import records as REC
    from tracefix.scoring import contralateral, dice, score_loc, score_mask
    m = load_model(model)
    win = TS.PRESENTATION[model].split("+")[0]
    W = REC.Writer(OUT / f"{model}.jsonl")
    MD = OUT / f"masks/{model}"; MD.mkdir(parents=True, exist_ok=True)
    for c in cases():
        key = f"{c['key']}__zoom"
        if W.has(key, "native"):
            continue
        t0 = time.time()
        rgb, lb, box = window_frame(c["case_id"], c["z"], c["target"], win)
        gt = lb == TS.label_id(c["target"])
        con = contralateral(c["target"])
        contra = np.isin(lb, [TS.label_id(t) for t in con]) if con else None
        o = m.native(Image.fromarray(rgb), query=c["query"])
        np.savez_compressed(MD / f"{key}.npz", native=o["mask_array"])
        case = {**c, "key": key, "host_key": c["key"], "presentation": f"{win}+zoom", "window_box": list(box)}
        W.write(REC.record(case, "native", m.name, reasoning=o["reasoning"], localisation=score_loc(o["localisation"], gt),
                           mask=score_mask(o["mask_array"], gt, contra), extra={"seconds": round(time.time() - t0, 1)}))
        print(key, round(dice(o["mask_array"], gt), 3), f"{time.time() - t0:.1f}s", flush=True)
    print(f"ZOOM {model} complete")


def summary():
    from tracefix import records as REC
    S = json.loads((P3 / "results/presentation/summary.json").read_text())
    keys = {c["key"]: c for c in cases()}
    out, md = {}, ["# Zoom probe (dev_b audit cases with target < 769 px, explicit query; development data)\n",
                   "Oracle window around the expert target, resized to 512 px, vs each model's chosen presentation. "
                   "Paired over the same cases; 95 % scan-level bootstrap. An upper bound (location and side given).\n",
                   "| model | n | success chosen → zoom | gain [95 % CI] | mean Dice chosen → zoom | reading |", "|---|---|---|---|---|---|"]
    for m, name in PA.MODELS:
        ch = S[name]["chosen"]
        if ch == "c1+native":
            base = {r["case"]["key"]: r["mask"]["dice"] for r in REC.read(P3 / f"results/survey/{m}_totalseg_hosts.jsonl")
                    if r["condition"] == "native" and r["case"]["key"] in keys}
        else:
            base = {r["case"]["host_key"]: r["mask"]["dice"] for r in REC.read(P3 / f"results/presentation/{m}.jsonl")
                    if r["case"]["presentation"] == ch and r["case"]["host_key"] in keys}
        f = OUT / f"{m}.jsonl"
        zm = {r["case"]["host_key"]: r["mask"]["dice"] for r in REC.read(f)} if f.exists() else {}
        common = [k for k in keys if k in base and k in zm]
        if not common:
            continue
        b, z = np.array([base[k] for k in common]), np.array([zm[k] for k in common])
        sb, sz = (b >= 0.5).astype(float), (z >= 0.5).astype(float)
        lo, hi = PA.boot_ci(sz - sb, [keys[k]["case_id"] for k in common])
        gain = float((sz - sb).mean())
        reading = "resolution (zoom repair candidate)" if gain >= 0.25 else "recognition (out of scope)" if gain < 0.10 else "mixed"
        per_t = collections.defaultdict(list)
        for k, v in zip(common, sz):
            per_t[keys[k]["target"]].append(v)
        out[name] = {"n": len(common), "success_chosen": float(sb.mean()), "success_zoom": float(sz.mean()), "gain": gain,
                     "ci": [lo, hi], "dice_chosen": float(b.mean()), "dice_zoom": float(z.mean()), "reading": reading,
                     "per_target_success_zoom": {t: float(np.mean(v)) for t, v in per_t.items()}}
        md.append(f"| {name} | {len(common)} | {sb.mean():.2f} → {sz.mean():.2f} | {gain:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                  f"{b.mean():.3f} → {z.mean():.3f} | {reading} |")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1)); (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "summary")); ap.add_argument("model", nargs="?")
    a = ap.parse_args()
    run(a.model) if a.cmd == "run" else summary()
