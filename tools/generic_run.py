#!/usr/bin/env python3
"""The generic repairs, one round, on every failure of a cohort: self-consistency, re-run without repair, self-refine.

Per failure of the stage file (`--stage`):
  sc  self-consistency: N answers sampled at temperature 0.7 (top-p 1, top-k off) from the model's own prompt, with
      the seeds of Re-decode (`rd`), CRC32 of "<key>|rd|<i>". On the failures where Re-decode is the matched repair,
      its stored samples are reused, so the two repairs see the same answers and differ only in how they pick one.
      The majority image side wins, then the medoid answer of that side (`tracefix.generic.vote`).
      N = max(the matched repair's generations, 4): 4 on every failure, and also 8 on Re-decode's failures (the N
      chosen for Re-decode applies there)
  rr  re-run without repair: the first of those samples (the noise floor)
  sr  self-refine: one greedy second turn with the fixed prompt (`tracefix.generic.REFINE`)
No repair reads a reference mask or the display convention; Dice and the output's half relative to the reference are
computed afterwards, for scoring only.
Reads the cohort (cohorts/<cohort>.json), the native outputs and masks (results/laterality/), the probe maps and
Re-decode's stored samples (results/repair/). Writes results/repair/<cohort>_<model>_generic.jsonl (resumable per
key|arm|variant) and the masks results/repair/masks/<cohort>_<model>_generic/<key>.npz.
Usage: generic_run.py <model> [--arms sc,rr,sr] [--cohort totalseg_c1_devb] [--stage results/stage/stage_c1.json]
                      [--limit N] [--keys k1,k2] [--dry]
"""
import argparse, collections, json, os, pathlib, sys, time, zlib
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix.scoring import dice
from repair_run import Case, NAME, OUT, plan, score

N_FLOOR = 4
ALL_ARMS = {"ra", "rs", "rd", "lw", "lp", "lz", "lv", "mb", "pz"}


def counts(model, f):
    """Self-consistency sample counts for a failure: (4,), or (4, 8) where Re-decode (`rd`) is the matched repair."""
    return (N_FLOOR, 8) if any(t[1] == "rd" for t in plan(model, [f], ALL_ARMS)) else (N_FLOOR,)


def rd_samples(fo):
    """Re-decode's stored samples per key (its row of variant 8 keeps all 8): [(text, boxes, points)]."""
    out = {}
    if fo.exists():
        for l in fo.read_text().splitlines():
            r = json.loads(l)
            if r["arm"] == "rd" and r["variant"] == "8" and "info" in r:
                out[r["key"]] = [(t, s["box"], s["points"]) for t, s in zip(r["info"]["texts"], r["info"]["samples"])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(NAME)); ap.add_argument("--arms", default="sc,rr,sr")
    ap.add_argument("--cohort", default="totalseg_c1_devb"); ap.add_argument("--stage", default="results/stage/stage_c1.json")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--keys", default="", help="comma-separated failure keys (smoke tests)")
    a = ap.parse_args()
    key, nm, pres = a.model, NAME[a.model], TS.PRESENTATION[a.model]
    arms = a.arms.split(",")
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]}
    stage = json.loads((P3 / a.stage).read_text())[nm]["cases"]
    if a.keys:
        stage = [f for f in stage if f["key"] in a.keys.split(",")]
    if a.limit:
        stage = stage[:a.limit]
    nat = {}
    for l in (P3 / f"results/laterality/{key}_{a.cohort}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            nat[r["case"]["key"]] = r
    fo = OUT / f"{a.cohort}_{key}_generic.jsonl"
    done = set()
    if fo.exists():
        for l in fo.read_text().splitlines():
            r = json.loads(l); done.add((r["key"], r["arm"], r["variant"]))
    want = lambda f: [(arm, v) for arm in arms for v in ([str(n) for n in counts(key, f)] if arm == "sc" else ["1"])
                      if (f["key"], arm, v) not in done]
    todo = [f for f in stage if want(f)]
    rds = rd_samples(OUT / f"{a.cohort}_{key}.jsonl")
    gens = sum((max(counts(key, f)) - (len(rds.get(f["key"], [])) if key in ("vr", "medreasoner") else 0)
                if {"sc", "rr"} & set(arms) else 0) + ("sr" in arms) for f in todo)
    print(f"{nm}: {len(todo)} failures; arms {arms}; sample counts {collections.Counter(counts(key, f) for f in todo)}; "
          f"R-D samples reused for {sum(f['key'] in rds for f in todo)}; generations to run {gens}", flush=True)
    if a.dry or not todo:
        return
    from repair_run import Model
    from tracefix import generic as GN
    G = Model(key)
    md = OUT / f"masks/{a.cohort}_{key}_generic"; md.mkdir(parents=True, exist_ok=True)
    pm = np.load(OUT / f"probe_maps_{key}.npz")
    for f in todo:
        k = f["key"]
        cs = Case(coh[k], key, pres, nat[k], np.load(P3 / f"results/laterality/masks/{key}/{k}.npz")["native"], pm[k])
        q = cs.c["query"]
        t0 = time.time()
        rows, mk_out = [], {}
        todo_k = want(f)
        if any(arm in ("sc", "rr") for arm, _ in todo_k):
            ns = counts(key, f)
            outs, reused = [], 0
            for i in range(max(ns)):
                prev = rds.get(k, [])
                if key in ("vr", "medreasoner") and i < len(prev):
                    txt, bx, pts = prev[i]
                    o = {"text": txt, "boxes": bx[:1], "points": (pts[:1] if key == "vr" else pts)}
                    o["mask"] = GN._decode_answer(G, cs.img, o["boxes"], o["points"]); reused += 1
                else:
                    o = GN.sample(G, cs.img, q, zlib.crc32(f"{k}|rd|{i}".encode()))
                outs.append(o)
            if ("rr", "1") in todo_k:
                rows.append({"arm": "rr", "variant": "1", **score(cs, outs[0]["mask"]),
                             "info": {"text": outs[0]["text"], "box": outs[0]["boxes"][:1], "seed_i": 0, "reused": reused > 0,
                                      "n_gen": 1, "n_dec": 0 if key == "lens" else 1}})
                mk_out["rr_1"] = outs[0]["mask"]
            for n in ns:
                if ("sc", str(n)) not in todo_k:
                    continue
                j, sides = GN.vote(outs[:n], cs.mid, cs.W, by_mask=(key == "lens"))
                rows.append({"arm": "sc", "variant": str(n), **score(cs, outs[j]["mask"]),
                             "info": {"chosen": j, "sides": sides, "boxes": [o["boxes"][:1] for o in outs[:n]],
                                      "dice_each": [round(float(dice(o["mask"], cs.gt)), 4) for o in outs[:n]],
                                      "reused": reused, "n_gen": n, "n_dec": 0 if key == "lens" else n,
                                      **({"texts": [o["text"] for o in outs[:n]]} if n == max(ns) else {})}})
                mk_out[f"sc_{n}"] = outs[j]["mask"]
        if ("sr", "1") in todo_k:
            own = (cs.nat.get("reasoning") or {}).get("full") or ""
            o = GN.refine(G, cs.img, q, [own])
            rows.append({"arm": "sr", "variant": "1", **score(cs, o["mask"]),
                         "info": {"text": o["text"], "box": o["boxes"][:1], "own_chars": len(own), "n_gen": 1,
                                  "n_dec": 0 if key == "lens" else 1}})
            mk_out["sr_1"] = o["mask"]
        secs = round(time.time() - t0, 1)
        prev = dict(np.load(md / f"{k}.npz")) if (md / f"{k}.npz").exists() else {}
        np.savez_compressed(md / f"{k}.npz", **prev, **mk_out)
        with open(fo, "a") as fh:
            for r in rows:
                fh.write(json.dumps({"key": k, "target": f["target"], "issue": f["issue"], "stage": f["stage"], **r,
                                     "native_dice": f["dice"], "midline": [cs.mid, cs.mid_src], "secs": secs}) + "\n")
        print(k, {f"{r['arm']}_{r['variant']}": round(r["dice"], 3) for r in rows}, f"{secs}s", flush=True)
    print(f"GENERIC {key} {a.cohort} complete", flush=True)


if __name__ == "__main__":
    main()
