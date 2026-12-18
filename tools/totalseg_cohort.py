#!/usr/bin/env python3
"""TotalSegmentator splits and the development survey cohort. Reads development scans only; the 109 scans of the
official test split are never opened. Split lists: splits/totalseg_split.json (development scans) and
splits/totalseg_test_ids.txt (test scans).

  index   per development scan and target: slices of largest and median area (>= MIN_PX pixels)
          -> data/totalseg_dev_index.json (resumable)
  build   the 1,830 development scans are split by a seeded permutation into two halves of 915: `dev_a` (the
          validation split) and `dev_b` (the design split). Then the development survey cohort: per target K scans
          from `dev_a` in seeded order, the largest-area slice, one case per query form (explicit, implicit).
          Quality filters: a scan is skipped for a target whose mask reaches within EDGE slices of either end of
          the volume (organ cut off by the scan's extent, or labels on padding), or whose chosen slice is less
          than MIN_BODY body tissue (HU > -500).
          -> cohorts/totalseg_dev.json (the split lists, the cases and the rejected scans)
The validation-split evaluation cohorts (tools/cohort_c1.py --deva) exclude every scan this cohort uses.

Usage: totalseg_cohort.py index [--workers 4] | build [--k 8]
"""
import argparse, hashlib, json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix.data import totalseg as TS

SEED, MIN_PX, EDGE, MIN_BODY = 20261031, 50, 3, 0.10
IDX = P3 / "data/totalseg_dev_index.json"


def dev_ids():
    sp = json.loads((P3 / "splits/totalseg_split.json").read_text())
    test = set((P3 / "splits/totalseg_test_ids.txt").read_text().split())
    dev = sorted(sp["dev"])
    assert not test & set(dev)
    return dev


def index_one(sid):
    lab = TS.labels(sid)
    return sid, {t: TS.slices_for(sid, t, MIN_PX, lab) for t in TS.TARGETS}


def index(workers):
    idx = json.loads(IDX.read_text()) if IDX.exists() else {}
    todo = [s for s in dev_ids() if s not in idx and (TS.ROOT / s / "labels.nii.gz").exists()]
    print(f"{len(todo)} development scans to index", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, (sid, d) in enumerate(ex.map(index_one, todo, chunksize=4), 1):
            idx[sid] = d
            if n % 100 == 0 or n == len(todo):
                IDX.parent.mkdir(exist_ok=True); IDX.write_text(json.dumps(idx))
                print(f"  {n}/{len(todo)}", flush=True)
    IDX.write_text(json.dumps(idx))
    have = {t: sum(bool(d[t]) for d in idx.values()) for t in TS.TARGETS}
    print(f"indexed {len(idx)}; scans containing each target: {have}")


def quality(sid, target, z):
    """Reason to skip (scan, target), or None: the target is cut off by the scan's extent (within EDGE slices of
    either end), or slice z is less than MIN_BODY body tissue (HU > -500)."""
    ct, lab = TS.volume(sid)
    zs = np.nonzero((lab == TS.label_id(target)).any((0, 1)))[0]
    if zs.min() < EDGE or zs.max() > lab.shape[2] - 1 - EDGE:
        return "cut off by the scan's extent"
    if (ct[:, :, z] > -500).mean() < MIN_BODY:
        return "slice mostly outside the body"
    return None


def build(k):
    idx = json.loads(IDX.read_text())
    dev = dev_ids()
    assert set(idx) == set(dev), f"index covers {len(idx)} of {len(dev)} development scans"
    perm = np.random.default_rng(SEED).permutation(len(dev))
    dev_a = sorted(dev[i] for i in perm[: len(dev) // 2]); dev_b = sorted(dev[i] for i in perm[len(dev) // 2:])
    rng = np.random.default_rng(SEED + 1)
    cases, short, rejected = [], {}, []
    for t, (explicit, implicit) in TS.TARGETS.items():
        pool = [s for s in dev_a if idx[s][t]]
        pick = []
        for sid in (rng.permutation(pool) if pool else []):
            why = quality(sid, t, idx[sid][t][0][1])
            if why:
                rejected.append({"case_id": str(sid), "target": t, "reason": why})
                continue
            pick.append(str(sid))
            if len(pick) == k:
                break
        pick = sorted(pick)
        if len(pick) < k:
            short[t] = len(pick)
        for sid in pick:
            cat, z, area = idx[sid][t][0]
            for form, q in (("explicit", explicit), ("implicit", implicit)):
                cases.append({"key": f"{sid}_{t}_{cat}_z{z:03d}_{form}", "case_id": sid, "domain": "totalseg",
                              "split": "dev_a", "target": t, "side": TS.SIDE[t], "category": cat, "z": z,
                              "area_px": area, "form": form, "query": q})
    out = {"seed": SEED, "k": k, "min_px": MIN_PX, "edge": EDGE, "min_body": MIN_BODY, "n_dev": len(dev),
           "dev_a": dev_a, "dev_b": dev_b, "targets_short_of_k": short, "rejected": rejected, "cases": cases}
    p = P3 / "cohorts/totalseg_dev.json"; p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f"{len(cases)} cases ({len(cases)//2} scan-target pairs x 2 query forms); dev_a {len(dev_a)}, dev_b {len(dev_b)};"
          f" rejected {len(rejected)}; short of k: {short}; sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("index", "build"))
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    index(a.workers) if a.cmd == "index" else build(a.k)
