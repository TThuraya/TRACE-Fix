#!/usr/bin/env python3
"""Cohort B (`totalseg_b`): a larger survey cohort on `dev_a` (the validation split), restricted to large targets.

Targets: the eight large structures below, those on which at least one model succeeded in the presentation audit.
A scan is eligible for a target when the target is not cut off by the scan's z-extent (EDGE-slice margin) and has
>= 3 eligible slices: target area >= MIN_AREA px and >= MIN_BODY of the slice body (HU > -500). MIN_AREA = 769 px
(about 1.1 % of the slice) is the median target area of the presentation-audit cases; below it the four models
succeed in 0 to 13 % of cases. 30 scans per target in seeded order (SEED + 20). Three slices per scan at positions
round((n - 1) * {1/6, 1/2, 5/6}) of the sorted eligible slices; explicit query on all three, implicit on the middle.
-> cohorts/totalseg_b.json. The validation-split evaluation cohorts (tools/cohort_c1.py --deva) exclude its scans.
Usage: cohort_b.py [--k 30]
"""
import argparse, hashlib, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from totalseg_cohort import SEED, EDGE, MIN_BODY

TARGETS_B = ("liver", "spleen", "stomach", "urinary_bladder", "kidney_left", "kidney_right",
             "lung_upper_lobe_left", "lung_upper_lobe_right")
MIN_AREA, POS = 769, (("lo", 1 / 6), ("mid", 1 / 2), ("hi", 5 / 6))


def pick(sid, target):
    """(slices [(pos, z, area)], reason or None)."""
    lab = TS.labels(sid)
    m = lab == TS.label_id(target)
    zs = np.nonzero(m.any((0, 1)))[0]
    if zs.size == 0:
        return None, "absent"
    if zs.min() < EDGE or zs.max() > lab.shape[2] - 1 - EDGE:
        return None, "cut off by the scan's extent"
    area = m.sum((0, 1))
    cand = [int(z) for z in np.nonzero(area >= MIN_AREA)[0]]
    if len(cand) < 3:
        return None, f"fewer than 3 slices >= {MIN_AREA} px"
    ct = TS.volume(sid)[0]
    elig = [z for z in cand if (ct[:, :, z] > -500).mean() >= MIN_BODY]
    if len(elig) < 3:
        return None, "fewer than 3 slices with enough body"
    return [(p, elig[int(round((len(elig) - 1) * f))], int(area[elig[int(round((len(elig) - 1) * f))]])) for p, f in POS], None


def build(k):
    coh = json.loads((P3 / "cohorts/totalseg_dev.json").read_text())
    dev_a = coh["dev_a"]
    test = set((P3 / "splits/totalseg_test_ids.txt").read_text().split())
    assert not test & set(dev_a)
    idx = json.loads((P3 / "data/totalseg_dev_index.json").read_text())
    rng = np.random.default_rng(SEED + 20)
    cases, short, rejected = [], {}, []
    for t in TARGETS_B:
        explicit, implicit = TS.TARGETS[t]
        pool = [s for s in dev_a if idx[s][t] and idx[s][t][0][2] >= MIN_AREA]     # the largest slice can qualify
        got = 0
        for sid in rng.permutation(pool):
            sid = str(sid)
            sl, why = pick(sid, t)
            if why:
                rejected.append({"case_id": sid, "target": t, "reason": why}); continue
            for pos, z, area in sl:
                forms = (("explicit", explicit), ("implicit", implicit)) if pos == "mid" else (("explicit", explicit),)
                for form, q in forms:
                    cases.append({"key": f"{sid}_{t}_{pos}_z{z:03d}_{form}", "case_id": sid, "domain": "totalseg",
                                  "split": "dev_a", "target": t, "side": TS.SIDE[t], "category": pos, "z": z,
                                  "area_px": area, "form": form, "query": q})
            got += 1
            print(f"{t}: {got}/{k} {sid}", flush=True)
            if got == k:
                break
        if got < k:
            short[t] = got
    out = {"seed": SEED + 20, "k": k, "min_area": MIN_AREA, "edge": EDGE, "min_body": MIN_BODY, "targets": TARGETS_B,
           "positions": POS, "note": "survey cohort", "targets_short_of_k": short, "rejected": rejected, "cases": cases}
    p = P3 / "cohorts/totalseg_b.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"{len(cases)} cases; scans per target {k}; rejected {len(rejected)}; short {short}; "
          f"sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=30)
    build(ap.parse_args().k)
