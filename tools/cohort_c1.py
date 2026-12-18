#!/usr/bin/env python3
"""Evaluation cohorts (`totalseg_c1_<split>`): six structures that have a twin across the spine, one slice per scan.

Targets: the two paired organs (kidneys, upper lung lobes) and the unpaired mirror pair liver / spleen, which occupy
each other's place in a mirrored image. A scan is eligible for a target when the target is not cut off by the scan's
z-extent (EDGE-slice margin) and at least one slice has target area >= MIN_AREA px, the twin present (>= TWIN_MIN
px) and >= MIN_BODY of the slice body (HU > -500). The twin must be present because a request for the twin on a
slice without it has no correct answer. The case is the middle of those slices, with the explicit query. Each case
also carries its TWIN (the opposite-side organ, or liver <-> spleen) and the twin's explicit query, for the qswap
condition of the side readout.
  default   design split: 30 `dev_b` scans per target in seeded order (SEED + 30) -> cohorts/totalseg_c1_devb.json,
            the reference cohort whose thresholds are reused on the other splits
  --fresh   the paired organs only, on `dev_b` scans NOT in totalseg_c1_devb, seed SEED + 31, same rule
            -> cohorts/totalseg_c1fresh_devb.json (a fresh cohort that tests, on new scans, the repair effects
            predicted from totalseg_c1_devb)
  --deva, --deva2
            validation split: the same rule and targets on `dev_a` scans used by no earlier cohort (every scan in
            cohorts/*.json is excluded), seed SEED + 32 / SEED + 33 -> cohorts/totalseg_c1_deva{,2}.json; each is
            built once. deva2 holds extra VisionReasoner cases that host the planted sentences of H3 and H3b and is
            disjoint from deva.
  --test    the same rule on the 109 test scans, EVERY eligible scan per target (no cap), seed SEED + 34 (order
            only) -> cohorts/totalseg_c1_test.json; built once, since the test split is evaluated once.
Usage: cohort_c1.py [--k 30] [--fresh | --deva | --deva2 | --test]
"""
import argparse, hashlib, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from totalseg_cohort import SEED, EDGE, MIN_BODY
from cohort_b import MIN_AREA

TWIN_MIN = 200

TWIN = {"kidney_left": "kidney_right", "kidney_right": "kidney_left",
        "lung_upper_lobe_left": "lung_upper_lobe_right", "lung_upper_lobe_right": "lung_upper_lobe_left",
        "liver": "spleen", "spleen": "liver"}


def pick_c1(sid, target, twin):
    """(z, area) of the middle slice where the target is eligible and the twin present, or (None, reason)."""
    lab = TS.labels(sid)
    m, mt = lab == TS.label_id(target), lab == TS.label_id(twin)
    zs = np.nonzero(m.any((0, 1)))[0]
    if zs.size == 0:
        return None, "absent"
    if zs.min() < EDGE or zs.max() > lab.shape[2] - 1 - EDGE:
        return None, "cut off by the scan's extent"
    area, tarea = m.sum((0, 1)), mt.sum((0, 1))
    cand = [int(z) for z in np.nonzero((area >= MIN_AREA) & (tarea >= TWIN_MIN))[0]]
    if not cand:
        return None, f"no slice with target >= {MIN_AREA} px and twin >= {TWIN_MIN} px"
    ct = TS.volume(sid)[0]
    elig = [z for z in cand if (ct[:, :, z] > -500).mean() >= MIN_BODY]
    if not elig:
        return None, "no such slice with enough body"
    z = elig[(len(elig) - 1) // 2]
    return (z, int(area[z])), None


def build(k, fresh=False, deva=0):
    coh = json.loads((P3 / "cohorts/totalseg_dev.json").read_text())
    split = "dev_a" if deva else "dev_b"
    dev_b = coh[split]                                   # the pool (dev_a for --deva / --deva2)
    test = set((P3 / "splits/totalseg_test_ids.txt").read_text().split())
    assert not test & set(coh["dev_b"]) and not set(coh["dev_b"]) & set(coh["dev_a"]) and not test & set(coh["dev_a"])
    idx = json.loads((P3 / "data/totalseg_dev_index.json").read_text())
    off = {0: 31 if fresh else 30, 1: 32, 2: 33}[deva]
    rng = np.random.default_rng(SEED + off)
    used = {c["case_id"] for c in json.loads((P3 / "cohorts/totalseg_c1_devb.json").read_text())["cases"]} if fresh else set()
    if deva:                                             # exclude every scan any earlier cohort used
        name = f"totalseg_c1_deva{'2' if deva == 2 else ''}.json"
        if (P3 / "cohorts" / name).exists():             # built once: a rebuild would exclude later cohorts' scans
            raise SystemExit(f"cohorts/{name} exists; not rebuilding")
        for f in sorted((P3 / "cohorts").glob("*.json")):
            if f.name == name:
                continue
            d = json.loads(f.read_text())
            used |= {x.get("case_id") for x in (d.get("cases") or d.get("slices") or [])}
    cases, short, rejected = [], {}, []
    for t in (t for t in TWIN if not fresh or t not in ("liver", "spleen")):
        pool = [s for s in dev_b if s in idx and idx[s].get(t) and idx[s][t][0][2] >= MIN_AREA and s not in used]
        got = 0
        for sid in rng.permutation(pool):
            sid = str(sid)
            tw = TWIN[t]
            got_z, why = pick_c1(sid, t, tw)
            if why:
                rejected.append({"case_id": sid, "target": t, "reason": why}); continue
            z, area = got_z
            cases.append({"key": f"{sid}_{t}_mid_z{z:03d}_explicit", "case_id": sid, "domain": "totalseg",
                          "split": split, "target": t, "side": TS.SIDE[t], "category": "mid", "z": z,
                          "area_px": area, "form": "explicit", "query": TS.TARGETS[t][0],
                          "twin": tw, "twin_query": TS.TARGETS[tw][0]})
            got += 1
            if got == k:
                break
        print(f"{t}: {got}/{k}", flush=True)
        if got < k:
            short[t] = got
    out = {"seed": SEED + off, "k": k, "fresh": fresh, "split": split, "excluded_scans": len(used), "min_area": MIN_AREA, "edge": EDGE, "min_body": MIN_BODY, "targets": list(TWIN),
           "twin_min": TWIN_MIN, "note": ("validation cohort" + (", hosts for planted faults" if deva == 2 else ""))
           if deva else ("design cohort, fresh scans" if fresh else "design cohort"), "targets_short_of_k": short, "rejected": rejected, "cases": cases}
    p = P3 / (f"cohorts/{name}" if deva else f"cohorts/totalseg_c1{'fresh' if fresh else ''}_devb.json")
    p.write_text(json.dumps(out, indent=1))
    print(f"{len(cases)} cases; rejected {len(rejected)}; short {short}; sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


def build_test():
    """The test-split cohort: the rule of pick_c1, as on the other splits, on every eligible test scan per target
    (no cap). Checks first that the test list matches the hash and count recorded in splits/totalseg_split.json and
    that no development split or existing cohort holds a test scan."""
    p = P3 / "cohorts/totalseg_c1_test.json"
    if p.exists():
        raise SystemExit("cohorts/totalseg_c1_test.json exists; not rebuilding (the test split is read once)")
    coh = json.loads((P3 / "cohorts/totalseg_dev.json").read_text())
    tf = P3 / "splits/totalseg_test_ids.txt"
    test = sorted(set(tf.read_text().split()))
    sp = json.loads((P3 / "splits/totalseg_split.json").read_text())
    assert hashlib.sha256(tf.read_bytes()).hexdigest() == sp["test_ids_sha256"] and len(test) == sp["test_count"] == 109
    assert not set(test) & (set(coh["dev_a"]) | set(coh["dev_b"]))
    for f in sorted((P3 / "cohorts").glob("*.json")):  # no earlier cohort holds a test scan
        d = json.loads(f.read_text())
        assert not {x.get("case_id") for x in (d.get("cases") or d.get("slices") or [])} & set(test), f.name
    rng = np.random.default_rng(SEED + 34)
    cases, counts, rejected = [], {}, []
    for t in TWIN:
        got = 0
        for sid in rng.permutation(test):
            sid, tw = str(sid), TWIN[t]
            got_z, why = pick_c1(sid, t, tw)
            if why:
                rejected.append({"case_id": sid, "target": t, "reason": why}); continue
            z, area = got_z
            cases.append({"key": f"{sid}_{t}_mid_z{z:03d}_explicit", "case_id": sid, "domain": "totalseg",
                          "split": "test", "target": t, "side": TS.SIDE[t], "category": "mid", "z": z,
                          "area_px": area, "form": "explicit", "query": TS.TARGETS[t][0],
                          "twin": tw, "twin_query": TS.TARGETS[tw][0]})
            got += 1
        counts[t] = got
        print(f"{t}: {got} eligible", flush=True)
    out = {"seed": SEED + 34, "k": None, "split": "test", "test_ids_sha256": sp["test_ids_sha256"], "min_area": MIN_AREA,
           "edge": EDGE, "min_body": MIN_BODY, "targets": list(TWIN), "twin_min": TWIN_MIN,
           "note": "test cohort: every eligible test scan per target",
           "eligible_per_target": counts, "rejected": rejected, "cases": cases}
    p.write_text(json.dumps(out, indent=1))
    print(f"{len(cases)} cases on {len({c['case_id'] for c in cases})} scans; rejected {len(rejected)}; "
          f"sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=30); ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--deva", action="store_true"); ap.add_argument("--deva2", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        build_test()
    else:
        build(a.k, a.fresh, 2 if a.deva2 else 1 if a.deva else 0)
