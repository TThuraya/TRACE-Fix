#!/usr/bin/env python3
"""Additional reads of the laterality battery, descriptive and post hoc (not pre-specified): they qualify the per-case
classes of tools/laterality_read.py. Default cohort: the evaluation cohort of the design split.

  sides        per model x requested organ: share of masks on the image's right half, in the original and in the
               mirrored image (each in its own frame), Wilson 95 % intervals. This is the population-level read the
               per-case classes summarise.
  consistency  share of cases whose four halves (native, qswap, flip, flipswap) fit ONE mechanism, against a null that
               shuffles each condition's half across the cases of the same target (2000 draws). The "second read
               agrees" of laterality_read.py is the same quantity: drive == drive2 holds exactly for the 8
               single-mechanism patterns of the 16 possible.
  word2        the word factor read in the mirrored image (flip vs flipswap).
  claim-box    the image side the rationale names (claim reader v2) vs the half the mask lands on, every condition;
               kappa with a scan-cluster bootstrap interval (VisionReasoner, MedReasoner).
  plants       per condition, how often the mask lands on the image side the planted rationale states.
Reads results/laterality/c1_<cohort>.json (written by laterality_read.py).
Usage: laterality_extra.py [--cohort totalseg_c1_devb]  ->  results/laterality/c1_extra_<cohort>.{json,md}
"""
import argparse, collections, json, pathlib, random, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))
from tracefix.issues.claims import image_side_claim

PAIRED = {"kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right"}
ORGANS = ("kidney_left", "kidney_right", "lung_upper_lobe_left", "lung_upper_lobe_right", "liver", "spleen")
TWIN = {"kidney_left": "kidney_right", "kidney_right": "kidney_left", "lung_upper_lobe_left": "lung_upper_lobe_right",
        "lung_upper_lobe_right": "lung_upper_lobe_left", "liver": "spleen", "spleen": "liver"}
C4 = ("native", "qswap", "flip", "flipswap")
B = 2000


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def own_half(r, cond):
    """Half of the mask in its OWN image's frame (+1 right, -1 left, 0 midline / empty)."""
    v = r["halves"].get(cond, 0) * r["target_half_img"]
    return -v if cond.startswith("flip") else v


def requested(r, cond):
    return r["target"] if cond in ("native", "flip", "native_repeat") else TWIN[r["target"]]


def sides(rows):
    """{organ: {frame: {right, readable, midline, share, ci, correct}}} over every condition requesting that organ."""
    acc = collections.defaultdict(lambda: collections.Counter())
    truth = {}
    for r in rows:
        truth[r["target"]] = r["target_half_img"]
    for r in rows:
        for c in C4:
            o, fr = requested(r, c), ("mirrored" if c.startswith("flip") else "original")
            h = own_half(r, c)
            acc[(o, fr)]["n"] += 1
            acc[(o, fr)]["right" if h == 1 else ("left" if h == -1 else "midline")] += 1
    out = {}
    for o in ORGANS:
        out[o] = {}
        for fr in ("original", "mirrored"):
            a = acc[(o, fr)]; rd = a["right"] + a["left"]
            t = truth.get(o, -truth.get(TWIN[o], 0))
            correct = (t == 1) if fr == "original" else (t == -1)
            out[o][fr] = {"right": a["right"], "readable": rd, "midline": a["midline"], "n": a["n"],
                          "share": a["right"] / rd if rd else None, "ci": wilson(a["right"], rd), "correct_right": bool(correct)}
    return out


def consistent(h):
    return (h["flip"] == h["native"]) == (h["flipswap"] == h["qswap"])


def consistency(rows, rng):
    ok = [r for r in rows if all(r["halves"].get(c, 0) for c in C4)]
    if not ok:
        return None
    obs = float(np.mean([consistent(r["halves"]) for r in ok]))
    by_t = collections.defaultdict(list)
    for r in ok:
        by_t[r["target"]].append(r["halves"])
    null = []
    for _ in range(B):
        cnt = 0
        for g in by_t.values():
            cols = {c: [h[c] for h in g] for c in C4}
            for c in C4:
                rng.shuffle(cols[c])
            cnt += sum(consistent({c: cols[c][i] for c in C4}) for i in range(len(g)))
        null.append(cnt / len(ok))
    null = np.array(null)
    return {"n": len(ok), "observed": obs, "null_mean": float(null.mean()), "null_q975": float(np.quantile(null, .975)),
            "p": float(np.mean(null >= obs))}


def word2(h):
    f, fs = h.get("flip", 0), h.get("flipswap", 0)
    if not (f and fs):
        return "unreadable"
    return "ignored" if f == fs else ("used:correct" if f == 1 else "used:inverted")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0:
        return None
    po = np.mean(a == b); pa, pb = np.mean(a == 1), np.mean(b == 1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def claim_box(rows, rng):
    pairs = []                                                    # (case_id, claim, box) per condition
    for r in rows:
        for c in C4:
            cl = image_side_claim((r["text"] or {}).get(c))
            h = own_half(r, c)
            if cl in ("left", "right") and h:
                pairs.append((r["case_id"], 1 if cl == "right" else -1, h))
    if not pairs:
        return None
    ids = sorted({p[0] for p in pairs}); by = collections.defaultdict(list)
    for p in pairs:
        by[p[0]].append(p)
    k0 = kappa([p[1] for p in pairs], [p[2] for p in pairs])
    ks = []
    for _ in range(B):
        s = [p for i in rng.choices(ids, k=len(ids)) for p in by[i]]
        k = kappa([p[1] for p in s], [p[2] for p in s])
        if k is not None:
            ks.append(k)
    return {"n": len(pairs), "scans": len(ids), "agree": float(np.mean([p[1] == p[2] for p in pairs])), "kappa": k0,
            "ci": [float(np.quantile(ks, .025)), float(np.quantile(ks, .975))]}


def plant_effect(rows, plant):
    """Share of masks on the image side the planted rationale states, per condition."""
    # the image side the inverted plant states: the side word read as the image side
    side = {"kidney_left": -1, "lung_upper_lobe_left": -1, "kidney_right": 1, "lung_upper_lobe_right": 1}
    out = {}
    for c in C4:
        hit = rd = 0
        for r in rows:
            h = own_half(r, c)
            if not h:
                continue
            want = -1 if plant == "fixedside" else side[requested(r, c)]
            rd += 1; hit += h == want
        out[c] = {"on_planted_side": hit, "readable": rd, "ci": wilson(hit, rd)}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="totalseg_c1_devb"); a = ap.parse_args()
    D = json.loads((P3 / f"results/laterality/c1_{a.cohort}.json").read_text())
    rng = random.Random(2026)
    out, md = {}, [f"# Laterality battery · additional reads · {a.cohort} (dev_b, descriptive, post-hoc)\n",
                   "Halves: spine "
                   "midline, 3 % margin.\n"]
    for name, d in D.items():
        rows = d["battery"]; o = out[name] = {}
        md.append(f"## {name}\n")
        o["sides"] = sides(rows)
        md.append("| requested organ | original image: on image right | mirrored image: on image right | correct (orig / mirr) | midline (orig / mirr) |")
        md.append("|---|---|---|---|---|")
        for org in ORGANS:
            s = o["sides"][org]; f = lambda v: f"{v['right']}/{v['readable']}"
            md.append(f"| {org} | {f(s['original'])} | {f(s['mirrored'])} | {'right' if s['original']['correct_right'] else 'left'} / "
                      f"{'right' if s['mirrored']['correct_right'] else 'left'} | {s['original']['midline']} / {s['mirrored']['midline']} |")
        md.append("")
        for sub, rs in (("paired", [r for r in rows if r["target"] in PAIRED]), ("liver/spleen", [r for r in rows if r["target"] not in PAIRED])):
            cs = consistency(rs, rng)
            w2 = collections.Counter(word2(r["halves"]) for r in rs)
            o[f"consistency_{sub}"] = cs; o[f"word2_{sub}"] = dict(w2)
            if cs:
                md.append(f"- {sub}: one-mechanism consistency {cs['observed']:.2f} (n {cs['n']}); within-target shuffle null "
                          f"{cs['null_mean']:.2f} (97.5 % {cs['null_q975']:.2f}), p {cs['p']:.3f}. Word factor in the mirrored "
                          f"image: {', '.join(f'{k} {v}' for k, v in w2.most_common())}.")
        if rows[0]["text"] is not None:
            cb = o["claim_box"] = claim_box(rows, rng)
            md.append(f"- Rationale side claim vs mask half (all conditions): agree {cb['agree']:.2f}, kappa {cb['kappa']:.2f} "
                      f"[{cb['ci'][0]:.2f}, {cb['ci'][1]:.2f}] (n {cb['n']} condition-cases, {cb['scans']} scans).")
        for plant in ("fixedside", "inverted"):
            if plant in d:
                pe = o[f"plant_{plant}"] = plant_effect(d[plant], plant)
                md.append(f"- Plant *{plant}*: mask on the stated image side — " +
                          ", ".join(f"{c} {v['on_planted_side']}/{v['readable']}" for c, v in pe.items()) + ".")
        md.append("")
    (P3 / f"results/laterality/c1_extra_{a.cohort}.json").write_text(json.dumps(out, indent=1))
    (P3 / f"results/laterality/c1_extra_{a.cohort}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
