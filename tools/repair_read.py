#!/usr/bin/env python3
"""Choice of the repair variants on the design split, from the single-repair runs of `repair_run.py`.

  choices   the choosing rules, applied mechanically to results/repair/totalseg_c1_devb_<model>.jsonl and pooled over
            the models each rule names; resolved = Dice >= 0.5
              ra  Anchor the convention, wording a or b (VisionReasoner, MedReasoner; wrong-side failures decided
                  before the reasoning): the wording that resolves more; tie -> a
              lw  Restate the side, wording a or b (LENS, VisionReasoner, MedReasoner; side word mapped to the wrong
                  image side, or inverted): the wording that resolves more; tie -> a
              lp  Move the box, top-1 token or centroid of the top-3 tokens (all four models; wrong place, needs a
                  different box, box does not follow the request): the one that resolves more; tie -> top-3
              rd  Re-decode, 4 or 8 samples (VisionReasoner drifted, MedReasoner any reasoning failure): 8 only if it
                  resolves at least 5 percentage points more of these failures than 4
  fixed     the repairs without variants on the failures they are matched to (descriptive): Edit the sentence (rs),
            Re-fit the box (lz), Verify the side (lv), Search nearby boxes (mb), Zoom in (pz); and Flip and check (lf;
            LENS, VisionReasoner, MedReasoner) read from the stored runs on the mirrored image (same request, mask
            mapped back; the mirrored run is kept only if its output lies on the convention side and the model's own
            output does not)
The choices in results/repair/devb_choices.json are read as fixed by the loop (`loop_run.py`).
Usage: repair_read.py  ->  results/repair/devb_choices.{json,md}
"""
import collections, json, pathlib, sys
import numpy as np
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix.scoring import dice

MODELS = (("medgemma", "MedGemma-4B"), ("lens", "LENS-3B"), ("vr", "VisionReasoner-7B"), ("medreasoner", "MedReasoner-7B"))
OUT = P3 / "results/repair"
COH = "totalseg_c1_devb"
RULES = {"ra": (("vr", "medreasoner"), ("a", "b"), "a", "decided-before wrong-side failures"),
         "lw": (("lens", "vr", "medreasoner"), ("a", "b"), "a", "side-word and inverted failures"),
         "lp": (("medgemma", "lens", "vr", "medreasoner"), ("top1", "top3"), "top3", "wrong place / needs a different box / L0")}


def rows():
    out = collections.defaultdict(list)
    for key, _ in MODELS:
        f = OUT / f"{COH}_{key}.jsonl"
        if f.exists():
            for l in f.read_text().splitlines():
                r = json.loads(l); out[key].append(r)
    return out


def lf_flip(key, stage):
    """Flip and check (`lf`) on the design split, from the stored runs on the mirrored image (no new model run)."""
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{COH}.json").read_text())["cases"]}
    res = []
    for f in stage:
        if f["issue"] != "laterality: fixed image side":
            continue
        c = coh[f["key"]]
        z = np.load(P3 / f"results/laterality/masks/{key}/{f['key']}.npz")
        nat, flp = z["native"], z["flip"][:, ::-1]                  # flipped run mapped back to the original frame
        lab = TS.present(c["case_id"], c["z"], TS.PRESENTATION[key])[1]
        hu = TS.present_hu(c["case_id"], c["z"], TS.PRESENTATION[key])[0]
        gt = lab == TS.label_id(c["target"])
        m, _ = RP.image_midline(hu); s = RP.conv_sign(c["target"])
        hn, hf = RP.half_lf(nat, m) * s, RP.half_lf(flp, m) * s
        pick = flp if (hf == 1 and hn != 1) else nat
        res.append({"key": f["key"], "native_dice": float(dice(nat, gt)), "flip_dice": float(dice(flp, gt)),
                    "half_native": int(hn), "half_flip": int(hf), "kept": "flip" if pick is flp else "native",
                    "dice": float(dice(pick, gt))})
    return res


def main():
    R = rows()
    S = json.loads((P3 / "results/stage/stage_c1.json").read_text())
    out, md = {"choices": {}, "fixed": {}, "per_model": {}}, [
        "# Choosing the repair variants (C1 dev_b; development data)\n",
        "Rules: resolved = Dice ≥ 0.5; pooled over the models each rule names.\n"]
    # --- ra, lw, lp: the variant that resolves more; tie -> the default variant
    for arm, (models, variants, tie, what) in RULES.items():
        cnt, n = collections.Counter(), 0
        per = {}
        for key in models:
            rs = [r for r in R[key] if r["arm"] == arm]
            if arm == "ra":                                         # the rule reads the decided-before failures only
                rs = [r for r in rs if r["stage"] == "localisation"]
            by = collections.defaultdict(dict)
            for r in rs:
                by[r["key"]][r["variant"]] = r["dice"] >= 0.5
            full = {k: v for k, v in by.items() if all(x in v for x in variants)}
            per[key] = {"n": len(full), **{v: sum(d[v] for d in full.values()) for v in variants}}
            n += len(full)
            for d in full.values():
                for v in variants:
                    cnt[v] += int(d[v])
        a, b = variants
        choice = a if cnt[a] > cnt[b] else (b if cnt[b] > cnt[a] else tie)
        out["choices"][arm] = {"n": n, "resolved": dict(cnt), "choice": choice, "per_model": per, "on": what}
        md.append(f"- **{arm.upper()}** ({what}; n {n}): " + ", ".join(f"{v} {cnt[v]}" for v in variants)
                  + f" → **{choice}**" + (" (tie → default)" if cnt[a] == cnt[b] else "")
                  + "  ·  per model: " + "; ".join(f"{k} {p['n']}: " + "/".join(str(p[v]) for v in variants) for k, p in per.items()))
    # --- rd: N = 8 only if it resolves >= 5 percentage points more of its matched failures than N = 4
    rd = [r for key in ("vr", "medreasoner") for r in R[key] if r["arm"] == "rd"]
    by = collections.defaultdict(dict)
    for r in rd:
        by[r["key"]][r["variant"]] = r["dice"] >= 0.5
    full = {k: v for k, v in by.items() if "4" in v and "8" in v}
    r4, r8 = sum(v["4"] for v in full.values()), sum(v["8"] for v in full.values())
    n = len(full)
    choice = "8" if n and (r8 - r4) / n * 100 >= 5 else "4"
    out["choices"]["rd"] = {"n": n, "resolved": {"4": r4, "8": r8}, "choice": choice}
    md.append(f"- **R-D** (VisionReasoner drifted + MedReasoner reasoning; n {n}): N 4 resolves {r4}, N 8 resolves {r8} → **N {choice}**")
    # --- repairs without variants (descriptive)
    md.append("\n## Fixed arms on their matched dev_b failures (descriptive)\n")
    md.append("| model | arm | n | resolved | mean Dice before → after |")
    md.append("|---|---|---|---|---|")
    for key, nm in MODELS:
        for arm in ("rs", "lz", "lv", "mb", "pz"):
            rs = [r for r in R[key] if r["arm"] == arm]
            if not rs:
                continue
            res = sum(r["dice"] >= 0.5 for r in rs)
            out["fixed"].setdefault(nm, {})[arm] = {"n": len(rs), "resolved": res}
            md.append(f"| {nm} | {arm.upper()} | {len(rs)} | {res} | {np.mean([r['native_dice'] for r in rs]):.2f} → "
                      f"{np.mean([r['dice'] for r in rs]):.2f} |")
        lf = lf_flip(key, S[nm]["cases"]) if key != "medgemma" else []
        if lf:
            res = sum(r["dice"] >= 0.5 for r in lf)
            out["fixed"].setdefault(nm, {})["lf"] = {"n": len(lf), "resolved": res, "flip_kept": sum(r["kept"] == "flip" for r in lf),
                                                     "flip_alone_resolves": sum(r["flip_dice"] >= 0.5 for r in lf), "cases": lf}
            md.append(f"| {nm} | L-F (stored flip cells) | {len(lf)} | {res} | {np.mean([r['native_dice'] for r in lf]):.2f} → "
                      f"{np.mean([r['dice'] for r in lf]):.2f} (flip kept {out['fixed'][nm]['lf']['flip_kept']}; flip alone resolves "
                      f"{out['fixed'][nm]['lf']['flip_alone_resolves']}) |")
    (OUT / "devb_choices.json").write_text(json.dumps(out, indent=1))
    (OUT / "devb_choices.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
