#!/usr/bin/env python3
"""Geometry-free side probabilities (tracefix/issues/sideprob.py) for every stored condition of one box model: the
laterality battery (native, qswap, flip, flipswap, placebos qpara and shift), and for the reasoning models the
own-rationale edits and VisionReasoner's planted rationales. Each condition is read in its own image after its own
stored text; o's side and the spine midline are taken in that condition's image.
Records results/laterality/side_probs_<model>_<cohort>.jsonl (resumable). `stored_x0` is the first coordinate the
model actually wrote; `greedy_x0` the greedy path of the readout's own enumeration (fidelity check f1).
Usage: side_prob.py <vr|medreasoner|medgemma> [--cohort totalseg_c1_devb] [--limit N] [--sources battery,redit,...]
                    [--fails]
"""
import argparse, json, pathlib, sys, time
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "tools"))
import split_guard  # noqa: E402  (test-split guard)
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools")); sys.path.insert(0, str(P3 / "backbones"))
from tracefix.data import totalseg as TS
from tracefix.issues.sidepref import Scorer, FRAME
from tracefix.issues.sideprob import SideProb, answer_prefix, stored_x0, own_mid, own_tokens
from side_score import sources, cell, query
from c1b_read import frame
from mirror_position import midline


def given_text(src, r, full, pre):
    """The part of the stored text the model was given rather than wrote (prefilled with the prompt); the rest of the
    prefix is replayed token by token as the model wrote it. battery: generated from the prompt alone; redit: the
    edited prefix (`extra.edited_prefix`, passed verbatim to with_rationale); fixedside / inverted: the planted
    rationale, wrapped by with_rationale as '<think> ... </think>\\n'."""
    if src == "redit":
        g = r["extra"]["edited_prefix"]
    elif src in ("fixedside", "inverted"):
        i = full.find("</think>\n")
        g = full[: i + len("</think>\n")] if i >= 0 else ""
    else:
        g = ""
    assert pre.startswith(g), (src, r["case"]["key"], r["condition"])
    return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", choices=("vr", "medreasoner", "medgemma"))
    ap.add_argument("--cohort", default="totalseg_c1_devb"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sources", default="")
    ap.add_argument("--fails", action="store_true",
                    help="only the native failures (Dice < 0.5, results/laterality/c1_<cohort>.json): the cases whose side "
                         "explanation the walk uses")
    a = ap.parse_args()
    if a.model == "vr":
        from tracefix.adapters.vr import VisionReasonerStages as M
    elif a.model == "medreasoner":
        from tracefix.adapters.hf_models import MedReasonerStages as M
    else:
        from tracefix.adapters.hf_models import MedGemmaStages as M
    cases = json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]
    split_guard.check(a.cohort, cases)                                    # test-split guard
    cases = cases[: a.limit or None]
    if a.fails:
        nm = {"medgemma": "MedGemma-4B", "lens": "LENS-3B", "vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B"}[a.model]
        dn = {b["key"]: b["dice"].get("native") for b in
              json.loads((P3 / f"results/laterality/c1_{a.cohort}.json").read_text())[nm]["battery"]}
        cases = [c for c in cases if (dn.get(c["key"]) or 0) < 0.5]
        print(f"--fails: {len(cases)} native failures", flush=True)
    keep = set(a.sources.split(",")) if a.sources else None
    recs = {}
    for src, path, conds, _ in sources(a.model, a.cohort):
        if keep and src not in keep:
            continue
        for l in path.read_text().splitlines():
            r = json.loads(l)
            if r["condition"] in conds:
                recs[(r["case"]["key"], src, r["condition"])] = r
    outp = P3 / f"results/laterality/side_probs_{a.model}_{a.cohort}.jsonl"
    done = set()
    if outp.exists():
        for l in outp.read_text().splitlines():
            r = json.loads(l); done.add((r["key"], r["source"], r["cond"]))
    pres = TS.PRESENTATION[a.model]
    sc = Scorer(a.model, M())
    tok = (sc.M.m.processor if a.model == "vr" else sc.M.a.proc).tokenizer
    rd = SideProb(a.model, sc._lm(), tok)
    for c in cases:
        todo = sorted((k for k in recs if k[0] == c["key"] and k not in done), key=lambda k: (k[1], k[2]))
        if not todo:
            continue
        t0 = time.time()
        rgb, lb = TS.present(c["case_id"], c["z"], pres)
        io = TS.label_id(c["target"])
        with open(outp, "a") as f:
            for key, src, cond in todo:
                r = recs[(key, src, cond)]
                full = r["reasoning"]["full"] if r.get("reasoning") else None
                im, _ = cell(cond, rgb, lb)
                lab, hu = frame(c, pres, cond)
                m_px, _ = midline(lab, hu)
                w = im.shape[1]
                row = {"key": key, "source": src, "cond": cond, "target": c["target"], "case_id": c["case_id"],
                       "stored_x0": stored_x0(a.model, full)}
                pre = answer_prefix(a.model, full)
                o = lab == io
                if pre is None or not o.any():
                    row["S"] = None
                else:
                    o_right = bool(np.nonzero(o)[1].mean() > m_px)
                    m_cut = m_px / w if a.model == "medgemma" else m_px * FRAME / w
                    given = given_text(src, r, full, pre)
                    gen = own_tokens(a.model, tok, pre[len(given):])
                    ts = time.time()
                    out = rd.read(sc._inputs(Image.fromarray(im), query(cond, c), given), m_cut, o_right,
                                  own_mid(a.model, full), row["stored_x0"], gen)
                    row.update({"m_cut": m_cut, "o_right": o_right, "n_given": len(given), "n_gen": len(gen),
                                "secs": round(time.time() - ts, 2)})
                    row.update(out if out else {"S": None})
                f.write(json.dumps(row) + "\n")
        print(c["key"], f"{len(todo)} cells", f"{time.time() - t0:.1f}s", flush=True)
    print(f"SIDE PROBS {a.model}/{a.cohort} complete")


if __name__ == "__main__":
    main()
