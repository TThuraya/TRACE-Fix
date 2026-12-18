#!/usr/bin/env python3
"""The TRACE-Fix loop on one model: diagnose, repair, re-run and re-check, for at most three rounds.

With reference masks (default, `--mode audit`): for every failure and policy, each round applies a repair, tests
whether the output is resolved (Dice >= 0.5) and, if not, repeats the stage walk (`stage_refresh.walk`) on the repaired
output to name the next issue. Round 0 is the model's own output with the issue of the stage walk in `--stage`.
  matched      the repair matched to the named issue      mismatched   the repair of another issue (control)
  sc, sr, rr   self-consistency, self-refine and re-run without repair; they ignore the issue and are not re-checked
A repair is applied at most once per failure and policy; if the named issue has no repair, or its repair was already
applied, the loop ends unresolved. Variants: results/repair/devb_choices.json (chosen on the design split by
`repair_read.py`; default variants until it exists).
The re-check reads again the image half of the new mask (with the reference mask), the place and size class of the new
box (LENS: the identity of the new mask), the pointing meter on a new rationale written on the same image
(VisionReasoner, MedReasoner; only when the output is not on the requested side) and the 27-box search for "box right,
mask failed". It carries over the perception check (after Zoom in the stage counts as treated), the cause named by the
side readout, the Dice of the true box, and L0, which applies only while the box is the model's own.
Records results/loop/<cohort>_<model>.jsonl, one row per (key, policy, round) (resumable per key|policy);
masks results/loop/masks/<cohort>_<model>/<key>.npz.
Without reference masks (`--mode product`): every case of the cohort, policies tracefix / sc / sr / rr; the label-free
walk (`labelfree_walk.LFModel`, validated checks only) names the issue and decides when to stop; Dice is computed for
scoring only -> results/loop/<cohort>_<model>_product.jsonl.
Repair keys: pz Zoom in, rs Edit the sentence, rd Re-decode, ra Anchor the convention (control), lw Restate the side,
lf Flip and check, lv Verify the side, lp Move the box, lz Re-fit the box (`--lz extent`, the default: the extent of
the organ in the probe map; `--lz fixed`: the median size), mb Search nearby boxes.
For a cohort other than the design split, `--stage` names its stage walk, and the reasoning read, the meter, the box
interventions and the probe maps are those of the cohort (file names with `_<cohort>`); the size limits and L0 stay
those of the design split. `--dry` prints the plan without loading the model. For LENS the script re-executes itself
under the Python of the LENS environment (`LENS_PYTHON`).
Usage: loop_run.py <model> [--mode audit|product] [--policies matched,mismatched,sc,sr,rr] [--cohort totalseg_c1_devb]
                   [--stage results/stage/stage_c1.json] [--keys k1,k2] [--limit N] [--dry]
"""
import argparse, collections, copy, json, os, pathlib, sys, time, zlib
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix import diagnose as DG
from tracefix.scoring import dice
from tracefix.issues.reasoning import sentence_bounds, names
import repair_run as RR
from stage_refresh import walk, jl

NAME = RR.NAME
ROUNDS = 3
OUT = P3 / "results/loop"
SIG = {"vr": 1.221, "medreasoner": 3.184}                                 # noise level sigma (stage_refresh.SIGMA)
MISMATCH = {"rs": "ra", "rd": "rs", "lw": "lf", "lf": "lw", "lv": "lw", "lp": "lz", "lz": "lp", "mb": "lz", "pz": "lz"}
BOX = {"lp", "lz", "lv", "mb"}
NEW_TRACE = {"ra", "rs", "rd", "lw"}
DEFAULT_CH = {"ra": "a", "lw": "a", "lp": "top3", "rd": "4"}             # default variants, also taken on a tie
POLICIES = ("matched", "mismatched", "sc", "sr", "rr")


def matched_arm(model, issue):
    """Issue -> the matched repair (None: no repair)."""
    if issue.startswith("decisive sentence"):
        return "rs" if model == "vr" else "rd"                            # MedReasoner: rd for any reasoning issue
    if issue.startswith("drifted"):
        return "rd"
    if issue in RR.WRONG_SIDE_ISSUES:
        return "lw"
    if issue == "laterality: fixed image side":
        return "lf"
    if issue in RR.LV_ISSUES or issue == "laterality: box on the twin, side readout correct":
        return "lv"
    if issue in RR.LP_ISSUES:
        return "lp"
    if issue.startswith("wrong size"):
        return "lz"
    if issue == "M1 prompt-limited":
        return "mb"
    if issue == "not encoded at the model's input":
        return "pz"
    return None


def policy_arm(policy, model, issue):
    a = matched_arm(model, issue)
    return a if policy == "matched" else (MISMATCH.get(a) if a else None)


# ----------------------------------------------------------------------------------------------------- context
class Ctx:
    """What round 0 and the re-check need: the cohort, the inputs of the stage walk, the variants chosen on the
    design split."""
    def __init__(self, key, cohort, stage_path, lz="extent"):
        self.key, self.nm, self.pres, self.cohort = key, NAME[key], TS.PRESENTATION[key], cohort
        self.lz = lz                                                   # Re-fit the box: extent (probe map) | fixed size
        self.coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{cohort}.json").read_text())["cases"]}
        self.stage = json.loads((P3 / stage_path).read_text())[self.nm]["cases"]
        self.nat, self.flip = {}, {}
        for l in (P3 / f"results/laterality/{key}_{cohort}.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["condition"] == "native":
                self.nat[r["case"]["key"]] = r
            elif r["condition"] == "flip":
                self.flip[r["case"]["key"]] = r
        sfx = "" if cohort == "totalseg_c1_devb" else "_" + cohort         # per-cohort inputs off the design split
        G = json.loads((P3 / "results/localisation/geometry_c1.json").read_text())[self.nm]     # design-split limits
        self.lim = G.get("size_limits") or [0, 0]
        C = json.loads((P3 / "results/localisation/condition_c1.json").read_text())              # design-split L0
        fr, ch = C.get(self.nm, {}).get("follow_rate"), C.get(self.nm, {}).get("follow_chance")
        self.l0 = bool(fr) and fr[1] <= ch
        R = json.loads((P3 / f"results/reasoning/reasoning_c1{sfx}.json").read_text())
        self.RS = {c["key"]: c for c in R.get(self.nm, {}).get("cases", [])}
        self.MET = {r["key"]: r for r in jl(P3 / f"results/reasoning/meter_{key}{sfx}.jsonl") if r.get("source") == "native"}
        self.MV = {r["key"]: r for r in jl(P3 / f"results/localisation/intervene_{key}{sfx}.jsonl")}
        chf = P3 / "results/repair/devb_choices.json"
        chs = json.loads(chf.read_text())["choices"] if chf.exists() else {}
        self.ch = {a: (chs.get(a) or {}).get("choice", d) for a, d in DEFAULT_CH.items()}
        self.ch_source = "devb_choices.json" if chf.exists() else "default variants (devb_choices.json not yet written)"
        self.rd_store = {}                                                # Re-decode samples stored by repair_run.py
        f = P3 / f"results/repair/{cohort}_{key}.jsonl"
        if f.exists():
            for l in f.read_text().splitlines():
                r = json.loads(l)
                if r["arm"] == "rd" and r["variant"] == "8" and "info" in r:
                    self.rd_store[r["key"]] = [(t, s["box"], s["points"], s["lp"])
                                               for t, s in zip(r["info"]["texts"], r["info"]["samples"])]
        self.pm = np.load(RR.OUT / f"probe_maps_{key}{sfx}.npz")
        self.model = self.met = None

    def case(self, k):
        return RR.Case(self.coh[k], self.key, self.pres, self.nat[k],
                       np.load(P3 / f"results/laterality/masks/{self.key}/{k}.npz")["native"], self.pm[k])

    def load(self):
        if self.key in ("vr", "medreasoner"):
            from reasoning_meter import Meter
            self.met = Meter(self.key)
            G = RR.Model.__new__(RR.Model); G.key, G.M = self.key, self.met.sc.M
            self.model = G
        else:
            self.model = RR.Model(self.key)


def state0(ctx, f, cs):
    """Round 0: the model's own output and the walk's stored reads."""
    k = f["key"]
    rs = ctx.RS.get(k)
    return {"mask": cs.nat_mask, "box": cs.box, "points": cs.points, "text": (cs.nat.get("reasoning") or {}).get("full") or "",
            "query": cs.c["query"], "given": 0, "trace": "own", "placed": False,
            "rs": ({**rs, "S": rs.get("S")} if rs else None), "met": ctx.MET.get(k), "rs_lf": None}


def case_at(cs, O):
    c2 = copy.copy(cs)
    c2.c = {**cs.c, "query": O["query"]}
    c2.box, c2.points, c2.nat_mask = O["box"], O["points"] or [], O["mask"]
    c2.nat = {**cs.nat, "reasoning": {**(cs.nat.get("reasoning") or {}), "full": O["text"]}}
    return c2


# ----------------------------------------------------------------------------------------------------- answers
def own_box(model, out, mk):
    if model.key == "lens":
        return RP.tight(mk)
    bx = out.get("boxes") or []
    return [float(v) for v in bx[0]] if bx else None


def sample(ctx, cs, i, query):
    """Answer i sampled at temperature 0.7 from the model's own prompt (seed key|rd|i), with its mean log-probability
    where the model has one (VisionReasoner, MedReasoner). Cached per case; on the design split the samples stored by
    Re-decode in `repair_run.py` are reused for the original request."""
    cache = cs.__dict__.setdefault("_samples", {})
    if (query, i) in cache:
        return cache[(query, i)]
    # on-disk copy (cohorts other than the design split): the same seeded draw is shared by every policy and mode that
    # asks for it (Re-decode, self-consistency, re-run; with and without reference masks), so a draw is computed once
    disk = OUT / "samples" / f"{ctx.cohort}_{ctx.key}" / f"{cs.key}__{zlib.crc32(query.encode()):08x}__{i}.npz"
    if ctx.cohort != "totalseg_c1_devb" and disk.exists():
        z = np.load(disk)
        o = {**json.loads(str(z["meta"])), "mask": z["mask"].astype(bool), "disk": True}
        cache[(query, i)] = o
        return o
    G = ctx.model
    st = ctx.rd_store.get(cs.key) if query == ctx.coh[cs.key]["query"] else None
    if ctx.key in ("vr", "medreasoner") and st and i < len(st):
        txt, bx, pts, lp = st[i]
        out = {"text": txt, "boxes": bx[:1], "points": pts}
        mk, _ = RR.from_text(G, cs, out); o = {**out, "mask": mk, "lp": lp, "reused": True}
    elif ctx.key in ("vr", "medreasoner"):
        out, lp = G.generate(cs.img, "", query, seed=zlib.crc32(f"{cs.key}|rd|{i}".encode()))
        mk, _ = RR.from_text(G, cs, out); o = {**out, "boxes": out["boxes"][:1], "mask": mk, "lp": lp, "reused": False}
    else:
        from tracefix import generic as GN
        o = {**GN.sample(G, cs.img, query, zlib.crc32(f"{cs.key}|rd|{i}".encode())), "lp": None, "reused": False}
    cache[(query, i)] = o
    if ctx.cohort != "totalseg_c1_devb":
        disk.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps({k: v for k, v in o.items() if k != "mask"},
                          default=lambda v: v.item() if hasattr(v, "item") else (v.tolist() if hasattr(v, "tolist") else str(v)))
        np.savez_compressed(disk, mask=np.asarray(o["mask"], bool), meta=np.array(meta))
    return o


def text_out(model, cs, out, mk, query, given, trace="new"):
    return {"mask": mk, "box": own_box(model, out, mk), "points": out.get("points") or [], "text": out.get("text") or "",
            "query": query, "given": given, "trace": trace, "placed": False, "rs": "stale", "met": None, "rs_lf": "stale"}


def apply(ctx, cs, O, arm, kstar):
    """One repair on the current output O -> (new O, info): the repairs of `repair_run.py`, with the current output in
    place of the model's own. Box-level repairs (lp, lz, lv, mb) act on the current box and keep the rationale. The
    others make a new answer: ra writes it after the opening sentence on the convention, rs continues the current
    rationale after rewriting its sentence k*, lw replaces the request, rd samples with the current request, pz crops
    around the current box, and lf takes the stored run on the mirrored image only if it lies on the convention side
    and the current output does not."""
    G, c2 = ctx.model, case_at(cs, O)
    q = O["query"]
    if arm in BOX:
        if arm == "lp":
            mk, info = RR.arm_lp(G, c2, ctx.ch["lp"], json.loads((RR.OUT / f"sizes_{ctx.key}.json").read_text()))
            box = info["box"]
        elif arm == "lz":
            if ctx.lz == "fixed":                                      # fixed median size, as in repair_run.py
                mk, info = RR.arm_lz(G, c2, json.loads((RR.OUT / f"sizes_{ctx.key}.json").read_text()))
            else:                                                      # extent of the organ in the probe map
                mk, info = RR.arm_lz_extent(G, c2)
            box = info.get("box", O["box"])
        elif arm == "lv":
            mk, info = RR.arm_lv(G, c2)
            box = info["mirror_box"] if info.get("taken") else O["box"]
        else:
            mk, info = RR.arm_mb(G, c2)
            box = info.get("box", O["box"])
        if arm == "lv" and not info.get("taken"):
            return O, info                                             # verifier declined: output unchanged
        return {**O, "mask": mk, "box": box, "points": [], "placed": True}, info
    if arm == "ra":
        pre = "<think> " + RP.ra_text(c2.c, ctx.ch["ra"])
        out, _ = G.generate(cs.img, pre, q)
        mk, _ = RR.from_text(G, cs, out)
        return text_out(G, cs, out, mk, q, len(pre)), {"variant": ctx.ch["ra"], "n_gen": 1, "n_dec": 1}
    if arm == "rs":
        bd = sentence_bounds(O["text"])
        if not bd or kstar > len(bd[1]):
            return O, {"skipped": "no sentence k*", "n_gen": 0}
        a, e = bd[1][kstar - 1]
        side = RP.CONV_SIDE[cs.c["target"]]
        new, n = RP.rs_rewrite(O["text"][a:e], side)
        if n == 0:
            new = f"The {names(c2.c)[0]} is on the {side} side of the image."
        pre = O["text"][:a] + new
        out, _ = G.generate(cs.img, pre, q)
        mk, _ = RR.from_text(G, cs, out)
        return text_out(G, cs, out, mk, q, len(pre)), {"k": kstar, "rewritten": new, "claims_rewritten": n, "n_gen": 1, "n_dec": 1}
    if arm == "rd":
        N = int(ctx.ch["rd"])
        S = [sample(ctx, cs, i, q) for i in range(N)]
        ok = [i for i, s in enumerate(S) if s["boxes"] and RP.box_half(s["boxes"][0], cs.mid, cs.W) * cs.sign == 1]
        if not ok:
            return O, {"N": N, "chosen": None, "n_gen": N, "n_dec": N}
        j = max(ok, key=lambda i: S[i]["lp"] if S[i]["lp"] is not None else -1e9)
        return text_out(G, cs, S[j], S[j]["mask"], q, 0), {"N": N, "chosen": j, "n_gen": N, "n_dec": N,
                                                           "reused": sum(s["reused"] for s in S)}
    if arm == "lw":
        lq = RP.lw_query(cs.c, ctx.ch["lw"])
        o = G.native(cs.img, lq)
        mk = o["mask_array"]
        out = {"text": o["reasoning"].get("full"), "boxes": (o["localisation"].get("boxes") or [])[:1],
               "points": o["localisation"].get("points") or []}
        return text_out(G, cs, out, mk, lq, 0), {"variant": ctx.ch["lw"], "query": lq, "n_gen": 1, "n_dec": 1}
    if arm == "lf":
        r = ctx.flip.get(cs.key)
        if r is None:
            return O, {"skipped": "no flip cell", "n_gen": 0}
        back = np.load(P3 / f"results/laterality/masks/{ctx.key}/{cs.key}.npz")["flip"][:, ::-1]
        hf, hc = RP.half_lf(back, cs.mid) * cs.sign, RP.half_lf(O["mask"], cs.mid) * cs.sign
        info = {"half_flip": int(hf), "half_current": int(hc), "n_gen": 1, "n_dec": 1, "source": "stored battery flip cell"}
        if not (hf == 1 and hc != 1):
            return O, {**info, "taken": False}
        W = cs.W
        bx = (r.get("localisation") or {}).get("boxes") or []
        box = RP.tight(back) if ctx.key == "lens" else ([W - 1 - bx[0][2], bx[0][1], W - 1 - bx[0][0], bx[0][3]] if bx else None)
        pts = [[W - 1 - p[0], p[1]] for p in ((r.get("localisation") or {}).get("points") or [])]
        return ({"mask": back, "box": box, "points": pts, "text": (r.get("reasoning") or {}).get("full") or "",
                 "query": cs.c["query"], "given": 0, "trace": "flip", "placed": False, "rs": None, "met": None,
                 "rs_lf": (None, "not read: mirrored input")},
                {**info, "taken": True})
    if arm == "pz":
        if O["box"]:
            cx, cy = (O["box"][0] + O["box"][2]) / 2, (O["box"][1] + O["box"][3]) / 2
        else:
            s, x, y = cs.conv_tokens(); j = int(np.argmax(s)); cx, cy = x[j], y[j]
        ww, wh = cs.W // 2, cs.H // 2
        x0 = int(min(max(cx - ww / 2, 0), cs.W - ww)); y0 = int(min(max(cy - wh / 2, 0), cs.H - wh))
        crop = cs.img.crop((x0, y0, x0 + ww, y0 + wh)).resize((cs.W, cs.H), Image.BICUBIC)
        o = G.native(crop, q)
        small = np.asarray(Image.fromarray(o["mask_array"].astype(np.uint8) * 255).resize((ww, wh), Image.NEAREST)) > 127
        mk = np.zeros((cs.H, cs.W), bool); mk[y0:y0 + wh, x0:x0 + ww] = small
        sx, sy = ww / cs.W, wh / cs.H
        bx = (o["localisation"].get("boxes") or []) if o.get("localisation") else []
        box = RP.tight(mk) if (ctx.key == "lens" or not bx) else [x0 + bx[0][0] * sx, y0 + bx[0][1] * sy, x0 + bx[0][2] * sx, y0 + bx[0][3] * sy]
        pts = [[x0 + p[0] * sx, y0 + p[1] * sy] for p in ((o.get("localisation") or {}).get("points") or [])]
        return ({"mask": mk, "box": box, "points": pts, "text": (o.get("reasoning") or {}).get("full") or "", "query": q,
                 "given": 0, "trace": "zoom", "placed": False, "rs": None, "met": None,
                 "rs_lf": (None, "not read: zoomed input")},
                {"window": [x0, y0, ww, wh], "n_gen": 1, "n_dec": 1})
    raise ValueError(arm)


# ----------------------------------------------------------------------------------------------------- re-check
def recheck(ctx, f, cs, O, treated):
    """The stage walk with reference masks on the repaired output -> (stage, part, issue, explanation, reads, cost)."""
    from c1b_read import rel_half
    G, key = ctx.model, ctx.key
    cost = {"meter": 0, "search_dec": 0}
    half = int(rel_half(O["mask"], cs.c, cs.pres, "native"))
    twin = cs.c.get("twin") or None
    idt = None
    if key == "lens":
        from survey_identity import read as identity
        idt = identity(O["mask"], cs.lab, cs.c["target"])["outcome"]
    cls, centre, ratio = DG.geo_class(key, O["box"], O["mask"], cs.lab, cs.c["target"], twin, ctx.lim, idt)
    if key == "lens":                       # explanation text only: LENS is classed by its identity read,
        if centre is None and idt:          # which geo_class does not turn into a named structure or a size ratio
            centre = idt.split(":", 1)[1] if idt.startswith("other:") else {
                "swap": "twin", "unlabelled": "unlabelled", "over": "target", "under": "target"}.get(idt)
        if ratio is None and cs.gt.any():
            ratio = float(O["mask"].sum()) / float(cs.gt.sum())
    rs, met = O["rs"], O["met"]
    if rs == "stale":                                                   # new rationale on the same image
        rs, met = None, None
        if key in ("vr", "medreasoner") and half != 1:
            img, m_cut, o_right, _, _ = ctx.met.geometry(cs.c)
            tr = ctx.met.trajectory({**cs.c, "query": O["query"]}, img, m_cut, o_right, O["text"], given_upto=O["given"])
            cost["meter"] = 1
            if tr is not None and all(s is not None for s in tr["S"]):
                from tracefix.issues.reasoning import diagnose as rdiag
                rs = {**rdiag(tr["S"], tr["claims"], SIG[key]), "S": tr["S"]}
                met = {"sentences": tr["sentences"]}
        O["rs"], O["met"] = rs, met                                     # read once per output
    mv = None
    if cls == "box right, mask failed" and O["box"]:
        tb = (ctx.MV.get(cs.key) or {}).get("dice_c")
        if tb is None:
            cache = cs.__dict__.setdefault("_true", {})
            if "d" not in cache:
                mk, _, _ = RR.act(G, cs, RP.tight(cs.gt)); cache["d"] = float(dice(mk, cs.gt))
            tb = cache["d"]
        best = 0.0
        for b in RP.search_boxes([float(v) for v in O["box"]], cs.W, cs.H):
            mk, _, _ = RR.act(G, cs, b)
            best = max(best, float(dice(mk, cs.gt)))
        cost["search_dec"] = 27
        mv = {"search": [best], "dice_c": tb}
    fr = {"key": cs.key, "target": cs.c["target"], "twin": cs.c.get("twin", ""), "class": cls, "centre": centre or "",
          "ratio": ratio if ratio is not None else 0.0, "laterality": f.get("cause_s2"), "dice": float(dice(O["mask"], cs.gt))}
    read = True if treated else f.get("perception_read")
    st, part, iss, ex = walk(ctx.nm, fr, read, rs if isinstance(rs, dict) else None, met, mv,
                             ctx.l0 and not O["placed"], ctx.lim, half)
    return st, part, iss, ex, {"half": half, "class": cls, "meter": (rs or {}).get("verdict") if isinstance(rs, dict) else None,
                               "search_best": (mv or {}).get("search", [None])[0]}, cost


# ----------------------------------------------------------------------------------------------------- policies
def sc_count(ctx, first_arm):
    """Sample count of self-consistency, N = max(generations of the matched repair, 4): 8 only where Re-decode is
    matched and its chosen N is 8."""
    return 8 if (first_arm == "rd" and ctx.ch["rd"] == "8") else 4


def generic_round(ctx, cs, policy, r, hist, n):
    from tracefix import generic as GN
    q = cs.c["query"]
    if policy in ("sc", "rr"):
        idx = list(range(n * (r - 1), n * r))
        S = [sample(ctx, cs, i, q) for i in idx]
        if policy == "rr":
            o = S[0]; info = {"seed_i": idx[0], "n_gen": 1, "n_dec": 0 if ctx.key == "lens" else 1}
        else:
            j, sides = GN.vote(S, cs.mid, cs.W, by_mask=(ctx.key == "lens"))
            o = S[j]; info = {"seeds_i": [idx[0], idx[-1]], "chosen": idx[j], "sides": sides, "n_gen": n,
                              "n_dec": 0 if ctx.key == "lens" else n}
        return {"mask": o["mask"], "box": own_box(ctx.model, o, o["mask"]), "text": o.get("text") or "", "given": 0,
                "trace": "new", "placed": False, "rs_lf": "stale"}, info
    o = GN.refine(ctx.model, cs.img, q, hist)
    hist.append(o["text"])
    return {"mask": o["mask"], "box": own_box(ctx.model, o, o["mask"]), "text": o["text"] or "", "given": 0, "trace": "new",
            "placed": False, "rs_lf": "stale"}, {"turn": r, "n_gen": 1, "n_dec": 0 if ctx.key == "lens" else 1}


def run_policy(ctx, f, cs, policy):
    """Rounds 1..3 of one policy on one failure -> rows, masks."""
    rows, masks = [], {}
    O = state0(ctx, f, cs)
    issue, tried, treated = f["issue"], [], False
    kstar = (ctx.RS.get(cs.key) or {}).get("step") or RR._kstar(f)
    hist = [O["text"]]
    for r in range(1, ROUNDS + 1):
        t0 = time.time()
        row = {"key": cs.key, "policy": policy, "round": r, "issue_before": issue}
        if policy in ("matched", "mismatched"):
            arm = policy_arm(policy, ctx.key, issue)
            if arm is None or arm in tried:
                rows.append({**row, "arm": arm, "stop": "no repair for this issue" if arm is None else "repair already applied",
                             "resolved": False, "dice": float(dice(O["mask"], cs.gt))})
                break
            O, info = apply(ctx, cs, O, arm, kstar)
            tried.append(arm); treated = treated or arm == "pz"
        else:
            arm = policy
            g, info = generic_round(ctx, cs, policy, r, hist, sc_count(ctx, matched_arm(ctx.key, f["issue"])))
            O = {**O, **g}
        d = float(dice(O["mask"], cs.gt))
        row.update({"arm": arm, "info": {k: v for k, v in info.items() if k not in ("texts",)}, "dice": d, "resolved": d >= 0.5,
                    "half_lf": int(RP.half_lf(O["mask"], cs.mid) * cs.sign)})
        masks[f"{policy}_r{r}"] = O["mask"]
        if d < 0.5 and policy in ("matched", "mismatched"):
            st, part, iss, ex, reads, cost = recheck(ctx, f, cs, O, treated)
            row.update({"stage_after": st, "issue_after": iss, "explanation_after": ex, "reads": reads, "recheck_cost": cost})
            issue = iss
            if isinstance(O.get("rs"), dict) and O["rs"].get("verdict") == "reasoning-caused":
                kstar = O["rs"].get("step") or 1
        row["secs"] = round(time.time() - t0, 1)
        rows.append(row)
        if d >= 0.5:
            break
    return rows, masks


# ----------------------------------------------------------------------------------------------------- product mode
LF_ARM = {"P-Z": "pz", "R-S": "rs", "R-D": "rd", "L-P": "lp", "L-W": "lw", "L-F": "lf", "L-V": "lv", "L-Z": "lz", "M-B": "mb"}
PRODUCT_POLICIES = ("tracefix", "sc", "sr", "rr")


LF_FAMILY = {"perception": "perception", "place": "wrong place", "size": "wrong size", "mask": "mask",
             "reasoning": "reasoning", "side": "wrong side"}


def lf_all_flags(R, check, family):
    """(precision, flags) of a label-free check over every case of the design split that it flags: its calls on
    failures (true positives = precision x calls) plus the correct outputs that it is the first check to flag."""
    c = R["checks"][check]
    tp = round((c.get("precision") or 0.0) * c["lf_calls"])
    n = c["lf_calls"] + R.get("successes_flagged_by", {}).get(family, 0)
    return (tp / n if n else None), n


def lf_variants(key, amended=True):
    """The label-free checks that passed validation on the design split (results/repair/labelfree_devb.json,
    `labelfree_walk.py`); a check that failed is off. By default a check also needs a precision >= 0.75 over every
    case of the design split that it flags (failures and correct outputs), with at least 5 flags; False as the second
    argument drops this condition."""
    R = json.loads((RR.OUT / "labelfree_devb.json").read_text())[NAME[key]]
    ch = R["chosen"]
    var = {n: (None if ch.get(n) in (None, "no label-free check") else ch[n]) for n in ("perception", "place", "size", "mask")}
    var["reasoning"] = bool(R["checks"].get("reasoning", {}).get("passes")) if key in ("vr", "medreasoner") else False
    var["side"] = bool(R["checks"]["wrong side"]["passes"])
    if amended:
        for n in ("perception", "place", "size", "mask"):
            if var[n]:
                p, k = lf_all_flags(R, f"{n} {var[n]}", LF_FAMILY[n])
                if k < 5 or p < 0.75:
                    var[n] = None
        for n, check in (("reasoning", "reasoning"), ("side", "wrong side")):
            if var[n]:
                p, k = lf_all_flags(R, check, LF_FAMILY[n])
                var[n] = bool(k >= 5 and p >= 0.75)
    return var


def recheck_lf(ctx, cs, O, var, treated):
    """The label-free walk (`labelfree_walk.LFModel`) on an output -> (check, repair, source, flags, cost). Perception
    reads the input, so it is carried over (after Zoom in the stage counts as treated). The meter is re-read with the
    label-free midline on a new rationale written on the same image when the output is not on the convention side; it
    is carried over after a box-level repair and not read after Zoom in or Flip and check. The cause of a wrong side
    read before any repair is carried over."""
    from tracefix.issues.sidepref import FRAME
    LF, k = ctx.lf, cs.key
    fl = LF.flags(k, O["mask"], O["box"])
    if treated:
        fl = {**fl, "perc_r0": False, "perc_r1": False}
    cost = {"meter": 0}
    meter = None
    if ctx.key in ("vr", "medreasoner") and fl["h"] != 1 and var.get("reasoning"):
        if O.get("rs_lf") == "stale":
            img, _, _, _, W = ctx.met.geometry(cs.c)
            m_cut = LF.geo[k][1] * FRAME / W
            o_right = RP.conv_sign(cs.c["target"]) > 0
            tr = ctx.met.trajectory({**cs.c, "query": O["query"]}, img, m_cut, o_right, O["text"], given_upto=O["given"])
            cost["meter"] = 1
            if tr is not None and all(x is not None for x in tr["S"]):
                from tracefix.issues.reasoning import diagnose as rdiag
                v = rdiag(tr["S"], tr["claims"], SIG[ctx.key])
                O["rs_lf"] = (v["verdict"], "re-read", v.get("step"))
            else:
                O["rs_lf"] = (None, "unreadable", None)
        meter = O["rs_lf"][:2] if isinstance(O.get("rs_lf"), tuple) else None
    elif O.get("rs_lf") == "stale":
        O["rs_lf"] = (None, "not needed", None)
    check, repair, src = LF.walk(k, fl, var, meter=meter, cause=LF.cause0(k), l0=LF.l0 and not O["placed"])
    return check, repair, src, fl, cost


def lf_kstar(ctx, k, O):
    """k* for Edit the sentence from label-free reads only: the loop's re-read of the meter, else the re-read before
    any repair, else (design split, midlines within TOL) the stored read that was reused; none -> sentence 1."""
    if isinstance(O.get("rs_lf"), tuple) and len(O["rs_lf"]) > 2 and O["rs_lf"][2]:
        return O["rs_lf"][2], "loop re-read"
    rr = ctx.lf.RR[("meter", k)].get("native") or {}
    if rr.get("verdict_lf"):
        return (rr.get("step_lf") or 1), "round-0 re-read"
    if ctx.lf.meter0(k)[1] == "reused" and ctx.lf.MET_step.get(k):
        return ctx.lf.MET_step[k], "stored read, reused"
    return 1, "default"


def run_product(ctx, cs, policy, var):
    """One case without reference masks (`--mode product`): the label-free walk names the issue, the policy acts, the
    walk re-checks; stop at "no issue" (resolved in the tool's own terms), a pending read, a repeated or missing
    repair, or after 3 rounds. Dice is computed for scoring only."""
    rows, masks = [], {}
    O = state0(ctx, {"key": cs.key}, cs)
    tried, treated = [], False
    hist = [O["text"]]
    check, repair, src, fl, cost = recheck_lf(ctx, cs, O, var, treated)
    n = sc_count(ctx, LF_ARM.get(repair))
    d0 = float(dice(O["mask"], cs.gt))
    for r in range(1, ROUNDS + 1):
        t0 = time.time()
        row = {"key": cs.key, "policy": policy, "round": r, "check_before": check, "repair_named": repair, "src_before": src,
               "dice0": d0, "dice_before": float(dice(O["mask"], cs.gt)), "native_success": d0 >= 0.5}
        if check in ("no issue", "pending"):
            rows.append({**row, "stop": check, "dice": float(dice(O["mask"], cs.gt))})
            break
        if policy == "tracefix":
            arm = LF_ARM.get(repair)
            if arm is None or arm in tried:
                rows.append({**row, "arm": arm, "stop": "no repair for this issue" if arm is None else "repair already applied",
                             "dice": float(dice(O["mask"], cs.gt))})
                break
            ks, ks_src = lf_kstar(ctx, cs.key, O)
            O, info = apply(ctx, cs, O, arm, ks)
            if arm == "rs":
                info = {**info, "kstar": [ks, ks_src]}
            tried.append(arm); treated = treated or arm == "pz"
        else:
            arm = policy
            g, info = generic_round(ctx, cs, policy, r, hist, n)
            O = {**O, **g}
        masks[f"{policy}_r{r}"] = O["mask"]
        check, repair, src, fl, cost = recheck_lf(ctx, cs, O, var, treated)
        d = float(dice(O["mask"], cs.gt))
        rows.append({**row, "arm": arm, "info": {k2: v for k2, v in info.items() if k2 != "texts"}, "dice": d,
                     "check_after": check, "repair_after": repair, "src_after": src, "recheck_cost": cost,
                     "secs": round(time.time() - t0, 1)})
        if check == "no issue":
            break
    return rows, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(NAME)); ap.add_argument("--policies", default="", help="default: all of the mode's policies")
    ap.add_argument("--cohort", default="totalseg_c1_devb"); ap.add_argument("--stage", default="results/stage/stage_c1.json")
    ap.add_argument("--keys", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--mode", choices=("audit", "product"), default="audit")
    ap.add_argument("--lz", choices=("extent", "fixed"), default="extent", help="Re-fit the box version (fixed = the first version, used on the design split)")
    a = ap.parse_args()
    ctx = Ctx(a.model, a.cohort, a.stage, a.lz)
    if a.mode == "product":
        return main_product(a, ctx)
    pols = a.policies.split(",") if a.policies else list(POLICIES)
    if set(pols) - set(POLICIES):
        raise SystemExit(f"not audit policies: {sorted(set(pols) - set(POLICIES))}")
    stage = ctx.stage
    if a.keys:
        stage = [f for f in stage if f["key"] in a.keys.split(",")]
    if a.limit:
        stage = stage[:a.limit]
    fo = OUT / f"{a.cohort}_{a.model}.jsonl"
    done = {(r["key"], r["policy"]) for r in jl(fo)}
    todo = [(f, p) for f in stage for p in pols if (f["key"], p) not in done]
    first = collections.Counter((p, policy_arm(p, a.model, f["issue"]) if p in ("matched", "mismatched") else p) for f, p in todo)
    print(f"{ctx.nm}: {len(stage)} failures, {len(todo)} (failure, policy) loops; variants {ctx.ch} ({ctx.ch_source}); "
          f"L0 {ctx.l0}; R-D samples stored for {len(ctx.rd_store)}", flush=True)
    print("first arms:", dict(first), flush=True)
    if a.dry or not todo:
        return
    ctx.load()
    OUT.mkdir(parents=True, exist_ok=True)
    md = OUT / f"masks/{a.cohort}_{a.model}"; md.mkdir(parents=True, exist_ok=True)
    by = collections.defaultdict(list)
    for f, p in todo:
        by[f["key"]].append((f, p))
    for k, jobs in by.items():
        cs = ctx.case(k)
        for f, p in jobs:
            rows, masks = run_policy(ctx, f, cs, p)
            prev = dict(np.load(md / f"{k}.npz")) if (md / f"{k}.npz").exists() else {}
            np.savez_compressed(md / f"{k}.npz", **prev, **masks)
            with open(fo, "a") as fh:
                for r in rows:
                    fh.write(json.dumps({**r, "target": f["target"], "native_dice": f["dice"], "stage0": f["stage"]}) + "\n")
            print(k, p, " → ".join(f"{r.get('arm')}:{r['dice']:.2f}" + ("✓" if r["resolved"] else "") for r in rows),
                  f"| {rows[-1].get('stop') or rows[-1].get('issue_after') or ''}", flush=True)
    print(f"LOOP {a.model} {a.cohort} complete", flush=True)


def main_product(a, ctx):
    from labelfree_walk import LFModel
    pols = a.policies.split(",") if a.policies else list(PRODUCT_POLICIES)
    if set(pols) - set(PRODUCT_POLICIES):
        raise SystemExit(f"not product policies: {sorted(set(pols) - set(PRODUCT_POLICIES))}")
    ctx.lf = LFModel(a.model, a.cohort)
    var = lf_variants(a.model)
    keys = list(ctx.coh)
    if a.keys:
        keys = [k for k in keys if k in a.keys.split(",")]
    if a.limit:
        keys = keys[:a.limit]
    fo = OUT / f"{a.cohort}_{a.model}_product.jsonl"
    done = {(r["key"], r["policy"]) for r in jl(fo)}
    todo = [(k, p) for k in keys for p in pols if (k, p) not in done]
    flagged = collections.Counter(ctx.lf.walk(k, ctx.lf.flags(k, ctx.lf.masks[k]["native"], ctx.lf.own_box(k)), var)[0] for k in keys)
    print(f"{ctx.nm} product mode: {len(keys)} cases, {len(todo)} (case, policy) loops; label-free checks {var}; "
          f"round-0 checks {dict(flagged)}", flush=True)
    if a.dry or not todo:
        return
    ctx.load()
    OUT.mkdir(parents=True, exist_ok=True)
    md = OUT / f"masks/{a.cohort}_{a.model}_product"; md.mkdir(parents=True, exist_ok=True)
    by = collections.defaultdict(list)
    for k, p in todo:
        by[k].append(p)
    for k, ps in by.items():
        cs = ctx.case(k)
        for p in ps:
            rows, masks = run_product(ctx, cs, p, var)
            prev = dict(np.load(md / f"{k}.npz")) if (md / f"{k}.npz").exists() else {}
            if masks:
                np.savez_compressed(md / f"{k}.npz", **prev, **masks)
            with open(fo, "a") as fh:
                for r in rows:
                    fh.write(json.dumps({**r, "target": ctx.coh[k]["target"]}) + "\n")
            print(k, p, rows[0]["check_before"], "→", " → ".join(f"{r.get('arm')}:{r['dice']:.2f}" for r in rows if r.get("arm")),
                  f"| {rows[-1].get('stop') or rows[-1].get('check_after')}", flush=True)
    print(f"PRODUCT {a.model} {a.cohort} complete", flush=True)


if __name__ == "__main__":
    main()
