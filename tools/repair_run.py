#!/usr/bin/env python3
"""Single repairs on the failures of the design split, run to choose the repair variants.

Every failure of the design split, with the issue that the stage walk with reference masks names for it
(results/stage/stage_c1.json), receives the repairs planned for that issue (`plan`), once each, in every variant to be
chosen between; `repair_read.py` then applies the choosing rules. The loop (`loop_run.py`) calls the same repair
functions on the current output. In the code a repair is an "arm" (`--arms`, `arm_<key>`). For LENS the script
re-executes itself under the Python of the LENS environment (`LENS_PYTHON`).

Each repair acts where its issue acts and keeps everything else the model's own (greedy decoding unless the repair
samples).
  ra   Anchor the convention (a control): "<think> " + the opening sentence of `tracefix.repair.ra_text`, wording a or
       b, then the model writes the rest (VisionReasoner, MedReasoner)
  rs   Edit the sentence: the model's own text up to sentence k*, then sentence k* with every image-side claim
       rewritten to the side given by the convention (if no claim was changed: "The {name} is on the {side} side of
       the image."); the model continues
  rd   Re-decode: 8 answers sampled at temperature 0.7 (top-p 1, top-k off; seeds from the case key and i); among
       those whose box lies on the convention side, the one with the highest mean token log-probability; if none
       does, the model's own output is kept. The choice is recorded over the first 4 and over all 8 samples, the two
       sample counts to choose between
  lw   Restate the side: the request rewritten in image terms, wording a or b (LENS, VisionReasoner, MedReasoner)
  lp   Move the box: centred on the top-1 probe token, or on the centroid of the top-3 probe tokens, on the convention
       side of the midline; size from the size table (`size_table`); the model's own decoder
  lz   Re-fit the box: the model's own box (LENS: the tight box of its own mask) rescaled about its centre to that
       size (`arm_lz`); the loop uses the extent version, `arm_lz_extent`
  lv   Verify the side: the model's own box mirrored about the midline; taken if the probe reads the organ inside the
       mirrored box (maximum logit >= 0), else the model's own output is kept
  mb   Search nearby boxes: of the 27 boxes around the model's own box, the one that the model's own decoder scores
       highest
  pz   Zoom in: a window of half the width and height of the image, centred on the model's own box (no output: the
       peak of the probe on the convention side), enlarged to the image size; the model runs on it and the mask is
       mapped back
Flip and check (`lf`) needs no new run on the design split: `repair_read.py` reads it from the stored runs on the
mirrored image.
The repairs use label-free inputs only: the midline from the CT, the side from the display convention, and the probes
and the size table fitted on the design split. Dice and the image half of the mask with reference masks are computed
afterwards, for scoring only.
Reads the model's own runs and masks (results/laterality/<model>_<cohort>.jsonl, results/laterality/masks/<model>/),
the probe maps (results/repair/probe_maps_<model>.npz, `repair_probe_maps.py`) and k* of the pointing meter
(results/reasoning/reasoning_c1.json); writes the size table results/repair/sizes_<model>.json if it is missing.
Records results/repair/<cohort>_<model>.jsonl (resumable per key|arm|variant); masks in
results/repair/masks/<cohort>_<model>/. `--limit N` runs at most N failures per repair.
Usage: repair_run.py <model> --arms ra,lw,rd,lp,lz,lv,mb,pz,rs [--cohort totalseg_c1_devb] [--limit N]
"""
import argparse, collections, json, os, pathlib, re, sys, time, zlib
LENS_PY = os.environ.get("LENS_PYTHON", "/opt/anaconda3/envs/lens/bin/python")
if len(sys.argv) > 1 and sys.argv[1] == "lens" and os.path.realpath(sys.executable) != os.path.realpath(LENS_PY):
    os.execv(LENS_PY, [LENS_PY] + sys.argv)
import numpy as np
from PIL import Image
P3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3)); sys.path.insert(0, str(P3 / "tools"))
from tracefix.data import totalseg as TS
from tracefix import repair as RP
from tracefix.scoring import dice
from tracefix.issues.reasoning import sentence_bounds, names

NAME = {"medgemma": "MedGemma-4B", "lens": "LENS-3B", "vr": "VisionReasoner-7B", "medreasoner": "MedReasoner-7B"}
OUT = P3 / "results/repair"
T_SAMPLE, N_RD = 0.7, 8
LV_TAU = 0.0                                       # probe logit 0 = probability 0.5
MIN_SUCC = 3
WRONG_SIDE_ISSUES = ("laterality: side word mapped to the wrong image side", "laterality: side word inverted")
LP_ISSUES = ("wrong place", "needs a different box", "L0 box does not follow the request")
LV_ISSUES = ("laterality: twin preferred by appearance", "laterality: side undecided",
             "laterality: twin preferred, no single driver", "laterality: side readout disagrees with the output")


def organ(t):
    return t.replace("_left", "").replace("_right", "")


# ----------------------------------------------------------------------------------------------------- the model
class Model:
    def __init__(self, key):
        self.key = key
        if key == "vr":
            from tracefix.adapters.vr import VisionReasonerStages as M
        elif key == "lens":
            from tracefix.adapters.lens import LENSStages as M
        elif key == "medreasoner":
            from tracefix.adapters.hf_models import MedReasonerStages as M
        else:
            from tracefix.adapters.hf_models import MedGemmaStages as M
        self.M = M()

    # -- text paths
    def native(self, img, query):
        o = self.M.native(img, query=query)
        self._set = None                                   # the model's own pipeline may have reset its decoder's image
        return o

    def generate(self, img, prefix, query, seed=None):
        """Greedy (seed None) or sampled continuation from `prefix` -> (out dict, mean token log-prob)."""
        import torch
        kw = {"do_sample": False} if seed is None else {"do_sample": True, "temperature": T_SAMPLE, "top_p": 1.0, "top_k": 0}
        if seed is not None:
            torch.manual_seed(seed)
        if self.key == "vr":
            M = self.M; b = M.battery
            inp = M._inputs(img, prefix, query); plen = inp["input_ids"].shape[1]
            with torch.no_grad():
                g = b.rm.generate(**inp, use_cache=True, max_new_tokens=b.MAX_NEW, output_scores=True,
                                  return_dict_in_generate=True, **kw)
            lp = self._lp(b.rm, g)
            txt = prefix + b.proc.batch_decode([g.sequences[0][plen:]], skip_special_tokens=True)[0]
            del g, inp
            W, H = img.size
            boxes, points, think, _ = M.m.extract_bbox_points_think(txt, W / M.m.resize_size, H / M.m.resize_size)
            return {"text": txt, "boxes": [list(map(float, x)) for x in boxes], "points": [list(map(float, p)) for p in points]}, lp
        if self.key == "medreasoner":
            import ast
            from tracefix.adapters.hf_models import R
            a = self.M.a
            w, h = img.size
            im = img.resize((840, 840), Image.BICUBIC)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                                  {"type": "text", "text": R.MEDREASONER_PROMPT.replace("{question}", query)}]}]
            text = a.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
            inp = a.proc(text=[text], images=[im], return_tensors="pt").to(R.DEVICE); plen = inp["input_ids"].shape[1]
            with torch.no_grad():
                g = a.m.generate(**inp, max_new_tokens=1024, repetition_penalty=1.05, output_scores=True,
                                 return_dict_in_generate=True, **kw)
            lp = self._lp(a.m, g)
            txt = prefix + a.proc.batch_decode(g.sequences[:, plen:], skip_special_tokens=True)[0]
            del g, inp
            m = re.search(r"<answer>(.*?)</answer>", txt, flags=re.S)
            box, pts = [], []
            if m:
                try:
                    try:
                        ans = ast.literal_eval(m.group(1).strip())
                    except Exception:                                           # noqa: BLE001
                        ans = json.loads(m.group(1).strip())
                    sx, sy = w / 840, h / 840
                    bb = ans["bbox"]
                    box = [R.clip_box([bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy], w, h)]
                    pts = [[p[0] * sx, p[1] * sy] for p in (ans["points_1"], ans["points_2"])]
                except Exception:                                               # noqa: BLE001 — scored as failure
                    box, pts = [], []
            return {"text": txt, "boxes": [list(map(float, b)) for b in box], "points": pts}, lp
        raise ValueError(f"generate() is for the reasoning models, not {self.key}")

    @staticmethod
    def _lp(lm, g):
        try:
            ts = lm.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)[0]
            ts = ts[np.isfinite(ts.float().cpu().numpy())]
            return float(ts.float().mean().cpu()) if len(ts) else None
        except Exception:                                                       # noqa: BLE001
            return None

    # -- the decoder
    def decode(self, img, box, points=None):
        """(mask, decoder's own score) for a box (and the model's points) through the model's own decoder."""
        import torch
        rgb = np.asarray(img)
        if self.key == "lens":
            return self._lens(img, box)
        if self.key == "vr":
            pred = self.M.m.segmentation_model
            if getattr(self, "_set", None) is not img:
                pred.set_image(img); self._set = img
            pt = points or [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]]
            masks, scores, _ = pred.predict(point_coords=[list(map(int, pt[0]))], point_labels=[1], box=list(map(int, box)))
            i = int(np.argmax(scores))
            return np.asarray(masks[i]).astype(bool), float(scores[i])
        pred = self.M.a.dec
        if getattr(self, "_set", None) is not img:
            pred.set_image(rgb); self._set = img
        kw = {"box": np.asarray(box, dtype=np.float32)[None], "multimask_output": False}
        if self.key == "medreasoner":
            pts = points or [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]] * 2
            kw["point_coords"] = np.asarray(pts, dtype=np.float32); kw["point_labels"] = np.ones(len(pts), dtype=np.int32)
        masks, scores, _ = pred.predict(**kw)
        return np.asarray(masks[0]) > 0, float(np.asarray(scores).reshape(-1)[0])

    def _lens(self, img, box):
        import torch
        from tracefix.adapters.lens import NL, DEVICE, DTYPE
        m = self.M.model
        if getattr(self, "_set", None) is not img:
            d = NL.preprocess(img)
            si = d["sam_image"].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
            with torch.no_grad():
                bo = m.sam.forward_image(si)
                _, emb, _, _ = m.sam._prepare_backbone_features(bo)
            emb = [e.to(DTYPE) for e in emb]
            if m.sam.directly_add_no_mem_embed:
                emb[-1] = emb[-1] + m.sam.no_mem_embed
            self._feats = [f.permute(1, 2, 0).view(1, -1, *fs) for f, fs in zip(emb[::-1], m._bb_feat_sizes[::-1])][::-1]
            self._hw = d["ori_hw"]; self._set = img
        h, w = self._hw
        x1, y1, x2, y2 = box
        b = torch.tensor([[x1 * 1024 / w, y1 * 1024 / h, (x2 + 1) * 1024 / w, (y2 + 1) * 1024 / h]], device=DEVICE, dtype=torch.float32)
        with torch.no_grad():
            sp, de = m.sam.sam_prompt_encoder(points=None, boxes=b, masks=None, text_embeds=None)
            low, iou, _, _ = m.sam.sam_mask_decoder(image_embeddings=self._feats[-1], image_pe=m.sam.sam_prompt_encoder.get_dense_pe(),
                                                    sparse_prompt_embeddings=sp.to(DTYPE), dense_prompt_embeddings=de.to(DTYPE),
                                                    multimask_output=False, repeat_image=True, high_res_features=self._feats[:-1])
            mk = m.postprocess_masks(low, orig_hw=(h, w))[0].float().cpu().numpy() > 0
        return (mk.any(0) if mk.ndim == 3 else mk), float(iou.float().reshape(-1)[0].cpu())


# ----------------------------------------------------------------------------------------------------- inputs
class Case:
    def __init__(self, c, model, pres, nat, mask, pmap):
        self.c, self.key, self.pres = c, c["key"], pres
        rgb, lab = TS.present(c["case_id"], c["z"], pres)
        hu = TS.present_hu(c["case_id"], c["z"], pres)[0]
        self.img, self.lab = Image.fromarray(rgb), lab
        self.gt = lab == TS.label_id(c["target"])
        self.W, self.H = self.img.size
        self.mid, self.mid_src = RP.image_midline(hu)
        self.sign = RP.conv_sign(c["target"])
        self.nat, self.nat_mask, self.pmap = nat, mask, pmap
        loc = nat.get("localisation") or {}
        bx = loc.get("boxes") or []
        self.box = [float(v) for v in bx[0]] if bx else (RP.tight(mask) if model == "lens" else None)
        self.points = [[float(v) for v in p] for p in (loc.get("points") or [])]

    def tokens(self):
        """(logit, x, y) of every probe token, token centres in image pixels."""
        gh, gw = self.pmap.shape
        ii, jj = np.mgrid[0:gh, 0:gw]
        return self.pmap.ravel(), ((jj.ravel() + 0.5) * self.W / gw), ((ii.ravel() + 0.5) * self.H / gh)

    def conv_tokens(self):
        s, x, y = self.tokens()
        on = (x > self.mid) if self.sign > 0 else (x < self.mid)
        return s[on], x[on], y[on]

    def probe_in(self, box):
        s, x, y = self.tokens()
        inside = (x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])
        return float(s[inside].max()) if inside.any() else None


def size_table(model, nat, masks, coh):
    """Size table of Move the box and of the fixed-size Re-fit the box. Per organ: the median width and height of the
    model's boxes on its correct outputs in the cohort (LENS: the tight box of its mask). An organ with fewer than
    MIN_SUCC correct outputs takes the median tight box of the reference masks over the cohort, scaled by the model's
    median linear size ratio (square root of box area over tight-box area) on its correct outputs."""
    own, ratio, org_box = collections.defaultdict(list), [], collections.defaultdict(list)
    for c in coh:
        k = c["key"]
        lab = TS.present(c["case_id"], c["z"], TS.PRESENTATION[model])[1]
        tb = RP.tight(lab == TS.label_id(c["target"]))
        org_box[organ(c["target"])].append((tb[2] - tb[0] + 1, tb[3] - tb[1] + 1))
        r = nat.get(k)
        if r is None or r["mask"]["dice"] < 0.5:
            continue
        b = RP.tight(masks[k]) if model == "lens" else [float(v) for v in r["localisation"]["boxes"][0]]
        bw, bh = b[2] - b[0] + (1 if model == "lens" else 0), b[3] - b[1] + (1 if model == "lens" else 0)
        own[organ(c["target"])].append((bw, bh))
        ratio.append(np.sqrt(bw * bh / ((tb[2] - tb[0] + 1) * (tb[3] - tb[1] + 1))))
    rr = float(np.median(ratio)) if ratio else 1.0
    out = {}
    for o, v in org_box.items():
        if len(own[o]) >= MIN_SUCC:
            out[o] = {"wh": [float(np.median([a for a, _ in own[o]])), float(np.median([b for _, b in own[o]]))],
                      "source": f"own successes (n {len(own[o])})"}
        else:
            out[o] = {"wh": [float(np.median([a for a, _ in v]) * rr), float(np.median([b for _, b in v]) * rr)],
                      "source": f"organ median x own success ratio {rr:.2f} (own successes {len(own[o])})"}
    return out


# ----------------------------------------------------------------------------------------------------- arms
def score(cs, mk):
    from c1b_read import rel_half
    return {"dice": float(dice(mk, cs.gt)), "half_lf": int(RP.half_lf(mk, cs.mid) * cs.sign),
            "half_lab": int(rel_half(mk, cs.c, cs.pres, "native"))}


def from_text(model, cs, out):
    """Decode a generated answer through the model's own decoder (VisionReasoner, MedReasoner)."""
    if not out["boxes"]:
        return np.zeros((cs.H, cs.W), bool), None
    box = out["boxes"][0]
    pts = out["points"][:1] if model.key == "vr" else (out["points"] or None)
    return model.decode(cs.img, box, pts)


def arm_ra(model, cs, w):
    pre = "<think> " + RP.ra_text(cs.c, w)
    out, _ = model.generate(cs.img, pre, cs.c["query"])
    mk, _ = from_text(model, cs, out)
    return mk, {"text": out["text"], "box": out["boxes"][:1], "n_gen": 1, "n_dec": 1}


def arm_rs(model, cs, k):
    full = cs.nat["reasoning"]["full"]
    B, spans = sentence_bounds(full)
    a, e = spans[k - 1]
    new, n = RP.rs_rewrite(full[a:e], RP.CONV_SIDE[cs.c["target"]])
    if n == 0:
        new = f"The {names(cs.c)[0]} is on the {RP.CONV_SIDE[cs.c['target']]} side of the image."
    out, _ = model.generate(cs.img, full[:a] + new, cs.c["query"])
    mk, _ = from_text(model, cs, out)
    return mk, {"text": out["text"], "box": out["boxes"][:1], "rewritten": new, "claims_rewritten": n, "n_gen": 1, "n_dec": 1}


def arm_rd(model, cs):
    samp = []
    for i in range(N_RD):
        out, lp = model.generate(cs.img, "", cs.c["query"], seed=zlib.crc32(f"{cs.key}|rd|{i}".encode()))
        side = RP.box_half(out["boxes"][0], cs.mid, cs.W) * cs.sign if out["boxes"] else 0
        samp.append({"box": out["boxes"][:1], "points": out["points"], "lp": lp, "side": side, "text": out["text"]})
    res = {}
    for n in (4, 8):
        ok = [j for j in range(n) if samp[j]["side"] == 1]
        if ok:
            j = max(ok, key=lambda j: samp[j]["lp"] if samp[j]["lp"] is not None else -1e9)
            o = {"boxes": samp[j]["box"], "points": samp[j]["points"]}
            mk, _ = from_text(model, cs, o)
        else:
            j, mk = None, cs.nat_mask
        res[n] = (mk, j)
    return res, {"samples": [{k: v for k, v in s.items() if k != "text"} for s in samp],
                 "texts": [s["text"] for s in samp], "n_gen": N_RD}


def arm_lw(model, cs, w):
    o = model.native(cs.img, RP.lw_query(cs.c, w))
    return o["mask_array"], {"query": RP.lw_query(cs.c, w), "text": o["reasoning"].get("full"),
                             "box": (o["localisation"].get("boxes") or [])[:1], "n_gen": 1, "n_dec": 1}


def act(model, cs, box, point=None):
    box = RP.clip(box, cs.W, cs.H)
    px, py = point if point else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    pts = [[px, py]] if model.key == "vr" else ([[px, py], [px, py]] if model.key == "medreasoner" else None)
    mk, sc = model.decode(cs.img, box, pts)
    return mk, sc, box


def arm_lp(model, cs, how, sizes):
    s, x, y = cs.conv_tokens()
    o = np.argsort(s)[::-1]
    cx, cy = (x[o[0]], y[o[0]]) if how == "top1" else (x[o[:3]].mean(), y[o[:3]].mean())
    bw, bh = sizes[organ(cs.c["target"])]["wh"]
    mk, sc, box = act(model, cs, RP.centred(cx, cy, bw, bh))
    return mk, {"box": box, "decoder_score": sc, "centre": [float(cx), float(cy)], "n_dec": 1}


LZ_DELTA = 5.0    # extent version of Re-fit the box: delta in logits, chosen on the design split (candidates 3 and 5)


def arm_lz_extent(model, cs, delta=LZ_DELTA):
    """Re-fit the box (`lz`) as the loop runs it by default: the extent of the organ in the model's probe map around
    the current box (`tracefix.repair.probe_extent_box`, label-free), then one decoder call. `arm_lz`, the version
    with the fixed median size, is the one `main` runs on the design split."""
    if not cs.box:
        return cs.nat_mask, {"skipped": "no own box", "n_dec": 0}
    eb = RP.probe_extent_box(cs.pmap, cs.W, cs.H, [float(v) for v in cs.box], cs.sign, cs.mid, delta)
    mk, sc, box = act(model, cs, eb)
    return mk, {"box": box, "decoder_score": sc, "n_dec": 1, "lz": "extent", "delta": delta,
                "start_box": [float(v) for v in cs.box]}


def arm_lz(model, cs, sizes):
    if not cs.box:
        return cs.nat_mask, {"skipped": "no own box", "n_dec": 0}
    b = cs.box
    bw, bh = sizes[organ(cs.c["target"])]["wh"]
    mk, sc, box = act(model, cs, RP.centred((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, bw, bh))
    return mk, {"box": box, "decoder_score": sc, "n_dec": 1}


def arm_lv(model, cs):
    if not cs.box:
        return cs.nat_mask, {"skipped": "no own box", "n_dec": 0}
    mb = RP.clip(RP.mirror_box(cs.box, cs.mid), cs.W, cs.H)
    pin = cs.probe_in(mb)
    if pin is None or pin < LV_TAU:
        return cs.nat_mask, {"mirror_box": mb, "probe_in_mirror": pin, "taken": False, "n_dec": 0}
    pt = None
    if cs.points:
        pt = (2 * cs.mid - cs.points[0][0], cs.points[0][1])
    mk, sc, box = act(model, cs, mb, pt)
    return mk, {"mirror_box": mb, "probe_in_mirror": pin, "taken": True, "decoder_score": sc, "n_dec": 1}


def arm_mb(model, cs):
    if not cs.box:
        return cs.nat_mask, {"skipped": "no own box", "n_dec": 0}
    best = None
    for b in RP.search_boxes(cs.box, cs.W, cs.H):
        mk, sc, box = act(model, cs, b)
        if best is None or sc > best[1]:
            best = (mk, sc, box)
    return best[0], {"box": best[2], "decoder_score": best[1], "n_dec": 27}


def arm_pz(model, cs):
    if cs.box:
        cx, cy = (cs.box[0] + cs.box[2]) / 2, (cs.box[1] + cs.box[3]) / 2
    else:
        s, x, y = cs.conv_tokens(); j = int(np.argmax(s)); cx, cy = x[j], y[j]
    ww, wh = cs.W // 2, cs.H // 2
    x0 = int(min(max(cx - ww / 2, 0), cs.W - ww)); y0 = int(min(max(cy - wh / 2, 0), cs.H - wh))
    crop = cs.img.crop((x0, y0, x0 + ww, y0 + wh)).resize((cs.W, cs.H), Image.BICUBIC)
    o = model.native(crop, cs.c["query"])
    small = np.asarray(Image.fromarray(o["mask_array"].astype(np.uint8) * 255).resize((ww, wh), Image.NEAREST)) > 127
    mk = np.zeros((cs.H, cs.W), bool); mk[y0:y0 + wh, x0:x0 + ww] = small
    return mk, {"window": [x0, y0, ww, wh], "text": o["reasoning"].get("full") if o.get("reasoning") else None, "n_gen": 1, "n_dec": 1}


# ----------------------------------------------------------------------------------------------------- plan
def plan(model, stage, arms):
    """(failure, repair, variants) jobs by the issue of the stage walk. VisionReasoner and MedReasoner: ra on the
    decisive-sentence failures and on the wrong-side failures decided before the reasoning, rs on the
    decisive-sentence failures; rd on the drifted failures of VisionReasoner and every reasoning failure of
    MedReasoner; lw (not MedGemma), lp, lz, lv, mb and pz on the failures whose issue they are matched to."""
    todo = []
    for f in stage:
        iss, part, met = f["issue"], f["part"], f.get("meter")
        ws_db = f["stage"] == "localisation" and part == "wrong side" and met == "decided before the reasoning"
        kst = f["stage"] == "reasoning" and part == "decisive sentence"
        if "ra" in arms and model in ("vr", "medreasoner") and (ws_db or kst):
            todo.append((f, "ra", ("a", "b")))
        if "rs" in arms and model in ("vr", "medreasoner") and kst:
            todo.append((f, "rs", ("k*",)))
        if "rd" in arms and ((model == "vr" and part == "drifted") or (model == "medreasoner" and f["stage"] == "reasoning")):
            todo.append((f, "rd", ("4", "8")))
        if "lw" in arms and model in ("lens", "vr", "medreasoner") and iss in WRONG_SIDE_ISSUES:
            todo.append((f, "lw", ("a", "b")))
        if "lp" in arms and iss in LP_ISSUES:
            todo.append((f, "lp", ("top1", "top3")))
        if "lz" in arms and iss.startswith("wrong size"):
            todo.append((f, "lz", ("fixed",)))
        if "lv" in arms and iss in LV_ISSUES:
            todo.append((f, "lv", ("fixed",)))
        if "mb" in arms and iss == "M1 prompt-limited":
            todo.append((f, "mb", ("fixed",)))
        if "pz" in arms and f["stage"] == "perception":
            todo.append((f, "pz", ("fixed",)))
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(NAME)); ap.add_argument("--arms", default="ra,rs,rd,lw,lp,lz,lv,mb,pz")
    ap.add_argument("--cohort", default="totalseg_c1_devb"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    key, nm, pres = a.model, NAME[a.model], TS.PRESENTATION[a.model]
    arms = set(a.arms.split(","))
    coh = {c["key"]: c for c in json.loads((P3 / f"cohorts/{a.cohort}.json").read_text())["cases"]}
    stage = json.loads((P3 / "results/stage/stage_c1.json").read_text())[nm]["cases"]
    nat = {}
    for l in (P3 / f"results/laterality/{key}_{a.cohort}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["condition"] == "native":
            nat[r["case"]["key"]] = r
    masks = {k: np.load(P3 / f"results/laterality/masks/{key}/{k}.npz")["native"] for k in coh}
    pm = np.load(OUT / f"probe_maps_{key}.npz")
    rsk = {}
    if key in ("vr", "medreasoner"):
        R = json.loads((P3 / "results/reasoning/reasoning_c1.json").read_text())[nm]["cases"]
        rsk = {c["key"]: c for c in R}
    sizes_f = OUT / f"sizes_{key}.json"
    if not sizes_f.exists():
        sizes_f.write_text(json.dumps(size_table(key, nat, masks, list(coh.values())), indent=1))
    sizes = json.loads(sizes_f.read_text())
    todo = plan(key, stage, arms)
    if a.limit:
        seen, keep = collections.Counter(), []
        for t in todo:
            if seen[t[1]] < a.limit:
                keep.append(t); seen[t[1]] += 1
        todo = keep
    fo = OUT / f"{a.cohort}_{key}.jsonl"
    done = set()
    if fo.exists():
        for l in fo.read_text().splitlines():
            r = json.loads(l); done.add((r["key"], r["arm"], r["variant"]))
    todo = [t for t in todo if any((t[0]["key"], t[1], v) not in done for v in t[2])]
    print(f"{nm}: {len(todo)} (case, arm) jobs; arms {collections.Counter(t[1] for t in todo)}", flush=True)
    if not todo:
        return
    model = Model(key)
    md = OUT / f"masks/{a.cohort}_{key}"; md.mkdir(parents=True, exist_ok=True)
    cache = {}
    for f, arm, variants in todo:
        k = f["key"]
        if k not in cache:
            cache.clear(); cache[k] = Case(coh[k], key, pres, nat[k], masks[k], pm[k])
        cs = cache[k]
        rows, mk_out = [], {}
        t0 = time.time()
        if arm == "rd":
            res, info = arm_rd(model, cs)
            for v in variants:
                mk, j = res[int(v)]
                rows.append({"variant": v, **score(cs, mk), "chosen": j, **({"info": info} if v == "8" else {})}); mk_out[v] = mk
        else:
            for v in variants:
                if (k, arm, v) in done:
                    continue
                if arm == "ra":
                    mk, info = arm_ra(model, cs, v)
                elif arm == "rs":
                    mk, info = arm_rs(model, cs, rsk[k]["step"] if "step" in rsk.get(k, {}) else _kstar(f))
                elif arm == "lw":
                    mk, info = arm_lw(model, cs, v)
                elif arm == "lp":
                    mk, info = arm_lp(model, cs, v, sizes)
                elif arm == "lz":
                    mk, info = arm_lz(model, cs, sizes)
                elif arm == "lv":
                    mk, info = arm_lv(model, cs)
                elif arm == "mb":
                    mk, info = arm_mb(model, cs)
                else:
                    mk, info = arm_pz(model, cs)
                rows.append({"variant": v, **score(cs, mk), "info": info}); mk_out[v] = mk
        secs = round(time.time() - t0, 1)
        prev = dict(np.load(md / f"{k}.npz")) if (md / f"{k}.npz").exists() else {}
        np.savez_compressed(md / f"{k}.npz", **prev, **{f"{arm}_{v}": m for v, m in mk_out.items()})
        with open(fo, "a") as fh:
            for r in rows:
                fh.write(json.dumps({"key": k, "target": f["target"], "issue": f["issue"], "stage": f["stage"], "arm": arm,
                                     **r, "native_dice": f["dice"], "midline": [cs.mid, cs.mid_src], "secs": secs}) + "\n")
        print(k, arm, {r["variant"]: round(r["dice"], 3) for r in rows}, f"{secs}s", flush=True)
    print(f"REPAIR {key} {a.cohort} complete", flush=True)


def _kstar(f):
    m = re.search(r"sentence (\d+)", f["issue"])
    return int(m.group(1)) if m else 1


if __name__ == "__main__":
    main()
