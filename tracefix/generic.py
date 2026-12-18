"""The generic repairs (self-consistency, self-refine, re-run) for all four models: sampling, self-refinement, vote.

  sample(G, img, query, seed)   one answer sampled at temperature 0.7 (top-p 1, top-k off) through the model's own
                                pipeline
  refine(G, img, query, hist)   one round of self-refinement, greedy: the model's own answer as the assistant turn,
                                then the fixed prompt REFINE (+ "Answer in the same format as before." so the answer
                                stays parseable) as a second user turn, for all four models (LENS appends its mask
                                queries after the whole sequence, in LENS's `samr1.py`, so its mask is read after the
                                second turn)
  vote(outs, mid, w)            the choice of self-consistency among sampled answers
`sample` and `refine` return {"text", "boxes", "points", "mask"}; G is `tools/repair_run.Model`.
"""
import ast
import json
import re

import numpy as np
from PIL import Image

REFINE = ("Check your answer: is it on the requested structure and on the requested side of the patient? "
          "If not, give a corrected answer.")
FORMAT = " Answer in the same format as before."
T = 0.7


def _kw(seed):
    import torch
    if seed is None:
        return {"do_sample": False}
    torch.manual_seed(seed)
    return {"do_sample": True, "temperature": T, "top_p": 1.0, "top_k": 0}


def _turns(history):
    """The refine conversation after the first user turn: per earlier answer, that answer as the assistant turn and
    the fixed refine prompt as the next user turn (round r of self-refine has r earlier answers)."""
    out = []
    for h in history or []:
        out += [{"role": "assistant", "content": [{"type": "text", "text": h or ""}]},
                {"role": "user", "content": [{"type": "text", "text": REFINE + FORMAT}]}]
    return out


def _decode_answer(G, img, boxes, points):
    if not boxes:
        return np.zeros((img.height, img.width), bool)
    pts = points[:1] if G.key == "vr" else (points or None)
    mk, _ = G.decode(img, boxes[0], pts)
    return mk


# ------------------------------------------------------------------ VisionReasoner
def _vr(G, img, query, seed, history=None):
    import torch
    M = G.M; b = M.battery
    from tracefix.adapters.vr import EXAMPLE, QUERY
    r = img.resize((M.m.resize_size, M.m.resize_size), Image.BILINEAR)
    tpl = M.m.DETECTION_TEMPLATE.format(Question=query or QUERY, Answer=EXAMPLE)
    msg = [{"role": "user", "content": [{"type": "image", "image": r}, {"type": "text", "text": tpl}]}]
    msg += _turns(history)
    text = M.m.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inp = M.m.processor(text=[text], images=[r], padding=True, return_tensors="pt").to(b.dev)
    plen = inp["input_ids"].shape[1]
    with torch.no_grad():
        g = b.rm.generate(**inp, use_cache=True, max_new_tokens=b.MAX_NEW, **_kw(seed))
    txt = b.proc.batch_decode([g[0][plen:]], skip_special_tokens=True)[0]
    del g, inp
    W, H = img.size
    boxes, points, _, _ = M.m.extract_bbox_points_think(txt, W / M.m.resize_size, H / M.m.resize_size)
    boxes = [list(map(float, x)) for x in boxes]; points = [list(map(float, p)) for p in points]
    return {"text": txt, "boxes": boxes[:1], "points": points[:1], "mask": _decode_answer(G, img, boxes, points)}


# ------------------------------------------------------------------ MedReasoner
def _mr(G, img, query, seed, history=None):
    import torch
    from tracefix.adapters.hf_models import R
    a = G.M.a
    w, h = img.size
    im = img.resize((840, 840), Image.BICUBIC)
    msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                          {"type": "text", "text": R.MEDREASONER_PROMPT.replace("{question}", query)}]}]
    msgs += _turns(history)
    text = a.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = a.proc(text=[text], images=[im], return_tensors="pt").to(R.DEVICE)
    with torch.no_grad():
        out = a.m.generate(**inp, max_new_tokens=1024, repetition_penalty=1.05, **_kw(seed))
    txt = a.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    del out, inp
    boxes, pts = [], []
    m = re.search(r"<answer>(.*?)</answer>", txt, flags=re.S)
    if m:
        try:
            try:
                ans = ast.literal_eval(m.group(1).strip())
            except Exception:                                                   # noqa: BLE001
                ans = json.loads(m.group(1).strip())
            sx, sy = w / 840, h / 840
            bb = ans["bbox"]
            boxes = [R.clip_box([bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy], w, h)]
            pts = [[p[0] * sx, p[1] * sy] for p in (ans["points_1"], ans["points_2"])]
        except Exception:                                                       # noqa: BLE001 (scored as a failure)
            boxes, pts = [], []
    boxes = [list(map(float, b)) for b in boxes]
    return {"text": txt, "boxes": boxes, "points": pts, "mask": _decode_answer(G, img, boxes, pts)}


# ------------------------------------------------------------------ MedGemma
def _mg(G, img, query, seed, history=None):
    import torch
    from tracefix.adapters.hf_models import R
    a = G.M.a
    msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                          {"type": "text", "text": R.MEDGEMMA_PROMPT.format(question=query)}]}]
    msgs += _turns(history)
    inp = a.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                     return_tensors="pt").to(R.DEVICE)
    with torch.no_grad():
        out = a.m.generate(**inp, max_new_tokens=256, **_kw(seed))
    txt = a.proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
    del out, inp
    nums = re.search(r"\[\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*\]", txt)
    if not nums:
        return {"text": txt, "boxes": [], "points": [], "mask": np.zeros((img.height, img.width), bool)}
    w, h = img.size
    box, _ = R.to_pixels([float(x) for x in nums.groups()], w, h, None)
    box = [float(v) for v in R.clip_box(box, w, h)]
    return {"text": txt, "boxes": [box], "points": [], "mask": _decode_answer(G, img, [box], [])}


# ------------------------------------------------------------------ LENS
def _lens(G, img, query, seed, history=None):
    import torch
    from tracefix.adapters.lens import NL, DEVICE, DTYPE
    from tracefix.adapters._query import using
    M = G.M
    with using(NL, query):
        d = NL.preprocess(img)
    msg = d["message"] + _turns(history)
    text = M.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = M.proc(text=[text], images=[d["image"]], padding=True, return_tensors="pt").to(device=DEVICE, dtype=DTYPE)
    plen = inputs["input_ids"].shape[1]
    with torch.no_grad():
        # LENS feeds the generated ids back for the mask, so a sampled vision placeholder (image / video pad, vision
        # start / end) breaks its image-token count (observed once at temperature 0.7 in a smoke test); those ids are
        # never valid answer text and are suppressed for every LENS generation here (greedy is unaffected in practice).
        cfg = M.model.config
        sup = sorted({int(t) for t in (getattr(cfg, n, None) for n in ("image_token_id", "video_token_id",
                     "vision_start_token_id", "vision_end_token_id")) if t is not None})
        o = M.model.generate(max_new_tokens=256, use_cache=True, suppress_tokens=sup, **_kw(seed), **inputs)
        gen = M.proc.tokenizer.decode(o[0, plen:], skip_special_tokens=True)
        am = torch.ones_like(o, dtype=torch.int64); am[torch.where(o == M.proc.tokenizer.pad_token_id)] = 0
        inputs.update({"input_ids": o, "attention_mask": am,
                       "sam_images": d["sam_image"].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)})
        _, low = M.model(output_hidden_states=True, use_learnable_query=True, **inputs)
        mk = M.model.postprocess_masks(low[0], orig_hw=d["ori_hw"])[0].float().cpu().numpy() > 0
    G._set = None
    mk = mk.any(0) if mk.ndim == 3 else mk
    from tracefix.repair import tight
    return {"text": gen, "boxes": [tight(mk)] if mk.any() else [], "points": [], "mask": mk}


_F = {"vr": _vr, "medreasoner": _mr, "medgemma": _mg, "lens": _lens}


def sample(G, img, query, seed):
    return _F[G.key](G, img, query, seed)


def refine(G, img, query, history):
    """One greedy refine turn after the earlier answers `history`: [own] in round 1, [own, answer 1] in round 2."""
    history = [history] if isinstance(history, str) else list(history)
    return _F[G.key](G, img, query, None, history=history)


def vote(outs, mid, w, by_mask=False):
    """Self-consistency: majority vote on the image side of the answers (box centre; with by_mask, for LENS, whose
    answer is a mask: mask centroid), read against the image midline `mid` found without labels: -1 / 0 / +1, and 0
    within 3 % of the image width of the midline. The vote uses no reference mask and not the display convention.
    Answers with no output do not vote unless none has one; a tie goes to the side of the earliest sample. Then the
    most frequent answer of that side: its medoid (highest mean box IoU, LENS: mask Dice, to the others of that side;
    ties to the earliest). Returns (index of the chosen answer, the sides)."""
    import collections
    from tracefix.repair import box_half, half_lf, box_iou
    has = [bool(o["mask"].any()) if by_mask else bool(o["boxes"]) for o in outs]
    sides = [half_lf(o["mask"], mid) if by_mask else box_half(o["boxes"][0] if o["boxes"] else None, mid, w) for o in outs]
    pool = [i for i in range(len(outs)) if has[i]] or list(range(len(outs)))
    cnt = collections.Counter(sides[i] for i in pool)
    top = max(cnt.values())
    maj = next(sides[i] for i in pool if cnt[sides[i]] == top)
    idx = [i for i in pool if sides[i] == maj]

    def sim(i, j):
        a, b = outs[i], outs[j]
        if not by_mask:
            return box_iou(a["boxes"][0], b["boxes"][0]) if a["boxes"] and b["boxes"] else 0.0
        s = int(a["mask"].sum() + b["mask"].sum())
        return 0.0 if s == 0 else float(2 * (a["mask"] & b["mask"]).sum() / s)
    best = max(idx, key=lambda i: (float(np.mean([sim(i, j) for j in idx if j != i])) if len(idx) > 1 else 0.0, -i))
    return best, sides
