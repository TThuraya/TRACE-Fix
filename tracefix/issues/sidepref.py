"""Side-preference score: how strongly a model prefers the target organ o over its twin o' in one condition, read
from the model's own probabilities, so that every failure gets a graded reading (not only cases whose greedy output
happens to be stable).

  box models   S = log P(answer with o's box) - log P(answer with o''s box), teacher-forced after the model's own
               text for that condition; both full strings are tokenised in one pass and only the tokens after their
               longest common prefix are summed (identical leading tokens have identical log-probabilities)
  LENS         S = mean mask logit inside o - inside o', its decoder run on its own text

For the box models this fixed-candidate score also measures how well each candidate's geometry matches the model's
own drawing style. The checks therefore read the box models with the side probability (sideprob.py), which draws no
candidate, and use this score for LENS; MedGemma's score here is the control of the side probability.

Candidates are written exactly in each model's answer format (checked against the answers stored by the laterality
battery):
  VisionReasoner  \\n<answer>[{"bbox_2d": [x0,y0,x1,y1], "point_2d": [x,y]}]</answer>         840 x 840 frame
  MedReasoner      <answer> {"bbox": [x0, y0, x1, y1], "points_1": [x, y], "points_2": [x, y]}</answer>   840 frame
  MedGemma        ```json\\n{"bbox": [x0, y0, x1, y1]}\\n```                             0-1, one decimal
                  (its own style: 1059 of its 1100 boxes stored by the battery on the design split use one decimal,
                  e.g. 0.0, 0.2, 1.0)
Box = tight box of the expert mask; points = interior points (distance-transform maxima; two points: the deepest
point of each half of the organ, split at the median along its longer side, each half's own distance transform),
one rule for both candidates. MedGemma's prompt is tokenised without automatic special tokens, as the chat template
already writes <bos> (checked: identical to the native prompt's 325 tokens).
"""
import numpy as np
from scipy import ndimage

FRAME = 840                                                     # VisionReasoner and MedReasoner input canvas


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def interior_points(mask, k=1):
    """k interior points (x, y): the deepest pixel of the organ (k = 1), or of each half along its longer side
    (k = 2)."""
    dt = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    if k == 1:
        y, x = np.unravel_index(np.argmax(dt), dt.shape)
        return [[int(x), int(y)]]
    ys, xs = np.nonzero(mask)
    coord = xs if np.ptp(xs) >= np.ptp(ys) else ys
    cut = np.median(coord)
    pts = []
    for side in (np.less_equal, np.greater):
        idx = side(coord, cut)
        if not idx.any():
            idx = np.ones_like(idx)
        sel = np.zeros_like(mask)
        sel[ys[idx], xs[idx]] = True
        d = ndimage.distance_transform_edt(np.pad(sel, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(np.argmax(d), d.shape)
        pts.append([int(x), int(y)])
    return pts


def _f1(v):
    return f"{min(max(v, 0.0), 1.0):.1f}"


def answer(model, mask, w, h, box_only=False):
    """The answer string selecting `mask`, in `model`'s own format (image of width w, height h). box_only: cut after
    the last digit of the box (the points that follow are left out, so their placement convention cannot weigh in)."""
    full = _answer(model, mask, w, h)
    if box_only and model in ("vr", "medreasoner"):
        i = full.index("]")                                     # end of the box array; the cut keeps its last digit
        return full[:i]
    return full


def _answer(model, mask, w, h):
    x0, y0, x1, y1 = bbox(mask)
    if model == "medgemma":
        return '```json\n{"bbox": [%s, %s, %s, %s]}\n```' % (_f1(x0 / w), _f1(y0 / h), _f1(x1 / w), _f1(y1 / h))
    sx, sy = FRAME / w, FRAME / h
    b = [round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)]
    if model == "vr":
        (px, py), = interior_points(mask, 1)
        return '\n<answer>[{"bbox_2d": [%d,%d,%d,%d], "point_2d": [%d,%d]}]</answer>' % (*b, round(px * sx), round(py * sy))
    if model == "medreasoner":
        (ax, ay), (bx, by) = interior_points(mask, 2)
        return (' <answer> {"bbox": [%d, %d, %d, %d], "points_1": [%d, %d], "points_2": [%d, %d]}</answer>'
                % (*b, round(ax * sx), round(ay * sy), round(bx * sx), round(by * sy)))
    raise ValueError(model)


def prefix_of(model, full):
    """The model's own text that precedes its answer: up to </think> for the reasoning models, nothing for MedGemma.
    None when the text has no </think> (the cell cannot be scored)."""
    if model == "medgemma":
        return ""
    full = full or ""
    i = full.find("</think>")
    return None if i < 0 else full[: i + len("</think>")]


def _suffix_logprob(model, inp, start):
    """Sum of log P(token t | tokens < t) for t >= start, computing logits only where needed."""
    import torch
    ids = inp["input_ids"][0]
    keep = ids.shape[0] - start + 1
    out = model(**inp, use_cache=False, logits_to_keep=keep)
    lg = out.logits[0, -keep:-1].float().log_softmax(-1)
    tgt = ids[start:].to(lg.device)
    return float(lg.gather(-1, tgt[:, None]).sum()), int(tgt.numel())


SEQ_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids")


def _pair_logprob_cached(model, ia, ib, start):
    """Same sums as _suffix_logprob for both candidates, but the shared prefix (image, prompt, own text) is run once:
    one forward over tokens < start with a KV cache, then each candidate's suffix on that cache (cropped back in
    between). Qwen2.5-VL only: the suffix call passes no attention mask, so its 3-D rope positions continue from the
    cache (arange(start, ...) + rope_deltas). Checked against the uncached path before use (side_score.py --check)."""
    import torch
    pre = {k: (v[:, :start] if k in SEQ_KEYS else v) for k, v in ia.items()}
    out = model(**pre, use_cache=True, logits_to_keep=1)
    cache, first = out.past_key_values, out.logits[0, -1].float().log_softmax(-1)
    res = []
    for inp in (ia, ib):
        suf = inp["input_ids"][0, start:]
        if suf.numel() == 0:
            res.append((0.0, 0)); continue
        lp = float(first[suf[0]])
        if suf.numel() > 1:
            o = model(input_ids=suf[None, :-1], past_key_values=cache, use_cache=True)
            lg = o.logits[0].float().log_softmax(-1)
            lp += float(lg.gather(-1, suf[1:, None].to(lg.device)).sum())
            cache.crop(start)
        res.append((lp, int(suf.numel())))
    return res


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Scorer:
    """Wraps a loaded stage adapter (tracefix.adapters) and scores one condition."""

    def __init__(self, key, adapter, cached=True, box_only=False):
        self.key, self.M, self.cached, self.box_only = key, adapter, cached, box_only

    # ------------------------------------------------------------------ inputs, one tokenisation pass
    def _inputs(self, img, query, text_after_prompt):
        import torch
        from PIL import Image
        if self.key == "vr":
            return self.M._inputs(img, text_after_prompt, query)
        if self.key == "medreasoner":
            import box_models as R
            im = img.resize((FRAME, FRAME), Image.BICUBIC)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                                  {"type": "text", "text": R.MEDREASONER_PROMPT.replace("{question}", query)}]}]
            text = self.M.a.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + text_after_prompt
            return self.M.a.proc(text=[text], images=[im], return_tensors="pt").to(R.DEVICE)
        if self.key == "medgemma":
            import box_models as R
            msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                                  {"type": "text", "text": R.MEDGEMMA_PROMPT.format(question=query)}]}]
            text = self.M.a.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + text_after_prompt
            return self.M.a.proc(text=[text], images=[img], return_tensors="pt", add_special_tokens=False).to(R.DEVICE)
        raise ValueError(self.key)

    def _lm(self):
        return {"vr": lambda: self.M.m.reasoning_model, "medreasoner": lambda: self.M.a.m, "medgemma": lambda: self.M.a.m}[self.key]()

    # ------------------------------------------------------------------ the score
    def score(self, img, query, own_full, mask_o, mask_t):
        """{'S', ...} for one condition. img: the condition's image; masks in that image's frame."""
        import torch
        if not (mask_o.any() and mask_t.any()):
            return None
        with torch.no_grad():
            if self.key == "lens":
                return self._lens(img, query, own_full, mask_o, mask_t)
            pre = prefix_of(self.key, own_full)
            if pre is None:
                return None
            w, h = img.size
            ca, cb = answer(self.key, mask_o, w, h, self.box_only), answer(self.key, mask_t, w, h, self.box_only)
            ia, ib = self._inputs(img, query, pre + ca), self._inputs(img, query, pre + cb)
            s = lcp(ia["input_ids"][0].tolist(), ib["input_ids"][0].tolist())
            lm = self._lm()
            if self.cached and self.key in ("vr", "medreasoner"):
                (la, na), (lb, nb) = _pair_logprob_cached(lm, ia, ib, s)
            else:
                la, na = _suffix_logprob(lm, ia, s)
                lb, nb = _suffix_logprob(lm, ib, s)
        return {"S": la - lb, "lp_o": la, "lp_t": lb, "ntok_o": na, "ntok_t": nb, "cand_o": ca, "cand_t": cb}

    def _lens(self, img, query, own_full, mask_o, mask_t):
        import torch
        import lens_model as NL
        from lens_model import DEVICE, DTYPE
        from tracefix.adapters._query import using
        M = self.M
        with using(NL, query):
            d = NL.preprocess(img)
        text = M.proc.apply_chat_template(d["message"], tokenize=False, add_generation_prompt=True) + (own_full or "") + "<|im_end|>"
        inp = M.proc(text=[text], images=[d["image"]], padding=True, return_tensors="pt").to(device=DEVICE, dtype=DTYPE)
        inp["sam_images"] = d["sam_image"].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
        _, low = M.model(output_hidden_states=True, use_learnable_query=True, **inp)
        lg = M.model.postprocess_masks(low[0], orig_hw=d["ori_hw"])[0].float().cpu().numpy()
        lg = lg.max(0) if lg.ndim == 3 else lg
        return {"S": float(lg[mask_o].mean() - lg[mask_t].mean()), "logit_o": float(lg[mask_o].mean()),
                "logit_t": float(lg[mask_t].mean()), "mask": lg > 0}
