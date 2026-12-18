"""MedReasoner-Soft-7B and MedGemma-4B under the stage interface (box-prompted family).

Native paths are those of `backbones/`. MedReasoner: input resized to 840 x 840, coordinates read in that frame
(`medreasoner_840.MedReasonerE`), box + 2 points -> MedSAM2. MedGemma: JSON box -> SAM2.
  with_rationale  MedReasoner continues from a given prefix of its own <think> block; MedGemma has no rationale
                  stage (it is asked for JSON only), so it has no reasoning swap
  with_action     a given box (+ points for MedReasoner) through the model's own decoder
Text paths take `query` (default: "the abnormal region"; see tracefix.adapters._query).
"""
import ast
import json
import pathlib
import re
import sys

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backbones"))
import box_models as R                                                             # noqa: E402
import medreasoner_840 as NAT                                                           # noqa: E402
from tracefix.adapters._query import using                                     # noqa: E402


def _pack(think, full, boxes, points, mask, w, h):
    mk = np.zeros((h, w), bool) if mask is None or np.asarray(mask).shape != (h, w) else np.asarray(mask, bool)
    return {"reasoning": {"text": think, "full": full}, "localisation": {"type": "box", "boxes": boxes, "points": points},
            "mask_array": mk}


class MedReasonerStages:
    name, family = "MedReasoner-Soft-7B", "box-prompted"

    def __init__(self):
        self.a = NAT.MedReasonerE()

    def native(self, img, query=None):
        with using(R, query):
            o = self.a(img)
        think = o.get("text", "").split("</think>")[0].replace("<think>", "").strip() if o.get("text") else None
        return _pack(think, o.get("text"), o.get("boxes") or [], o.get("points") or [], o.get("mask"), *img.size)

    @torch.no_grad()
    def with_rationale(self, img, rationale=None, prefix=None, query=None):
        prefix = prefix if prefix is not None else f"<think> {rationale} </think>\n"
        w, h = img.size
        im = img.resize((840, 840), Image.BICUBIC)
        msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                              {"type": "text", "text": R.MEDREASONER_PROMPT.replace("{question}", query or R.QUERY)}]}]
        text = self.a.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
        inp = self.a.proc(text=[text], images=[im], return_tensors="pt").to(R.DEVICE)
        out = self.a.m.generate(**inp, max_new_tokens=1024, do_sample=False, repetition_penalty=1.05)
        txt = prefix + self.a.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        think = txt.split("</think>")[0].replace("<think>", "").strip()
        m = re.search(r"<answer>(.*?)</answer>", txt, flags=re.S)
        if not m:
            return _pack(think, txt, [], [], None, w, h)
        try:
            try:
                ans = ast.literal_eval(m.group(1).strip())
            except Exception:                                                   # noqa: BLE001
                ans = json.loads(m.group(1).strip())
            sx, sy = w / 840, h / 840
            b = ans["bbox"]
            box = R.clip_box([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], w, h)
            pts = [[p[0] * sx, p[1] * sy] for p in (ans["points_1"], ans["points_2"])]
        except Exception:                                                       # noqa: BLE001 — scored as failure
            return _pack(think, txt, [], [], None, w, h)
        return _pack(think, txt, [box], pts, R.decode(self.a.dec, np.asarray(img), box, pts), w, h)

    def with_action(self, img, box, points):
        return _pack(None, None, [box], points, R.decode(self.a.dec, np.asarray(img), box, points), *img.size)


class MedGemmaStages:
    name, family = "MedGemma-4B", "box-prompted"
    has_reasoning = False

    def __init__(self):
        self.a = R.MedGemma()

    def native(self, img, query=None):
        with using(R, query):
            o = self.a(img)
        return _pack(None, o.get("text"), o.get("boxes") or [], [], o.get("mask"), *img.size)

    def with_action(self, img, box, points=None):
        return _pack(None, None, [box], [], R.decode(self.a.dec, np.asarray(img), box), *img.size)
