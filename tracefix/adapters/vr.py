"""VisionReasoner-7B under the stage interface (box-prompted family).

One VisionReasonerModel is loaded and shared by every path, so the 7B model is held in memory once:
  native            `segment_objects`, the model's own inference path
  with_rationale    the model continues from a given rationale: the detection prompt and the rationale are tokenised
                    together as the start of the assistant turn; then the model's own box parsing and SAM2 path
  with_action       a given box (and points) through the model's own SAM2 path
  features          ViT block features on the shared tower (`vision_features.QwenTap`: 840 x 840 canvas, window
                    order undone, 2 x 2 pooled, seeded 256-d projection)
Every text path takes `query` (default: "the abnormal region").
"""
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backbones"))
import box_models as R                                                         # noqa: E402
import vision_features as F                                                   # noqa: E402

QUERY = R.QUERY
#: the example answer that fills the model's detection template, as in the model's own inference code
EXAMPLE = ('[{"bbox_2d": [10,100,200,210], "point_2d": [30,110]}, '
           '{"bbox_2d": [225,296,706,786], "point_2d": [302,410]}]')


class SharedQwenTap(F.QwenTap):
    """QwenTap attached to an already-loaded vision tower instead of loading its own."""

    def __init__(self, vis, proc, blocks):
        self.proc, self.vis = proc, vis
        self.blocks, self.cap = list(blocks), {}
        self.hooks = [self.vis.blocks[i].register_forward_hook(self._mk(i)) for i in self.blocks]


class VisionReasonerStages:
    name, family = "VisionReasoner-7B", "box-prompted"

    def __init__(self, blocks=(15,)):
        self.native_adapter = R.VisionReasoner()
        self.m = self.native_adapter.m
        import vr_session as faults                                             # language model, processor, device
        vis = self.m.reasoning_model.model.visual                              # before the battery wraps it
        self.tap = SharedQwenTap(vis, self.m.processor, blocks)
        self.battery = faults.Battery(self.m, R.DEVICE)
        self.lateral_claim = faults.lateral_claim

    def native(self, img, query=None):
        r = self.m.segment_objects(img, query or QUERY)
        return self._pack(img, r.get("thinking", "") or "", r.get("full_response", ""), r.get("bboxes") or [],
                          r.get("points") or [], r.get("masks"))

    def _inputs(self, img, prefix, query):
        """Model inputs for the detection prompt with `prefix` as the start of the assistant turn. Prompt and prefix are
        tokenised in one pass, which keeps input ids, attention mask and the vision position index consistent."""
        r = img.resize((self.m.resize_size, self.m.resize_size), Image.BILINEAR)
        tpl = self.m.DETECTION_TEMPLATE.format(Question=query or QUERY, Answer=EXAMPLE)
        msg = [{"role": "user", "content": [{"type": "image", "image": r}, {"type": "text", "text": tpl}]}]
        text = self.m.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        return self.m.processor(text=[text + prefix], images=[r], padding=True, return_tensors="pt").to(self.battery.dev)

    @torch.no_grad()
    def with_rationale(self, img, rationale=None, prefix=None, query=None):
        """Continue from a given rationale. `prefix` is used verbatim (e.g. the model's own text up to
        </think>, for an exact replay); otherwise the rationale is wrapped as <think> … </think>."""
        prefix = prefix if prefix is not None else f"<think> {rationale} </think>\n"
        b = self.battery
        inp = self._inputs(img, prefix, query)
        plen = inp["input_ids"].shape[1]
        g = b.rm.generate(**inp, use_cache=True, max_new_tokens=b.MAX_NEW, do_sample=False)
        txt = prefix + b.proc.batch_decode([g[0][plen:]], skip_special_tokens=True)[0]
        del g, inp
        W, H = img.size
        boxes, points, think, _ = self.m.extract_bbox_points_think(txt, W / self.m.resize_size, H / self.m.resize_size)
        masks = self.m.generate_masks(img, boxes, points)
        return self._pack(img, think, txt, boxes, points, masks)

    def with_action(self, img, boxes, points):
        """A given action in the model's own action space: one positive point per box. (Upstream
        `generate_masks` drops every mask in its box-only branch, so points are required.)"""
        assert points and len(points) == len(boxes), "VisionReasoner's action is box + point"
        masks = self.m.generate_masks(img, [list(map(int, b)) for b in boxes], [list(map(int, p)) for p in points])
        return self._pack(img, None, None, boxes, points or [], masks)

    def features(self, rgb):
        return self.tap(rgb)

    def _pack(self, img, think, full, boxes, points, masks):
        mk = np.array(masks, dtype=bool) if masks is not None else np.zeros((img.height, img.width), bool)
        if mk.ndim == 3:
            mk = mk.any(0)
        if mk.shape != (img.height, img.width):
            mk = np.zeros((img.height, img.width), bool)
        return {"reasoning": {"text": think, "full": full, "claim_side": self.lateral_claim(full) if full else None},
                "localisation": {"type": "box", "boxes": [list(map(int, x)) for x in boxes],
                                 "points": [list(map(int, p)) for p in points]},
                "mask_array": mk}
