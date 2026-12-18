"""Planted faults: operators that inject a fault of known stage into a model run. Nothing is trained; every operator
is the identity when off.

Each fault is a context manager on a stage adapter: inside it, every call the adapter makes runs under the fault.
  perception (F2)      the target's tokens in the visual tokens the LLM receives are overwritten with the mean of the
                       image's non-target body tokens (Qwen2.5-VL: a wrapper on the vision tower's merged output;
                       MedGemma: a hook on the multimodal projector). Cells are laid uniformly over the whole image,
                       which matches both 840 x 840 squashing and LENS's aspect-preserving smart_resize.
  localisation (F5)    the emitted box (and points) mirrored across the vertical midline ("miss") or scaled x2.5 about
                       its centre ("extent") before it reaches the decoder (VisionReasoner: its generate_masks;
                       MedReasoner, MedGemma: `box_models.decode`). LENS emits no box: its F5 is built by the caller
                       (`tools/planted.py`: the box of its own mask, transformed, through with_action).
  mask (F6)            the DECODER is degraded, the language model untouched; operators, tried in the order of
                       `tools/planted.py` (F6_LADDER): ("noise", sigma) Gaussian noise (sigma as a fraction of 255) on
                       the decoder's input image; ("shuffle", None) a seeded spatial permutation of the decoder's image
                       features.
The reasoning fault (F4) is a forced rationale and needs no hook: with_rationale(img, flipped oracle rationale).
No source file is modified: hooks are installed on loaded objects and removed on exit. The helper modules are found
among the loaded modules under their names `box_models` (`backbones/box_models.py`) and `lens_model`
(`backbones/lens_model.py`).
"""
import contextlib
import sys

import numpy as np
import torch
from PIL import Image


def cells(mask, gh, gw):
    """Boolean [gh*gw]: cells of a uniform gh x gw grid over the image that contain any mask pixel (row-major)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    c = np.zeros(gh * gw, bool)
    c[np.minimum((ys * gh) // h, gh - 1) * gw + np.minimum((xs * gw) // w, gw - 1)] = True
    return c


def body(rgb):
    """Body tissue (HU > -500) from the lung-window channel (W 1500, L -600) of the three-window render `c1`, in which
    HU -500 maps to 144.5."""
    return rgb[..., 0] > 145


def overwrite(t, kill, src):
    """t [T, d]: tokens in `kill` replaced by the mean of tokens in `src` (non-target body tokens)."""
    t = t.clone()
    k = torch.as_tensor(np.nonzero(kill)[0], device=t.device)
    s = torch.as_tensor(np.nonzero(src & ~kill)[0], device=t.device)
    if len(k) and len(s):
        t[k] = t[s].mean(0).to(t.dtype)
    return t


class _QwenOverwrite(torch.nn.Module):
    """Wraps a Qwen2.5-VL vision tower; identity unless `target` is set. Handles both return conventions (an output
    object with `pooler_output`, or the merged tensor itself in older transformers)."""

    def __init__(self, vis):
        super().__init__()
        self.vis, self.target, self.body = vis, None, None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.vis, name)

    def forward(self, pv, grid_thw=None, **kw):
        out = self.vis(pv, grid_thw=grid_thw, **kw)
        if self.target is None:
            return out
        m = self.vis.spatial_merge_size
        gh, gw = int(grid_thw[0, 1]) // m, int(grid_thw[0, 2]) // m
        kill, src = cells(self.target, gh, gw), cells(self.body, gh, gw)
        if isinstance(out, torch.Tensor):
            return overwrite(out, kill, src)
        out.pooler_output = overwrite(out.pooler_output, kill, src)
        return out


def _qwen_parent(model):
    """The module that owns the vision tower (`.model.visual` in recent transformers, `.visual` in older ones)."""
    inner = getattr(model, "model", None)
    return inner if inner is not None and hasattr(inner, "visual") else model


def qwen_lm(adapter):
    name = type(adapter).__name__
    if name == "VisionReasonerStages":
        return adapter.m.reasoning_model
    if name == "MedReasonerStages":
        return adapter.a.m
    if name == "LENSStages":
        return adapter.model
    raise TypeError(name)


@contextlib.contextmanager
def perception(adapter, gt, rgb):
    """F2 on every language-model call the adapter makes."""
    if type(adapter).__name__ == "MedGemmaStages":
        mmp = adapter.a.m.model.multi_modal_projector
        kill, src = cells(gt, 16, 16), cells(body(rgb), 16, 16)

        def hook(mod, inp, out):
            o = out.clone()
            o[0] = overwrite(o[0], kill, src)
            return o
        h = mmp.register_forward_hook(hook)
        try:
            yield
        finally:
            h.remove()
        return
    parent = _qwen_parent(qwen_lm(adapter))
    orig = parent.visual
    wrap = _QwenOverwrite(orig)
    wrap.target, wrap.body = gt, body(rgb)
    parent.visual = wrap
    try:
        yield
    finally:
        parent.visual = orig


def transform_box(box, w, h, kind):
    x1, y1, x2, y2 = map(float, box)
    if kind == "miss":
        return [w - 1 - x2, y1, w - 1 - x1, y2]
    cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * 2.5, (y2 - y1) * 2.5
    return [max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), min(w - 1.0, cx + bw / 2), min(h - 1.0, cy + bh / 2)]


def transform_points(points, w, kind):
    return [[w - 1 - float(p[0]), float(p[1])] for p in points] if kind == "miss" else [list(map(float, p)) for p in points]


def _g0():
    return sys.modules["box_models"]


@contextlib.contextmanager
def action(adapter, kind):
    """F5 ('miss' | 'extent') on the action the model emits, before its decoder. Not for LENS (see module doc)."""
    name = type(adapter).__name__
    if name == "VisionReasonerStages":
        m = adapter.m
        orig = m.generate_masks

        def gm(image, bboxes, points):
            w, h = image.size
            return orig(image, [list(map(int, transform_box(b, w, h, kind))) for b in bboxes],
                        [list(map(int, p)) for p in transform_points(points, w, kind)])
        m.generate_masks = gm
        try:
            yield
        finally:
            del m.generate_masks                             # back to the class method
        return
    if name in ("MedReasonerStages", "MedGemmaStages"):
        R = _g0()
        orig = R.decode

        def dec(pred, rgb, box, points=None):
            h, w = rgb.shape[:2]
            return orig(pred, rgb, transform_box(box, w, h, kind), transform_points(points, w, kind) if points else points)
        R.decode = dec
        try:
            yield
        finally:
            R.decode = orig
        return
    raise TypeError(f"F5 has no hook for {name}")


def noisy(rgb, sigma, seed):
    g = np.random.default_rng(seed)
    return np.clip(np.asarray(rgb, np.float32) + g.normal(0, sigma * 255, np.shape(rgb)), 0, 255).astype(np.uint8)


def shuffle(t, seed):
    """[B, C, H, W] with its H*W positions permuted (seeded)."""
    b, c, h, w = t.shape
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(h * w), device=t.device)
    return t.flatten(2)[:, :, perm].view(b, c, h, w)


def _predictor(adapter):
    return adapter.m.segmentation_model if type(adapter).__name__ == "VisionReasonerStages" else adapter.a.dec


@contextlib.contextmanager
def decoder(adapter, op, seed):
    """F6: ("noise", sigma) on the decoder's input image, or ("shuffle", None) on its image features."""
    kind, sigma = op
    name = type(adapter).__name__
    if kind == "shuffle":
        if name == "LENSStages":
            sam = adapter.model.sam
            orig = sam.forward_image

            def fwd(x):
                bo = orig(x)
                bo["backbone_fpn"] = [shuffle(f, seed + i) for i, f in enumerate(bo["backbone_fpn"])]
                return bo
            sam.forward_image = fwd
            try:
                yield
            finally:
                del sam.forward_image
            return
        pred = _predictor(adapter)
        orig = pred.set_image

        def set_image(image):
            orig(image)
            f = pred._features
            f["image_embed"] = shuffle(f["image_embed"], seed)
            f["high_res_feats"] = [shuffle(x, seed + 1 + i) for i, x in enumerate(f["high_res_feats"])]
        pred.set_image = set_image
        try:
            yield
        finally:
            del pred.set_image
        return
    if name == "VisionReasonerStages":
        m = adapter.m
        orig = m.generate_masks
        m.generate_masks = lambda image, b, p: orig(Image.fromarray(noisy(image, sigma, seed)), b, p)
        try:
            yield
        finally:
            del m.generate_masks
        return
    if name in ("MedReasonerStages", "MedGemmaStages"):
        R = _g0()
        orig = R.decode
        R.decode = lambda pred, rgb, box, points=None: orig(pred, noisy(rgb, sigma, seed), box, points)
        try:
            yield
        finally:
            R.decode = orig
        return
    if name == "LENSStages":
        NL = sys.modules["lens_model"]
        orig = NL.preprocess

        def pre(img):
            d = orig(img)
            d["sam_image"] = orig(Image.fromarray(noisy(img, sigma, seed)))["sam_image"]
            return d
        NL.preprocess = pre
        try:
            yield
        finally:
            NL.preprocess = orig
        return
    raise TypeError(name)
