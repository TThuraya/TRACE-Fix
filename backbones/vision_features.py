"""Frozen vision-tower features on the token grid that each model's language model receives.

Qwen2.5-VL family (VisionReasoner, MedReasoner, LENS): image resized to 840 x 840, forward hooks on ViT blocks,
window order undone, 2 x 2 sub-patches mean-pooled to the 30 x 30 merged-token grid.
MedGemma (SigLIP): image resized by its processor to 896 x 896, hooks on encoder layers, 64 x 64 patches mean-pooled
4 x 4 to the 16 x 16 grid the language model receives.

Every tap is projected to 256 dimensions with a seeded Gaussian projection (seed 20260922 + input dimension), so no
model or tap gets a stronger probe. Checkpoint locations: VISIONREASONER_DIR and LENS_DIR (defaults ~/VisionReasoner
and ~/LENS), and the local Hugging Face cache for MedReasoner and MedGemma.
"""
import os
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

HOME = pathlib.Path.home()
VR = pathlib.Path(os.environ.get("VISIONREASONER_DIR", HOME / "VisionReasoner"))
LENS = pathlib.Path(os.environ.get("LENS_DIR", HOME / "LENS"))
sys.path.insert(0, str(VR))
from vision_reasoner.models.device_utils import DEVICE, DTYPE              # noqa: E402

PROJ_SEED, PROJ_DIM = 20260922, 256
PATHS = {"vr": VR / "pretrained_models/VisionReasoner-7B",
         "lens": LENS / "pretrained/qwen2p5_reasonseg_ft",
         "medreasoner": ("zzzyzh/MedReasoner-Soft-7B", "14c68998667e0336643bfbca8a15f9bbbdb81423"),
         "medgemma": ("google/medgemma-4b-it", "290cda5eeccbee130f987c4ad74a59ae6f196408")}


def resolve(key):
    p = PATHS[key]
    if isinstance(p, tuple):
        from huggingface_hub import snapshot_download
        return snapshot_download(p[0], revision=p[1], local_files_only=True)
    return str(p)


_proj = {}


def project(x):
    d = x.shape[1]
    if d not in _proj:
        g = torch.Generator().manual_seed(PROJ_SEED + d)
        _proj[d] = (torch.randn(d, PROJ_DIM, generator=g) / np.sqrt(PROJ_DIM))
    return (x.float().cpu() @ _proj[d]).numpy().astype(np.float16)


class QwenTap:
    G = 30

    def __init__(self, key, blocks):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        path = resolve(key)
        self.proc = AutoProcessor.from_pretrained(path)
        full = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, dtype=DTYPE)
        self.vis = full.model.visual.to(DEVICE).eval()
        del full
        self.blocks, self.cap = list(blocks), {}
        self.hooks = [self.vis.blocks[i].register_forward_hook(self._mk(i)) for i in self.blocks]

    def _mk(self, i):
        def h(mod, inp, out):
            self.cap[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return h

    @torch.no_grad()
    def __call__(self, rgb):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import get_vision_window_index
        img = Image.fromarray(rgb).resize((840, 840), Image.BILINEAR)
        inp = self.proc.image_processor(images=[img], return_tensors="pt")
        pv, thw = inp["pixel_values"].to(DEVICE, DTYPE), inp["image_grid_thw"].to(DEVICE)
        self.cap.clear()
        self.vis(pv, grid_thw=thw)
        m = self.vis.spatial_merge_size
        wi, _ = get_vision_window_index(thw, spatial_merge_size=m, window_size=self.vis.window_size,
                                        patch_size=self.vis.patch_size, kwargs={})
        inv = torch.argsort(wi)
        out = {}
        for i in self.blocks:
            h = self.cap[i]
            h = h.reshape(h.shape[0] // (m * m), m * m, -1)[inv].mean(1)       # [900, d] raster
            assert h.shape[0] == self.G * self.G, h.shape
            out[i] = project(h)
        return out


class SiglipTap:
    G = 16

    def __init__(self, key, blocks):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        path = resolve(key)
        self.proc = AutoProcessor.from_pretrained(path)
        full = AutoModelForImageTextToText.from_pretrained(path, dtype=DTYPE)
        self.vt = full.model.vision_tower.to(DEVICE).eval()
        del full
        self.layers = (self.vt.vision_model if hasattr(self.vt, "vision_model") else self.vt).encoder.layers
        self.blocks, self.cap = list(blocks), {}
        self.hooks = [self.layers[i].register_forward_hook(self._mk(i)) for i in self.blocks]

    def _mk(self, i):
        def h(mod, inp, out):
            self.cap[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return h

    @torch.no_grad()
    def __call__(self, rgb):
        inp = self.proc.image_processor(images=[Image.fromarray(rgb)], return_tensors="pt")
        self.cap.clear()
        self.vt(pixel_values=inp["pixel_values"].to(DEVICE, DTYPE))
        out = {}
        for i in self.blocks:
            h = self.cap[i][0]                                   # [4096, 1152], raster over 64 x 64
            n = int(round(h.shape[0] ** 0.5))
            k = n // self.G
            h = h.reshape(self.G, k, self.G, k, -1).permute(0, 2, 1, 3, 4).reshape(self.G * self.G, k * k, -1).mean(1)
            out[i] = project(h)
        return out


TAPS = {"vr": QwenTap, "lens": QwenTap, "medreasoner": QwenTap, "medgemma": SiglipTap}
N_BLOCKS = {"vr": 32, "lens": 32, "medreasoner": 32, "medgemma": 27}


def middle_third(key):
    n = N_BLOCKS[key]
    return list(range(n // 3, 2 * n // 3 + 1))




