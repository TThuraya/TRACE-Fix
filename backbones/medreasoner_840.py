"""MedReasoner with its input resized to 840 x 840.

MedReasoner writes its box and points in the pixel frame of the image it is given. The image is resized to
840 x 840, the coordinates are read in that frame and scaled back to the original image, and the box with its two
points is decoded on the original image. VisionReasoner and MedGemma use the classes of `box_models` unchanged.
"""
import ast
import json

import numpy as np
from PIL import Image

import box_models as R                                                         # noqa: E402


class MedReasonerE(R.MedReasoner):
    """MedReasoner on an 840 x 840 input; coordinates are scaled back to the original image."""

    def __call__(self, img):
        w, h = img.size
        out = super().__call__(img.resize((840, 840), Image.BICUBIC))
        if not out.get("raw_answer"):
            return out
        try:
            ans = ast.literal_eval(out["raw_answer"])
        except Exception:                                                   # noqa: BLE001
            ans = json.loads(out["raw_answer"])
        sx, sy = w / 840, h / 840
        b = ans["bbox"]
        box = R.clip_box([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], w, h)
        pts = [[p[0] * sx, p[1] * sy] for p in (ans["points_1"], ans["points_2"])]
        return {**out, "boxes": [box], "points": pts, "convention": "E: 840 input, 840-frame pixels",
                "mask": R.decode(self.dec, np.asarray(img), box, pts)}


MODELS = {"vr": R.VisionReasoner, "medreasoner": MedReasonerE, "medgemma": R.MedGemma}




