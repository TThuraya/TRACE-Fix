"""Shared pieces of the repairs and of the checks that run without reference masks.

The functions need no reference mask, so the runs without reference masks may use all of them. The knowledge they add
is label-free: the display convention of axial CT (the patient's left is shown on the right of the image), the spine
midline found from the CT intensities, and the name of the requested organ.

  CONV_SIDE[target]     the image side on which the convention places the requested organ (liver: image left; spleen:
                        image right; paired organs: the side opposite to the side word of the request)
  conv_sign(target)     the same as a sign: +1 image right, -1 image left
  organ_phrase(case)    the request without its article and its side word ("the left kidney" -> "kidney")
  ra_text(case, w)      the opening sentence of Anchor the convention (`ra`), wording "a" or "b"; the organ is named
                        as requested, with its side word
  lw_query(case, w)     the request of Restate the side (`lw`), wording "a" or "b": the organ, named without its side
                        word, on the image side given by the convention
  rs_rewrite(s, side)   Edit the sentence (`rs`): every image-side claim of the sentence s rewritten to `side`
  image_midline(hu)     the spine midline (a column, in pixels) from the CT intensities
  half_lf(mask, m)      image half of a mask against the midline m: +1 image right, -1 image left, 0 if the mask is
                        empty or its mean column lies within 3 % of the image width of m (the rule of the half read
                        with reference masks, applied to the label-free midline); box_half does the same for the
                        centre of a box
  mirror_box, search_boxes, probe_extent_box
                        the boxes of Verify the side (`lv`), Search nearby boxes (`mb`) and Re-fit the box (`lz`)
"""
import re

import numpy as np

from tracefix.issues.claims import V2

CONV_SIDE = {"kidney_left": "right", "kidney_right": "left", "lung_upper_lobe_left": "right",
             "lung_upper_lobe_right": "left", "liver": "left", "spleen": "right"}
MARGIN = 0.03                                   # as mirror_position.MARGIN: midline zone, as a share of the image width
BONE_HU, MIN_BONE = 180.0, 30


def conv_sign(target):
    """+1 if the requested organ lies on the image right by the convention, -1 if on the image left."""
    return 1 if CONV_SIDE[target] == "right" else -1


def organ_phrase(case):
    q = re.sub(r"^(the|this)\s+", "", case["query"].strip(), flags=re.I)
    q = re.sub(r"\b(left|right)\s+", "", q, flags=re.I)                 # "upper lobe of the left lung" -> "... the lung"
    return re.sub(r"\s+", " ", q).strip()


def request_name(case):
    """The request without its article ("the left kidney" -> "left kidney")."""
    return re.sub(r"^(the|this)\s+", "", case["query"].strip(), flags=re.I)


def ra_text(case, wording):
    """Opening sentence of Anchor the convention (`ra`). The organ is named as requested, with its side word, so the
    sentence ties the side word to an image side."""
    org, side = request_name(case), CONV_SIDE[case["target"]]
    if wording == "a":
        return (f"In this axial CT image the patient's left side is shown on the right side of the image, so the {org} "
                f"lies on the {side} side of the image.")
    return (f"Radiological convention: the patient's left is the image's right. The {org} is therefore on the image's "
            f"{side}.")


def lw_query(case, wording):
    org, side = organ_phrase(case), CONV_SIDE[case["target"]]
    return f"the {org} on the {side} side of the image" if wording == "a" else f"the {org} that appears on the {side} of the image"


def rs_rewrite(sentence, side):
    """`sentence` with every image-side claim (pattern `tracefix.issues.claims.V2`) rewritten to `side`. Returns
    (text, n); n counts the claims that named the other side and were changed, so n = 0 if the sentence makes no
    image-side claim or names only `side`."""
    n = 0

    def sub(m):
        nonlocal n
        g = next(i for i in range(1, (m.lastindex or 0) + 1) if m.group(i))
        a, b = m.span(g)
        old = m.group(g)
        new = side.capitalize() if old[0].isupper() else side
        n += int(old.lower() != side)
        s0 = m.start()
        return m.group(0)[:a - s0] + new + m.group(0)[b - s0:]
    return V2.sub(sub, sentence), n


def image_midline(hu):
    """Spine midline from the CT alone: mean column of bone (HU > 180) in the posterior 60 % and central 40 % of the
    body (HU > -500); the body's mean column if fewer than 30 such pixels; the centre column of the image if there is
    no body. Returns (x, source), source being "bone", "body" or "frame"."""
    body = hu > -500
    ys, xs = np.nonzero(body)
    if not len(xs):
        return hu.shape[1] / 2, "frame"
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    cx, w = (x0 + x1) / 2, x1 - x0
    reg = np.zeros_like(body)
    reg[int(y0 + 0.4 * (y1 - y0)):y1 + 1, int(cx - 0.2 * w):int(cx + 0.2 * w) + 1] = True
    bone = (hu > BONE_HU) & reg
    if bone.sum() >= MIN_BONE:
        return float(np.nonzero(bone)[1].mean()), "bone"
    return float(xs.mean()), "body"


def half_lf(mk, m):
    if mk is None or not mk.any():
        return 0
    dx = np.nonzero(mk)[1].mean() - m
    return 0 if abs(dx) < MARGIN * mk.shape[1] else int(np.sign(dx))


def box_half(box, m, w):
    if not box:
        return 0
    dx = (box[0] + box[2]) / 2 - m
    return 0 if abs(dx) < MARGIN * w else int(np.sign(dx))


def clip(b, w, h):
    x1, y1, x2, y2 = b
    x1, x2 = sorted((min(max(x1, 0), w - 1), min(max(x2, 0), w - 1)))
    y1, y2 = sorted((min(max(y1, 0), h - 1), min(max(y2, 0), h - 1)))
    return [float(x1), float(y1), float(x2), float(y2)]


def centred(cx, cy, bw, bh):
    return [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]


def mirror_box(b, m):
    """Box mirrored about the vertical line x = m."""
    return [2 * m - b[2], b[1], 2 * m - b[0], b[3]]


def tight(mk):
    ys, xs = np.nonzero(mk)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) else None


def box_iou(a, b):
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return float(ix * iy / u) if u > 0 else 0.0


def search_boxes(b, w, h):
    """The 27 boxes around box b that the mask check and Search nearby boxes (`mb`) try: centre shifted by -10, 0 or
    +10 % of the box width and of the box height, size scaled by 0.9, 1.0 or 1.1, each clipped to the image."""
    bw, bh = b[2] - b[0], b[3] - b[1]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return [clip(centred(cx + dx * bw, cy + dy * bh, bw * s, bh * s), w, h)
            for dx in (-0.1, 0.0, 0.1) for dy in (-0.1, 0.0, 0.1) for s in (0.9, 1.0, 1.1)]


def probe_extent_box(pm, w, h, start, sign, mid, delta):
    """The box of Re-fit the box (`lz`): the extent of the organ in the probe map `pm` (one logit per visual token of
    the model's input image) around a start box; no reference mask is used. Start from the token with the highest
    logit inside the start box on the side of the midline `mid` where the convention places the organ (`sign`: +1
    image right, -1 image left), or anywhere on that side if the box holds no such token. Take the 4-connected region
    around it of tokens whose logit is at least that logit minus `delta`, and return the bounding box of their grid
    squares in pixels (image of width w and height h). The token grid is laid uniformly over the image
    (`tools/repair_probe_maps.py`)."""
    from scipy import ndimage
    gh, gw = pm.shape
    ii, jj = np.mgrid[0:gh, 0:gw]
    xc, yc = (jj + 0.5) * w / gw, (ii + 0.5) * h / gh
    side = (xc > mid) if sign > 0 else (xc < mid)
    inside = (xc >= start[0]) & (xc <= start[2]) & (yc >= start[1]) & (yc <= start[3]) & side
    cand = inside if inside.any() else side
    i0, j0 = np.unravel_index(np.argmax(np.where(cand, pm, -np.inf)), pm.shape)
    lab, _ = ndimage.label(pm >= pm[i0, j0] - delta)
    ys, xs = np.nonzero(lab == lab[i0, j0])
    return [float(xs.min() * w / gw), float(ys.min() * h / gh), float((xs.max() + 1) * w / gw), float((ys.max() + 1) * h / gh)]
