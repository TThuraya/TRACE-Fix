"""Per-condition scores for stage records (TotalSegmentator cases), shared by tools/survey.py, the planted-fault runs
and the other run scripts. Mask: Dice, sizes, the predicted mask's box, the share of the mask on the target and, for
left/right targets, on the opposite-side structure. Localisation (box actions): the best IoU of the emitted boxes with
the true box, and whether each point inside the image lies in the reference mask."""
import numpy as np

from tracefix import oracle as OR
from tracefix.data import totalseg as TS


def dice(p, g):
    s = p.sum() + g.sum()
    return float(2 * (p & g).sum() / s) if s else 0.0


def iou(b, g):
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0]) + 1); iy = max(0, min(b[3], g[3]) - max(b[1], g[1]) + 1)
    u = (b[2] - b[0] + 1) * (b[3] - b[1] + 1) + (g[2] - g[0] + 1) * (g[3] - g[1] + 1) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def contralateral(target):
    """The opposite-side structure(s) of a left/right target; a cyst's counterpart is the other kidney and its cysts."""
    side = TS.SIDE[target]
    if side is None:
        return []
    other = target[: -len(side)] + ("right" if side == "left" else "left")
    return [other, other.replace("kidney_cyst", "kidney")] if target.startswith("kidney_cyst") else [other]


def contra_mask(case):
    con = contralateral(case["target"])
    if not con:
        return None
    return np.isin(TS.to_display(TS.volume(case["case_id"])[1][:, :, case["z"]]), [TS.label_id(t) for t in con])


def score_mask(mk, gt, contra):
    n = int(mk.sum())
    out = {"dice": dice(mk, gt), "pred_pixels": n, "gt_pixels": int(gt.sum()),
           "on_target_frac": float((mk & gt).sum() / n) if n else None,
           "pred_box": OR.box(mk) if n else None}
    if contra is not None:
        out["contra_frac"] = float((mk & contra).sum() / n) if n else None
    return out


def score_loc(loc, gt):
    if loc.get("type") != "box":
        return loc
    g, h, w = OR.box(gt), *gt.shape
    pts = [p for p in loc.get("points") or [] if 0 <= int(p[1]) < h and 0 <= int(p[0]) < w]
    return {**loc, "box_iou": max((iou(list(map(int, b)), g) for b in loc["boxes"]), default=0.0),
            "points_in_gt": [bool(gt[int(p[1]), int(p[0])]) for p in pts]}
