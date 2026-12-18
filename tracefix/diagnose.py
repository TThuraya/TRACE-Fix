"""The stage rule and the place and size read as functions, for use on any single output of a model.

`tools/stage_refresh.py` walks the failures of a cohort through the checks. The functions here apply the same rules to
other outputs: planted faults, the repaired outputs inside the loop, and the diagnosis baselines. Except for the
label-free variant of `output_only`, they use the reference mask (the label map of the slice) or reads derived from it.

  geo_class(...)      place and size of one output, the read of `tools/loc_geometry.py`: the label under the centre of
                      the box and the size of the box relative to the target -> L1 twin / L2 other structure /
                      L2u unlabelled / L3 too large / L4 too small / box right, mask failed / no output
                      (LENS writes no box and is classed from its mask)
  stage_cause(...)    the stage rule at the level of the stage: perception -> reasoning -> localisation -> mask; the
                      first check that fails names the failing stage
  output_only(...)    the output-only rules, a diagnosis baseline that sees only the output, with and without
                      reference masks
"""
import numpy as np


def _tight(m):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def reference(model, box, mk):
    """(centre (x, y), area) of the output that the place and size read uses: the box, or for LENS, which writes no
    box, the mask. None if there is no output."""
    if model != "lens":
        if not box:
            return None
        b = [float(v) for v in box]
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), _area(b)
    if mk is None or not mk.any():
        return None
    ys, xs = np.nonzero(mk)
    return (xs.mean(), ys.mean()), float(mk.sum())


def geo_class(model, box, mk, lab, target, twin, limits, identity_outcome=None):
    """Place and size class of one output -> (class, centre, ratio).

    lab: label map in the frame of the model's input; twin: the target's counterpart across the spine, or None;
    limits: (lo, hi) limits of the size ratio, the 10th and 90th percentile over the model's correct outputs on the
    design split; identity_outcome: survey_identity.read(...)['outcome'], used for LENS, which is classed from its
    mask. centre is the label under the centre of the box (target, twin, unlabelled or the name of another structure)
    and ratio the area of the box divided by the area of the target's tight box. Both are None for LENS and when
    there is no output."""
    import sys
    from tracefix.data import totalseg as TS
    tid = TS.label_id(target)
    wid = TS.label_id(twin) if twin else None
    gt = lab == tid
    if model == "lens":
        idt = identity_outcome or ""
        return {"over": "L3 too large", "under": "L4 too small", "swap": "L1 twin (laterality)", "unlabelled": "L2u unlabelled",
                "empty": "no output"}.get(idt, "L2 other structure" if idt.startswith("other") else "no output"), None, None
    rf = reference(model, box, mk)
    if rf is None or not gt.any():
        return "no output", None, None
    (cx, cy), a = rf
    h, w = lab.shape
    lv = int(lab[min(max(int(round(cy)), 0), h - 1), min(max(int(round(cx)), 0), w - 1)])
    centre = "target" if lv == tid else "twin" if (wid is not None and lv == wid) else ("unlabelled" if lv == 0 else TS.classes()[lv - 1])
    ratio = a / _area(_tight(gt))
    lo, hi = limits
    if centre == "target":
        cl = "L3 too large" if ratio > hi else "L4 too small" if ratio < lo else "box right, mask failed"
    elif centre == "twin":
        cl = "L1 twin (laterality)"
    elif centre == "unlabelled":
        cl = "L2u unlabelled"
    else:
        cl = "L2 other structure"
    return cl, centre, ratio


def stage_cause(read, meter_verdict, half, cls, search_best=None, true_box_dice=None):
    """The stage rule at the level of the stage -> (stage, part).

    read: the perception check, True if one of the three highest-scoring probe tokens lies on the target (False: not
    encoded); meter_verdict: the verdict of the pointing meter, where "reasoning-caused" stands for "caused by
    sentence k*" (None for a model without a rationale or a target without a side); half: the image half of the
    output relative to the target's half (+1 the target's, -1 the twin's, 0 on the midline or empty); cls: the class
    from `geo_class`; search_best: the best Dice over the 27 nearby boxes (None: no search was run); true_box_dice:
    the Dice of the mask decoded from the true box, the tight box of the reference mask.
    A right box with a failed mask is a mask failure if a nearby box reaches Dice 0.5 (M1), if the true box fails
    too (M2) or if no search was run; otherwise the stage is localisation ("needs a different box")."""
    if read is False:
        return "perception", "not encoded"
    if meter_verdict in ("reasoning-caused", "drifted") and half != 1:
        return "reasoning", "decisive sentence" if meter_verdict == "reasoning-caused" else "drifted"
    if half == -1 or (half == 0 and cls == "L1 twin (laterality)"):
        return "localisation", "wrong side"
    if cls in ("L2 other structure", "L2u unlabelled"):
        return "localisation", "wrong place"
    if cls in ("L3 too large", "L4 too small"):
        return "localisation", "wrong size"
    if cls == "L1 twin (laterality)":
        return "localisation", "wrong side"
    if cls == "box right, mask failed":
        if search_best is not None and search_best >= 0.5:
            return "mask", "prompt-limited (M1)"
        if true_box_dice is not None and true_box_dice < 0.5:
            return "mask", "decoder-limited (M2)"
        if search_best is None:
            return "mask", "unread (no search)"
        return "localisation", "needs a different box"
    return "not explained", cls


def output_only(half, cls, half_lf=None):
    """The output-only rules, a diagnosis baseline that sees only the output -> (with reference masks, without).

    With reference masks (half, cls as in `stage_cause`): output on the twin's half -> wrong side; otherwise class
    L1 twin, L2 other structure, L2u unlabelled or no output -> wrong place; class L3 too large or L4 too small (on
    the target, size outside the model's limits) -> wrong size; otherwise mask. The rules never name perception or
    reasoning. Without reference masks (half_lf: the image half of the output relative to the side given by the
    display convention; None: not computed): output on the opposite half -> wrong side, otherwise no call."""
    if half == -1:
        lab = ("localisation", "wrong side")
    elif cls in ("L1 twin (laterality)", "L2 other structure", "L2u unlabelled", "no output"):
        lab = ("localisation", "wrong place")
    elif cls in ("L3 too large", "L4 too small"):
        lab = ("localisation", "wrong size")
    else:
        lab = ("mask", "mask")
    lf = None if half_lf is None else (("localisation", "wrong side") if half_lf == -1 else ("no call", "no call"))
    return lab, lf
