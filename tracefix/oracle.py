"""Oracle inputs for the swap tests (one stage replaced by an oracle), written from the reference mask only.

The reasoning swap gives the model a CORRECT rationale and lets it continue; if its action then
recovers, reasoning was the bottleneck. The oracle states only what the mask determines: which part
of the image holds the target, and roughly how large it is (small < 0.5 %, medium-sized < 3 % of the
image, else large). Sides are in IMAGE coordinates (the image's left or right), the convention in which
these models were found to state sides. The localisation swap uses the true box (the tight box of the
mask) and interior points.
"""
import numpy as np


def describe(gt):
    ys, xs = np.nonzero(gt)
    h, w = gt.shape
    side = "left" if xs.mean() < w / 2 else "right"
    vert = "upper" if ys.mean() < h / 2 else "lower"
    frac = gt.sum() / gt.size
    size = "small" if frac < 0.005 else "medium-sized" if frac < 0.03 else "large"
    return {"side": side, "vertical": vert, "size": size}


def rationale(gt, task):
    d = describe(gt)
    what = {"brain_mri": "an abnormal region of altered signal, consistent with a tumour",
            "lung_ct": "an abnormal soft-tissue density, consistent with a tumour",
            "polyp": "a raised mucosal lesion, consistent with a polyp"}.get(task, "the abnormal region")
    return (f"The image shows {d['size']} {what}. It lies in the {d['vertical']} {d['side']} part of the image. "
            f"That region is the target, so the bounding box should enclose it tightly."), d


def rationale_target(gt, name):
    """Oracle rationale for a named anatomical target (TotalSegmentator queries). It names the structure, which is
    what an implicit query asks the model to work out, and says where it lies in IMAGE coordinates, which is what a
    laterality query asks it to work out (the patient's left is on the image's right)."""
    d = describe(gt)
    return (f"The target is {name}. In this image it is the {d['size']} structure in the {d['vertical']} {d['side']} "
            f"part of the image. That region is the target, so the bounding box should enclose it tightly."), d


def box(gt):
    ys, xs = np.nonzero(gt)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def interior_point(gt):
    """The pixel deepest inside the mask (largest distance to its border): an unambiguous positive point."""
    from scipy import ndimage
    d = ndimage.distance_transform_edt(gt)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return [int(x), int(y)]


def two_interior_points(gt):
    """Two positive points: the deepest pixel, and the deepest pixel at least a quarter of the mask's
    size away from it (MedReasoner's action is a box plus two distinct points)."""
    from scipy import ndimage
    d = ndimage.distance_transform_edt(gt)
    y1, x1 = np.unravel_index(int(np.argmax(d)), d.shape)
    yy, xx = np.indices(gt.shape)
    far = np.hypot(yy - y1, xx - x1) >= 0.25 * np.sqrt(gt.sum())
    d2 = np.where(far & gt, d, 0)
    if d2.max() <= 0:
        return [[int(x1), int(y1)], [int(x1), int(y1)]]
    y2, x2 = np.unravel_index(int(np.argmax(d2)), d2.shape)
    return [[int(x1), int(y1)], [int(x2), int(y2)]]
