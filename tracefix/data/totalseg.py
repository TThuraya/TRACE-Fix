"""TotalSegmentator v3.0.0 (the compact form written by tools/convert_totalseg.py) as 2D reasoning-segmentation cases.

Location: the directory named by the environment variable `TOTALSEG_DIR`; default `data/totalseg_v300_compact` in the
repository root. It holds classes.json and one folder per scan with ct.nii.gz and labels.nii.gz.
Orientation: volumes are reoriented to RAS+ (x towards the patient's right, y anterior, z superior) and an axial
slice is shown in RADIOLOGICAL convention: patient's right on the image's left, anterior at the top. So
image = slice.T flipped in both axes. `check_orientation` verifies it on anatomy (the liver lies on the image's left).
Rendering: the three-window CT composite `c1` (lung, mediastinal, soft-tissue windows as R, G, B). The presentation
each model receives (intensity window + geometry) is fixed per model in `PRESENTATION` and rendered by `present`.
"""
import functools
import json
import os
import pathlib

import nibabel as nib
import numpy as np

ROOT = pathlib.Path(os.environ.get("TOTALSEG_DIR", pathlib.Path(__file__).resolve().parents[2] / "data/totalseg_v300_compact"))
WINDOWS = ((1500, -600), (400, 40), (350, 40))          # c1: lung, mediastinal, soft tissue, as (width, level) in HU

# target -> (explicit query, implicit query)
TARGETS = {
    "liver": ("the liver", "the largest solid organ in the upper abdomen, which produces bile"),
    "spleen": ("the spleen", "the organ in the upper left abdomen that filters blood"),
    "stomach": ("the stomach", "the hollow organ where food is first digested"),
    "urinary_bladder": ("the urinary bladder", "the organ that stores urine"),
    "kidney_left": ("the left kidney", "the organ that filters blood to make urine, on the patient's left side"),
    "kidney_right": ("the right kidney", "the organ that filters blood to make urine, on the patient's right side"),
    "adrenal_gland_left": ("the left adrenal gland", "the small gland that sits on top of the patient's left kidney"),
    "adrenal_gland_right": ("the right adrenal gland", "the small gland that sits on top of the patient's right kidney"),
    "lung_upper_lobe_left": ("the upper lobe of the left lung", "the top part of the patient's left lung"),
    "lung_upper_lobe_right": ("the upper lobe of the right lung", "the top part of the patient's right lung"),
    "pancreas": ("the pancreas", "the gland behind the stomach that produces insulin"),
    "gallbladder": ("the gallbladder", "the small sac under the liver that stores bile"),
    "thyroid_gland": ("the thyroid gland", "the butterfly-shaped gland in the front of the neck"),
    "kidney_cyst_left": ("the cyst in the left kidney", "the fluid-filled lesion in the patient's left kidney"),
    "kidney_cyst_right": ("the cyst in the right kidney", "the fluid-filled lesion in the patient's right kidney"),
}
SIDE = {t: ("left" if t.endswith("_left") else "right" if t.endswith("_right") else None) for t in TARGETS}


@functools.lru_cache(maxsize=1)
def classes():
    return json.loads((ROOT / "classes.json").read_text())["classes"]


def label_id(name):
    return classes().index(name) + 1


@functools.lru_cache(maxsize=4)
def volume(sid):
    ct = nib.as_closest_canonical(nib.load(ROOT / sid / "ct.nii.gz"))
    lab = nib.as_closest_canonical(nib.load(ROOT / sid / "labels.nii.gz"))
    return np.asanyarray(ct.dataobj, dtype=np.float32), np.asanyarray(lab.dataobj)


def to_display(sl):
    """RAS axial slice [x, y] -> radiological image [row, col]: anterior up, patient's right on the left."""
    return np.ascontiguousarray(sl.T[::-1, ::-1])


def render(sid, z, target):
    ct, lab = volume(sid)
    hu = to_display(ct[:, :, z])
    rgb = np.stack([(np.clip((hu - (l - w / 2)) / w, 0, 1) * 255).astype(np.uint8) for w, l in WINDOWS], -1)
    gt = to_display(lab[:, :, z]) == label_id(target)
    return rgb, gt


def check_orientation(sids):
    """Fraction of scans whose liver centroid falls on the image's LEFT half (radiological convention)."""
    ok, n = 0, 0
    for sid in sids:
        _, lab = volume(sid)
        m = lab == label_id("liver")
        if m.sum() < 1000:
            continue
        z = int(np.argmax(m.sum((0, 1))))
        cols = np.nonzero(to_display(m[:, :, z]))[1]
        ok += cols.mean() < m.shape[0] / 2
        n += 1
    return ok, n


def labels(sid):
    """The RAS-canonical label map alone (no CT), for indexing."""
    return np.asanyarray(nib.as_closest_canonical(nib.load(ROOT / sid / "labels.nii.gz")).dataobj)


def slices_for(sid, target, min_px=50, lab=None):
    """Largest-area and median-area axial slices of `target` in scan `sid` (>= min_px pixels)."""
    lab = volume(sid)[1] if lab is None else lab
    area = (lab == label_id(target)).sum((0, 1))
    nz = np.nonzero(area >= min_px)[0]
    if nz.size == 0:
        return []
    zmax = int(nz[np.argmax(area[nz])])
    zmed = int(nz[np.argmin(np.abs(area[nz] - np.median(area[nz])))])
    return [("max", zmax, int(area[zmax]))] + ([("median", zmed, int(area[zmed]))] if zmed != zmax else [])


# --- presentations: intensity window + geometry ------------------------------------------------------------------
PRESENT_WINDOWS = {"c1": WINDOWS, "soft": ((400, 40),) * 3,
                   # MedGemma's documented CT encoding (Google-Health notebook):
                   # HU (-1024, 1024), (-135, 215), (0, 80) as R, G, B
                   "mg3": ((2048, 0), (350, 40), (80, 40))}
CROP_MARGIN, CROP_SIZE = 8, 512
# chosen per model on the design split by tools/presentation_audit.py (results/presentation/summary.json)
PRESENTATION = {"medgemma": "c1+native", "lens": "c1+crop512", "vr": "c1+native", "medreasoner": "soft+native"}


def window_rgb(hu, window):
    return np.stack([(np.clip((hu - (l - w / 2)) / w, 0, 1) * 255).astype(np.uint8) for w, l in PRESENT_WINDOWS[window]], -1)


def present_slice(hu, lb, presentation):
    """(rgb uint8, label slice uint8) of a display-oriented slice in a presentation 'window+geometry'.
    Geometry: native, or crop512 = body crop (HU > -500, 8 px margin), padded to a square, resized to 512 px
    (bicubic image, nearest labels). The same rendering as tools/presentation_audit.present."""
    from PIL import Image
    window, geom = presentation.split("+")
    rgb, lb = window_rgb(hu, window), lb.astype(np.uint8)
    if geom == "crop512":
        ys, xs = np.nonzero(hu > -500)
        h, w = hu.shape
        y0, y1 = max(0, ys.min() - CROP_MARGIN), min(h, ys.max() + CROP_MARGIN + 1)
        x0, x1 = max(0, xs.min() - CROP_MARGIN), min(w, xs.max() + CROP_MARGIN + 1)
        rgb, lb = rgb[y0:y1, x0:x1], lb[y0:y1, x0:x1]
        s = max(rgb.shape[:2])
        py, px = (s - rgb.shape[0]) // 2, (s - rgb.shape[1]) // 2
        sq, sl = np.zeros((s, s, 3), np.uint8), np.zeros((s, s), np.uint8)
        sq[py:py + rgb.shape[0], px:px + rgb.shape[1]] = rgb
        sl[py:py + lb.shape[0], px:px + lb.shape[1]] = lb
        rgb = np.asarray(Image.fromarray(sq).resize((CROP_SIZE, CROP_SIZE), Image.BICUBIC))
        lb = np.asarray(Image.fromarray(sl).resize((CROP_SIZE, CROP_SIZE), Image.NEAREST))
    elif geom != "native":
        raise ValueError(presentation)
    return rgb, lb


def present(sid, z, presentation):
    """(rgb, label slice) of scan `sid`, axial slice z, in a presentation."""
    ct, lab = volume(sid)
    return present_slice(to_display(ct[:, :, z]), to_display(lab[:, :, z]), presentation)


def present_hu(sid, z, presentation):
    """(HU float32, label slice) in the presentation's GEOMETRY, for display (figures re-window the HU)."""
    from PIL import Image
    ct, lab = volume(sid)
    hu, lb = to_display(ct[:, :, z]).astype(np.float32), to_display(lab[:, :, z]).astype(np.uint8)
    if presentation.split("+")[1] == "native":
        return hu, lb
    ys, xs = np.nonzero(hu > -500)
    h, w = hu.shape
    y0, y1 = max(0, ys.min() - CROP_MARGIN), min(h, ys.max() + CROP_MARGIN + 1)
    x0, x1 = max(0, xs.min() - CROP_MARGIN), min(w, xs.max() + CROP_MARGIN + 1)
    hu, lb = hu[y0:y1, x0:x1], lb[y0:y1, x0:x1]
    s = max(hu.shape)
    py, px = (s - hu.shape[0]) // 2, (s - hu.shape[1]) // 2
    H, L = np.full((s, s), -1000, np.float32), np.zeros((s, s), np.uint8)
    H[py:py + hu.shape[0], px:px + hu.shape[1]] = hu
    L[py:py + lb.shape[0], px:px + lb.shape[1]] = lb
    return (np.asarray(Image.fromarray(H).resize((CROP_SIZE, CROP_SIZE), Image.BICUBIC)),
            np.asarray(Image.fromarray(L).resize((CROP_SIZE, CROP_SIZE), Image.NEAREST)))
