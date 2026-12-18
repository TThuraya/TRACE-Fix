#!/usr/bin/env python3
"""Converts TotalSegmentator v3.0.0 to a compact form, read straight from the zip.

Unzipped, the dataset has about 118 files per scan (the CT and one mask per structure). The compact form keeps two
files per subject:
  <out>/<subject>/ct.nii.gz       the CT, byte-for-byte from the zip
  <out>/<subject>/labels.nii.gz   uint8 label map, 1..117 in the order of classes.json (0 = background)
Overlaps are thin seams between neighbours (counted per subject); kidney cysts are written last so a lesion is
never overwritten by its organ; otherwise the later class in classes.json wins.
Also copies meta.csv and writes classes.json and manifest.json (per subject: SHA-256 of both files, overlapping
voxels, number of structures present, shape, voxel size). Subjects already in the manifest are skipped, so a run
can be resumed.

Usage: convert_totalseg.py <zip> <out_dir> [--workers 4] [--limit N]
"""
import argparse
import gzip
import hashlib
import io
import json
import pathlib
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np


def members(zpath):
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    subj = {}
    for n in names:
        m = re.search(r"(s\d{4})/(ct\.nii\.gz|segmentations/([^/]+)\.nii\.gz)$", n)
        if m:
            d = subj.setdefault(m.group(1), {"ct": None, "seg": {}})
            if m.group(3):
                d["seg"][m.group(3)] = n
            else:
                d["ct"] = n
    meta = [n for n in names if n.endswith("meta.csv")]
    return subj, meta


def load(z, name):
    raw = z.read(name)
    data = gzip.decompress(raw) if name.endswith(".gz") else raw
    return nib.Nifti1Image.from_bytes(data), raw


def convert(args):
    zpath, out, sid, entry, classes = args
    od = pathlib.Path(out) / sid
    if (od / "labels.nii.gz").exists() and (od / "ct.nii.gz").exists():
        return sid, "exists", None
    od.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        ct, ct_raw = load(z, entry["ct"])
        lab = np.zeros(ct.shape, np.uint8)
        overlap = 0
        order = [(i, c) for i, c in enumerate(classes, 1) if not c.startswith("kidney_cyst")] + \
                [(i, c) for i, c in enumerate(classes, 1) if c.startswith("kidney_cyst")]     # lesions last: never overwritten
        for i, c in order:
            if c not in entry["seg"]:
                continue
            seg, _ = load(z, entry["seg"][c])
            m = np.asanyarray(seg.dataobj) > 0
            overlap += int((m & (lab > 0)).sum())
            lab[m] = i
    (od / "ct.nii.gz").write_bytes(ct_raw)
    nib.save(nib.Nifti1Image(lab, ct.affine, ct.header), od / "labels.nii.gz")
    h = {f: hashlib.sha256((od / f).read_bytes()).hexdigest() for f in ("ct.nii.gz", "labels.nii.gz")}
    present = [c for c in classes if c in entry["seg"]]
    return sid, "ok", {"sha256": h, "overlap_voxels": overlap, "n_classes_present_in_zip": len(present),
                       "shape": list(ct.shape), "zooms": [float(x) for x in ct.header.get_zooms()[:3]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip"), ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4), ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    subj, meta = members(a.zip)
    classes = sorted({c for d in subj.values() for c in d["seg"]})
    assert len(classes) <= 255
    (out / "classes.json").write_text(json.dumps({"index_base": 1, "classes": classes}, indent=1))
    with zipfile.ZipFile(a.zip) as z:
        for m in meta:
            (out / "meta.csv").write_bytes(z.read(m))
    sids = sorted(s for s, d in subj.items() if d["ct"])[: a.limit or None]
    print(f"{len(sids)} subjects, {len(classes)} classes", flush=True)
    man_p = out / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    jobs = [(a.zip, str(out), s, subj[s], classes) for s in sids if s not in man]
    with ProcessPoolExecutor(a.workers) as ex:
        for n, (sid, status, info) in enumerate(ex.map(convert, jobs, chunksize=2), 1):
            if info:
                man[sid] = info
            if n % 50 == 0 or n == len(jobs):
                man_p.write_text(json.dumps(man, indent=0))
                print(f"  {n}/{len(jobs)}", flush=True)
    man_p.write_text(json.dumps(man, indent=0))
    print(f"done: {len(man)} subjects in manifest", flush=True)


if __name__ == "__main__":
    sys.exit(main())
