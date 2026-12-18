# Data

All experiments use version 3.0.0 of the TotalSegmentator dataset: 1,939 CT scans with reference masks for 117
structures (Wasserthal, Zenodo, doi:10.5281/zenodo.22688904). The CT scans are not part of this repository; the
cohort files rebuild every case from the public dataset.

## 1. Download and convert

Download the dataset archive from Zenodo, then convert it to the compact form the code reads: two files per scan,
the CT and one label map, instead of about 118 files per scan in the original archive.

```bash
python tools/convert_totalseg.py /path/to/downloaded/archive.zip data/totalseg_v300_compact --workers 4
```

This writes `<out>/<scan>/ct.nii.gz` (copied unchanged), `<out>/<scan>/labels.nii.gz` (one `uint8` label map,
classes numbered in the order of `classes.json`), `classes.json`, `meta.csv` and a manifest with the SHA-256 of every
written file. Point `TOTALSEG_DIR` to the output if it is not `data/totalseg_v300_compact`.

## 2. Splits

`splits/totalseg_split.json` follows the official `split` column of the dataset's `meta.csv`. The 109 scans of the
official test split form the test split (`splits/totalseg_test_ids.txt`; its SHA-256 is stored in the split file and
checked by `tools/cohort_c1.py`). The other 1,830 scans are divided by a seeded permutation into the design split
(`dev_b`, 915 scans) and the validation split (`dev_a`, 915 scans), listed in `cohorts/totalseg_dev.json`. Every
probe, threshold and repair variant is fitted or chosen on the design split. Only the cohort `totalseg_c1_test` may
hold test scans; `tools/split_guard.py` enforces this.

## 3. Cohorts

Each file in `cohorts/` lists its cases (scan, structure, slice, request) and the rule and seed that drew them.

| cohort | split | cases | used for |
|---|---|---|---|
| `totalseg_dev` | validation | 240 | first development survey; the file also lists the scans of both splits |
| `totalseg_probe_devb` | design | 593 slices | fitting the perception probes |
| `totalseg_hosts` | design | 294 | correct cases that host the planted faults |
| `totalseg_b` | validation | 960 | development survey of eight large targets |
| `totalseg_c1_devb` | design | 180 | evaluation cohort of the design split |
| `totalseg_c1fresh_devb` | design | 120 | fresh scans for the side-repair prediction test |
| `totalseg_c1_deva` | validation | 180 | evaluation cohort of the validation split |
| `totalseg_c1_deva2` | validation | 180 | extra hosts for the planted rationale sentences |
| `totalseg_c1_test` | test | 275 | evaluation cohort of the test split |

The evaluation cohorts (`totalseg_c1_*`) cover six structures that have a twin across the spine: the left and right
kidney, the left and right upper lobe of the lung, the liver and the spleen. A scan qualifies for a structure if the
structure is not cut off by the scan (none of it lies in the first or last three slices) and if at least one axial
slice shows at least 769 pixels of the structure and at least 200 pixels of its twin, with at least 10 % of the
slice inside the body (above -500 HU). The case is the middle qualifying slice with the explicit request, such as
"the left kidney". Slices are axial and shown in the
radiological convention (the patient's left on the right of the image). The design and validation cohorts hold 30
cases per structure; the test cohort holds every qualifying test scan.

The two development surveys (`totalseg_dev`, `totalseg_b`) use validation-split scans; the validation cohorts
(`totalseg_c1_deva`, `totalseg_c1_deva2`) are drawn only from scans that no earlier cohort used.
`scripts/build_cohorts.sh` rebuilds the cohort files from the dataset.
