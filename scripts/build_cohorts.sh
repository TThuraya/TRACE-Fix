#!/usr/bin/env bash
# Rebuilds the cohort files from the dataset and compares them with the files in cohorts/, which are the ones the
# experiments used. The rebuild runs in a scratch copy of the repository, in the order in which the cohorts were
# first built: the validation cohorts exclude every scan that an earlier cohort used, so the order matters.
# Needs the dataset (docs/DATA.md); CPU only. Every cohort is drawn with a fixed seed:
#   totalseg_dev            first development survey; the file also fixes the design split (dev_b) and the
#                           validation split (dev_a) of the 1,830 non-test scans
#   totalseg_probe_devb     design-split slices that the perception probes are fitted on
#   totalseg_hosts          design-split cases that can host the planted faults
#   totalseg_b              development survey of eight large targets
#   totalseg_c1_devb        evaluation cohort of the design split
#   totalseg_c1fresh_devb   fresh design-split scans for the side-repair prediction test
#   totalseg_c1_deva        evaluation cohort of the validation split
#   totalseg_c1_deva2       extra validation-split cases that host the planted rationale sentences
#   totalseg_c1_test        evaluation cohort of the test split (only with --test)
# The index of the non-test scans (data/totalseg_dev_index.json) is copied, or rebuilt with --index (slow: it reads
# every label map once).
# Usage: scripts/build_cohorts.sh [--index] [--test] [scratch directory, default a new temporary one]
source "$(dirname "$0")/env.sh"
INDEX=0; TEST=0
while [ "${1:-}" = "--index" ] || [ "${1:-}" = "--test" ]; do
  [ "$1" = "--index" ] && INDEX=1; [ "$1" = "--test" ] && TEST=1; shift
done
ROOT=$PWD; W=${1:-$(mktemp -d)}/TRACE-Fix
export TOTALSEG_DIR=$(cd "${TOTALSEG_DIR:-data/totalseg_v300_compact}" && pwd) || exit 1
[ -e "$W" ] && { echo "$W exists"; exit 1; }
mkdir -p "$W/cohorts" "$W/data" && cp -R tracefix backbones tools splits "$W"/ || exit 1
[ $INDEX = 0 ] && cp data/totalseg_dev_index.json "$W/data/"
cd "$W" && mkdir -p logs && echo "rebuilding in $W"

[ $INDEX = 1 ] && step cohort_index $PY tools/totalseg_cohort.py index
step cohort_dev $PY tools/totalseg_cohort.py build
step cohort_probe $PY tools/perception_probe.py cohort
step cohort_hosts $PY tools/planted.py hosts
step cohort_b $PY tools/cohort_b.py
step cohort_c1_devb $PY tools/cohort_c1.py
step cohort_c1fresh_devb $PY tools/cohort_c1.py --fresh
step cohort_c1_deva $PY tools/cohort_c1.py --deva
step cohort_c1_deva2 $PY tools/cohort_c1.py --deva2
[ $TEST = 1 ] && step cohort_c1_test $PY tools/cohort_c1.py --test

cd "$ROOT" && $PY - "$W" <<'PYEOF'
import json, pathlib, sys
W = pathlib.Path(sys.argv[1]); bad = 0
files = sorted(W.glob("cohorts/*.json")) + ([W / "data/totalseg_dev_index.json"] if (W / "logs/cohort_index.log").exists() else [])
for f in files:
    new, old = json.loads(f.read_text()), json.loads((pathlib.Path(f.parent.name) / f.name).read_text())
    if f.parent.name == "data":
        same = new == old
    else:
        rows = lambda d: [json.dumps(r, sort_keys=True) for r in (d.get("cases") or d.get("slices"))]
        same = rows(new) == rows(old) and all(new.get(k) == old.get(k) for k in ("dev_a", "dev_b", "seed"))
    bad += not same
    print(("same       " if same else "DIFFERENT  ") + f"{f.parent.name}/{f.name}")
sys.exit(1 if bad else 0)
PYEOF
