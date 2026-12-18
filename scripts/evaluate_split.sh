#!/usr/bin/env bash
# Evaluates TRACE-Fix on the validation or the test split. Every threshold, probe and repair variant is read from the
# outputs of scripts/development.sh; every output of this script carries the cohort's name.
#   part 1  the side battery: every model on every case in four conditions (the request, the request naming the twin,
#           the mirrored image, both)
#   part 2  every check on every failure and the stage walk with reference masks; the re-reads that the walk without
#           reference masks needs; planted rationale sentences on host cases (VisionReasoner)
#   part 3  the loop with reference masks and five policies (H1, H4, per-failure agreement); test H3 on natural
#           failures and on planted sentences; test H5; the loop without reference masks (H2); the read-outs
# Usage: scripts/evaluate_split.sh totalseg_c1_deva totalseg_c1_deva2   validation split; the second cohort holds
#                                                                      extra hosts for the planted sentences
#        scripts/evaluate_split.sh totalseg_c1_test                     test split
source "$(dirname "$0")/env.sh"
C=${1:?usage: scripts/evaluate_split.sh <cohort> [<extra host cohort>]}; C2=${2:-}
ST=results/stage/stage_c1_$C.json; HOSTS=$C${C2:+,$C2}
[ -f cohorts/$C.json ] || { echo "cohorts/$C.json missing"; exit 1; }

# part 1
for m in $MODELS; do
  step ${C}_battery_$m $PY tools/laterality_battery.py $m --cohort $C --conds native,qswap,flip,flipswap
done
[ -n "$C2" ] && step ${C2}_battery_vr $PY tools/laterality_battery.py vr --cohort $C2 --conds native

# part 2
step ${C}_lat_read $PY tools/laterality_read.py --cohort $C
for m in $MODELS; do
  step ${C}_perception_extract_$m $PY tools/perception_probe.py extract-c1 $m --cohort $C
  step ${C}_perception_read_$m $PY tools/perception_probe.py read-c1 $m --cohort $C
done
step ${C}_probe_maps $PY tools/repair_probe_maps.py all --cohort $C
step ${C}_side_prob_medgemma $PY tools/side_prob.py medgemma --cohort $C --sources battery --fails
step ${C}_side_score_lens $PY tools/side_score.py lens --cohort $C --sources battery --fails
for m in vr medreasoner; do
  step ${C}_side_prob_$m $PY tools/side_prob.py $m --cohort $C --sources battery --fails
  step ${C}_meter_$m $PY tools/reasoning_meter.py $m --phase natural --cohort $C
done
step ${C}_side_prob_read $PY tools/side_prob_read.py --cohort $C
step ${C}_side_read $PY tools/side_read.py --cohort $C
step ${C}_reasoning_read $PY tools/reasoning_read.py --cohort $C ${C2:+--hosts $C2}
step ${C}_geometry $PY tools/loc_geometry.py --cohort $C
for m in medgemma vr medreasoner; do step ${C}_intervene_$m $PY tools/loc_intervene.py $m --cohort $C; done
step ${C}_intervene_read $PY tools/loc_intervene.py --read --cohort $C
step ${C}_stage $PY tools/stage_refresh.py --cohort $C
$PY - "$ST" <<'PYEOF' || { echo "stage walk check failed"; exit 1; }
import json, sys                     # every failure has a stage, an issue and a matched repair
sys.path.insert(0, "tools")
from loop_run import matched_arm
S = json.load(open(sys.argv[1])); K = {"MedGemma-4B": "medgemma", "LENS-3B": "lens", "VisionReasoner-7B": "vr", "MedReasoner-7B": "medreasoner"}
assert set(S) == set(K), sorted(S)
for nm, o in S.items():
    bad = [c["key"] for c in o["cases"] if c.get("stage") and (not c.get("issue") or matched_arm(K[nm], c["issue"]) is None)]
    assert not bad and o["perception_read_available"], (nm, bad[:5])
    print(nm, "failures", o["failures"], "stages", o["stages"], "all repairs present")
PYEOF
for m in medgemma vr medreasoner; do step ${C}_lf_reread_$m $PY tools/labelfree_reread.py $m --cohort $C; done
step ${C}_plant_r1 $PY tools/reasoning_meter.py vr --phase plant_r1 --cohort $C
[ -n "$C2" ] && step ${C2}_plant_r1 $PY tools/reasoning_meter.py vr --phase plant_r1 --cohort $C2
step ${C}_reasoning_read2 $PY tools/reasoning_read.py --cohort $C ${C2:+--hosts $C2}

# part 3
for m in vr medreasoner lens medgemma; do step ${C}_loop_$m $PY tools/loop_run.py $m --cohort $C --stage $ST --lz extent; done
for m in vr medreasoner; do step ${C}_h3nat_$m $PY tools/h3_natural.py $m --cohort $C --stage $ST; done
for m in vr medreasoner lens medgemma; do step ${C}_h5_$m $PY tools/h5_run.py $m --cohort $C --stage $ST --lz extent; done
step ${C}_h3_planted $PY tools/h3_planted.py --cohorts $HOSTS --arms rs,ra,lw
step ${C}_h3_routing $PY tools/h3_routing.py --run --cohort $C --hosts $HOSTS
for m in vr medreasoner lens medgemma; do
  step ${C}_product_$m $PY tools/loop_run.py $m --mode product --cohort $C --stage $ST --lz extent
done
step ${C}_read_loop $PY tools/loop_read.py --cohort $C
step ${C}_read_h3nat $PY tools/h3_natural.py --read --cohort $C
step ${C}_read_h3planted $PY tools/h3_planted.py --read --cohorts $HOSTS
step ${C}_read_h3route $PY tools/h3_routing.py --read --cohort $C --hosts $HOSTS
step ${C}_read_h5 $PY tools/h5_run.py --read --cohort $C --stage $ST
step ${C}_read_intervene $PY tools/loc_intervene.py --read --cohort $C
echo "evaluation done: $C"
