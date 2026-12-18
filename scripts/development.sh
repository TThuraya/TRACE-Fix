#!/usr/bin/env bash
# Every step before the validation and test runs, in an order that respects what each step reads: the development
# surveys, and everything that is fitted, measured or chosen on the design split. The validation and test runs
# (scripts/evaluate_split.sh) read the outputs of this script and change none of them.
#   part 1  development surveys (descriptive; on validation-split scans, which the validation cohort then excludes),
#           and the input presentation and target size analyses on design-split cases
#   part 2  perception probes, and planted perception, localisation and mask faults on correct host cases
#   part 3  the side battery with its placebo and follow-up conditions, and the two side readouts
#   part 4  the pointing meter, the perception issue, the localisation checks, and the stage walk
#   part 5  every repair on the design-split failures, the choice of the repair variants, the validation of the
#           checks without reference masks, and the diagnosis baselines
#   part 6  the tests on the design split as a preview (descriptive); these runs used the first version of Re-fit the
#           box (the model's usual size, --lz fixed), the later runs use the probe's extent (the default)
# GPU steps load one model at a time. Usage: scripts/development.sh [first part, default 1]
source "$(dirname "$0")/env.sh"
FROM=${1:-1}

if [ "$FROM" -le 1 ]; then
  for m in $MODELS; do step survey_dev_$m $PY tools/survey.py $m --cohort totalseg_dev; done
  step survey_identity_dev $PY tools/survey_identity.py --cohort totalseg_dev
  step survey_claims_dev $PY tools/survey_claims.py --cohort totalseg_dev
  step survey_attribution_dev $PY tools/survey_attribution.py --cohort totalseg_dev
  for m in $MODELS; do step presentation_$m $PY tools/presentation_audit.py run $m; done
  step presentation_summary $PY tools/presentation_audit.py summary
  for m in $MODELS; do step zoom_$m $PY tools/zoom_probe.py run $m; done
  step zoom_summary $PY tools/zoom_probe.py summary
  for m in $MODELS; do step survey_b_$m $PY tools/survey.py $m --cohort totalseg_b --presentation auto; done
  step survey_identity_b $PY tools/survey_identity.py --cohort totalseg_b --presentation auto
  step survey_claims_b $PY tools/survey_claims.py --cohort totalseg_b --presentation auto
  step mirror_b $PY tools/mirror_position.py --cohort totalseg_b
fi

if [ "$FROM" -le 2 ]; then
  for m in vr medreasoner lens medgemma; do
    step perception_extract_$m $PY tools/perception_probe.py extract $m
    step perception_read_$m $PY tools/perception_probe.py read $m
  done
  for m in $MODELS; do
    step screen_hosts_$m $PY tools/survey.py $m --cohort totalseg_hosts --native-only
    [ -f results/planted/${m}_f6_sigma.json ] || step planted_sigma_$m $PY tools/planted.py sigma $m
    step planted_$m $PY tools/planted.py run $m --max-hosts 40
    step perception_hosts_extract_$m $PY tools/perception_probe.py extract-hosts $m
    step perception_hosts_read_$m $PY tools/perception_probe.py read-hosts $m
  done
  step planted_score $PY tools/planted_score.py
fi

if [ "$FROM" -le 3 ]; then
  for m in $MODELS; do
    step battery_$m $PY tools/laterality_battery.py $m
    step battery_repeat_$m $PY tools/laterality_battery.py $m --repeat 20
  done
  for p in fixedside inverted; do step battery_plant_$p $PY tools/laterality_battery.py vr --plant $p; done
  step laterality_read $PY tools/laterality_read.py
  step laterality_extra $PY tools/laterality_extra.py
  step side_predictions $PY tools/c1b_predictions.py
  for m in $MODELS; do step placebo_$m $PY tools/laterality_battery.py $m --conds qpara,shift; done
  for m in vr medreasoner; do step rationale_edit_$m $PY tools/rationale_edit.py $m; done
  for m in $MODELS; do
    step fresh_$m $PY tools/laterality_battery.py $m --cohort totalseg_c1fresh_devb --conds native,qswap,flip
  done
  step followup_read $PY tools/c1b_read.py all
  step side_score_medgemma $PY tools/side_score.py medgemma
  step side_score_lens $PY tools/side_score.py lens
  step side_score_medreasoner $PY tools/side_score.py medreasoner
  step side_score_vr $PY tools/side_score.py vr --sources battery,redit
  step side_score_vr_plants $PY tools/side_score.py vr --sources fixedside,inverted
  step side_prob_medgemma $PY tools/side_prob.py medgemma --sources battery
  step side_prob_vr $PY tools/side_prob.py vr --sources battery
  step side_prob_medreasoner $PY tools/side_prob.py medreasoner --sources battery
  step side_prob_medreasoner_redit $PY tools/side_prob.py medreasoner --sources redit
  step side_prob_vr_redit $PY tools/side_prob.py vr --sources redit
  step side_prob_vr_plants $PY tools/side_prob.py vr --sources fixedside,inverted
  step side_read $PY tools/side_read.py
  step side_prob_read $PY tools/side_prob_read.py
fi

if [ "$FROM" -le 4 ]; then
  for m in vr medreasoner; do step meter_$m $PY tools/reasoning_meter.py $m --phase all; done
  step meter_vr_empty $PY tools/reasoning_meter.py vr --phase empty
  step meter_vr_plant $PY tools/reasoning_meter.py vr --phase plant_r1
  step meter_medreasoner_empty $PY tools/reasoning_meter.py medreasoner --phase empty
  step reasoning_read $PY tools/reasoning_read.py
  for m in $MODELS; do step perception_issue_$m $PY tools/perception_issue.py $m; done
  for m in $MODELS; do
    step perception_c1_extract_$m $PY tools/perception_probe.py extract-c1 $m
    step perception_c1_read_$m $PY tools/perception_probe.py read-c1 $m
  done
  step probe_maps $PY tools/repair_probe_maps.py all
  step geometry $PY tools/loc_geometry.py
  for m in medgemma vr medreasoner; do
    step intervene_$m $PY tools/loc_intervene.py $m
    step condition_$m $PY tools/loc_condition.py $m
  done
  step intervene_read $PY tools/loc_intervene.py --read
  step condition_read $PY tools/loc_condition.py --read
  step stage $PY tools/stage_refresh.py
fi

if [ "$FROM" -le 5 ]; then
  for m in vr medreasoner lens medgemma; do step repair_$m $PY tools/repair_run.py $m --arms ra,rs,rd,lw,lp,lz,lv,mb,pz; done
  for m in vr medreasoner lens medgemma; do step planted_cause_$m $PY tools/planted_cause.py $m; done
  for m in medgemma vr medreasoner; do step lf_reread_$m $PY tools/labelfree_reread.py $m; done
  step repair_read $PY tools/repair_read.py
  step labelfree_walk $PY tools/labelfree_walk.py
  step h3_planted $PY tools/h3_planted.py
  for m in $MODELS; do step h5side_$m $PY tools/h5_side_best.py $m; done
  step h5side_read $PY tools/h5_side_best.py --read
  step h3_planted_read $PY tools/h3_planted.py --read
  step diag_baselines $PY tools/diag_baselines.py
fi

if [ "$FROM" -le 6 ]; then
  for m in vr medreasoner; do step h3nat_$m $PY tools/h3_natural.py $m; done
  step h3nat_read $PY tools/h3_natural.py --read
  for m in $MODELS; do step h5_$m $PY tools/h5_run.py $m --lz fixed; done
  step h5_read $PY tools/h5_run.py --read
  for m in $MODELS; do step loop_matched_$m $PY tools/loop_run.py $m --policies matched --lz fixed; done
  step loop_read $PY tools/loop_read.py
  step h3_planted_lw $PY tools/h3_planted.py --arms lw
  step h3_routing_run $PY tools/h3_routing.py --run
  step h3_routing_read $PY tools/h3_routing.py --read
fi
echo "development and design split done"
