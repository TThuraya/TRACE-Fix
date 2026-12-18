# Pipeline

Four run scripts chain the steps of the paper. Each step is one call of a script in `tools/`; its output goes to
`logs/<step>.log` and its records to `results/`. Every experiment script skips the records it has already written,
so a stopped run is resumed by starting the same script again. GPU steps load one model at a time; scripts given the
model `lens` re-execute themselves in the LENS environment (`LENS_PYTHON`).

| script | what it does | time on one Apple M1 Max |
|---|---|---|
| `scripts/development.sh [part]` | development surveys, and everything fitted, measured or chosen on the design split | several days |
| `scripts/evaluate_split.sh <cohort> [<hosts>]` | the full evaluation of the validation or the test split | about 3 days (validation), 4 days (test) |
| `scripts/llm_judge.sh [budget]` | the LLM-judge baseline on the design and validation splits | hours, plus API time |
| `scripts/build_cohorts.sh` | rebuilds the cohort files (included in the repository) | minutes, CPU |

## 1. Development and design split (`scripts/development.sh`)

The script has six parts; `scripts/development.sh 4` starts at part 4.

**Part 1: development surveys.** `tools/survey.py` runs every model on the first development cohort, once
unchanged and once with one stage replaced by an oracle (the true box, an oracle rationale), which shows where the
failures arise. `survey_identity.py` records what each mask landed on, `survey_claims.py` which image side each
rationale names, and `survey_attribution.py` applies an early, oracle-based stage rule. `presentation_audit.py`
compares ways of presenting the CT slice to each model (window and geometry); the setting chosen for each model is
fixed in `tracefix/data/totalseg.py` (`PRESENTATION`). `zoom_probe.py` measures how success depends on the size of
the target. The second survey (`totalseg_b`, eight large targets) and `mirror_position.py` describe where the masks
land relative to the spine. This part is descriptive; the surveys use validation-split scans that the validation
cohort later excludes.

**Part 2: perception probes and planted faults.** `perception_probe.py extract` and `read` take each model's frozen
vision-tower features on the token grid its language model receives and fit one linear probe per structure on the
probe cohort (593 design-split slices, 114 held out). On correct host cases, `planted.py` plants faults of known stage:
the target's visual tokens overwritten (perception), a rationale that names the wrong side given to the model
(reasoning), the box mirrored or enlarged before the decoder (localisation), the decoder's input degraded (mask); `planted.py sigma` chooses the strength of the mask fault per model.
`planted_score.py` scores the early stage rule on these plants.

**Part 3: side battery and side readouts.** `laterality_battery.py` runs every model on every case of the design
cohort in the conditions `native` (the request), `qswap` (the request names the twin), `flip` (the mirrored image)
and `flipswap` (both), with a second run of the `native` condition on the first 20 cases to check repeatability, two
planted side faults (`--plant fixedside`,
`--plant inverted`), the placebo conditions `qpara` (a reworded request) and `shift` (the image shifted by two rows),
edits of the model's own rationale (`rationale_edit.py`), and a fresh cohort that tests predictions made from the
battery (`c1b_predictions.py`, read by `c1b_read.py`). `side_score.py` (all models) and `side_prob.py` (box models,
from the next-token probabilities of the box coordinates) compute the side preference S in each condition;
`side_read.py` and `side_prob_read.py` decompose a wrong side into its four causes and set the noise level sigma
of each model from the placebos.

**Part 4: the other checks and the stage walk.** `reasoning_meter.py` runs the pointing meter (the side preference
after every sentence of the rationale) on natural failures, on empty rationales and on planted rationale sentences
(`--phase all`, `empty`, `plant_r1`); `reasoning_read.py` gives each failure its verdict (side correct, caused by
sentence k*, decided before the reasoning, drifted). `perception_issue.py` separates "not encoded" from "encoded only
when enlarged". `perception_probe.py extract-c1` and `read-c1` read the perception check on every case;
`repair_probe_maps.py` stores the probe maps that several repairs use. `loc_geometry.py` sets the size limits from
each model's successes, `loc_condition.py` tests whether the box follows the request, and `loc_intervene.py` replaces
the box by the true box and searches 27 nearby boxes (the mask check). `stage_refresh.py` then walks every failure
through the stages in order and assigns one stage, one issue and a one-line explanation.

**Part 5: repairs and the label-free checks.** `repair_run.py` runs every repair on the design-split failures it is
meant for; `repair_read.py` fixes one variant for each repair that has two (`results/repair/devb_choices.json`).
`planted_cause.py` applies the stage walk to the planted faults, running the inputs it needs (such as the pointing
meter on the faulted output). `labelfree_reread.py` repeats the side readout and the
pointing meter with a midline taken from the image alone, and `labelfree_walk.py` validates every check without
reference masks against the one with reference masks; a check is used only if its sensitivity and precision both
reach 0.75 (`results/repair/labelfree_devb.json`). `h5_side_best.py` and `diag_baselines.py` prepare the diagnosis
baselines of test H5 (the output-only rules), and `h3_planted.py` runs the planted half of test H3.

**Part 6: preview of the tests.** The tests of the paper run once on the design split as a preview
(`h3_natural.py`, `h5_run.py`, `loop_run.py --policies matched`, `h3_routing.py`). Nothing later reads these results.

### What the evaluation reads from the design split

| file | written by | content |
|---|---|---|
| `results/localisation/geometry_c1.json` | `loc_geometry.py` | size limits of every model |
| `results/localisation/condition_c1.json` | `loc_condition.py --read` | whether each model's box follows the request (L0) |
| `results/stage/stage_c1.json` | `stage_refresh.py` | the stage walk of the design cohort |
| `results/repair/devb_choices.json` | `repair_read.py` | the chosen variant of each repair |
| `results/repair/sizes_<model>.json` | `repair_run.py` | each model's usual box size per structure |
| `results/repair/labelfree_devb.json` | `labelfree_walk.py` | the checks used without reference masks |
| `results/repair/h5side_devb.json` | `h5_side_best.py --read` | the side repair of the output-only baseline |
| `results/stage/baselines_devb.json` | `diag_baselines.py` | the output-only rules on the design split |
| `features/<model>/` | `perception_probe.py` | stored features; the probes are refitted from them on every read |

The noise level sigma of the side readout is written into `tools/loop_run.py` and `tools/labelfree_reread.py` as
fixed per-model constants.

## 2. Validation and test splits (`scripts/evaluate_split.sh`)

```bash
scripts/evaluate_split.sh totalseg_c1_deva totalseg_c1_deva2   # validation split
scripts/evaluate_split.sh totalseg_c1_test                     # test split, run once
```

**Part 1: side battery.** Every model on every case in the four conditions. On the validation split, VisionReasoner
also runs on the extra host cohort for the planted rationale sentences.

**Part 2: checks and stage walk.** The same reads as on the design split, with every threshold, probe and repair
variant taken from the design split, then `stage_refresh.py --cohort <cohort>`. A short check confirms that every
failure has a stage, an issue and a matched repair. Then the label-free re-reads and the planted rationale sentences.

**Part 3: the loop and the tests.**

| step | script | test |
|---|---|---|
| the loop with reference masks, five policies (`matched`, `mismatched`, `sc`, `sr`, `rr`) | `loop_run.py --lz extent` | H1, H4, per-failure agreement |
| editing the decisive sentence vs anchoring the convention, natural failures | `h3_natural.py` | H3 |
| planted rationale sentences, and routing between Edit the sentence and Restate the side | `h3_planted.py`, `h3_routing.py` | H3, H3b |
| repair chosen from TRACE-Fix's diagnosis vs from the output-only rules | `h5_run.py` | H5 |
| the loop without reference masks (`tracefix`, `sc`, `sr`, `rr`) | `loop_run.py --mode product` | H2 |
| read-outs | `loop_read.py`, `h3_natural.py --read`, `h3_planted.py --read`, `h3_routing.py --read`, `h5_run.py --read` | |

The main results of the paper are in `results/loop/read_<cohort>.json` and `results/stage/stage_c1_<cohort>.json`.

## 3. LLM judge (`scripts/llm_judge.sh`)

`llm_judge.py` shows a multimodal LLM what a user sees: the slice as the model received it, the request, the
model's mask and box drawn on the image and its rationale with numbered sentences. The judge names the failing stage
and the issue from TRACE-Fix's list, the decisive sentence when it blames the reasoning, and a confidence. The
variant `labelled` adds the reference outline and states that the output failed; `labelfree` does not. The judge
sees failures of the design and validation splits (`natural:<cohort>`) and the planted faults (`planted`, and
`planted:f5box`, where the box faults are drawn with the box the decoder received). The test split is never sent.
`h5_judge.py` runs test H5 with the judge as the diagnosis source, and `planted_compare.py` compares who names the
planted stage: TRACE-Fix, the output-only rules and the two judges.

The API key is read from `OPENAI_API_KEY` and never written anywhere. Every call is logged with its token use, and a
run stops before the logged spend of all judge runs would pass the budget.
