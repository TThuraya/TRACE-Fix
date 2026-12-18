# Code map

Every script in `tools/` starts with a docstring that states what it reads, what it writes and how to call it. This
page groups them by the part of the method they belong to. `docs/PIPELINE.md` gives the order in which they run.

## Data and cohorts

| file | what it does |
|---|---|
| `tools/convert_totalseg.py` | converts the TotalSegmentator v3.0.0 archive to two files per scan (CT and one label map) |
| `tools/totalseg_cohort.py` | indexes the non-test scans, splits them into the design and validation splits, draws the first survey cohort |
| `tools/cohort_b.py` | draws the survey cohort of eight large targets |
| `tools/cohort_c1.py` | draws the evaluation cohorts of the design, validation and test splits |
| `tools/cohort_sheet.py` | contact sheet of a cohort with the reference outlines, to check rendering and orientation |
| `tools/split_guard.py` | refuses any cohort that mixes test scans with others |
| `tracefix/data/totalseg.py` | reads a scan and presents a slice to each model as a reasoning segmentation case |

## Development surveys

| file | what it does |
|---|---|
| `tools/survey.py` | runs a model on a cohort, once as it is and once with each stage replaced by an oracle |
| `tools/survey_identity.py` | names what each mask landed on: the target, its twin, another structure or unlabelled tissue |
| `tools/survey_claims.py` | reads which side of the image each rationale names |
| `tools/survey_attribution.py` | applies an early, oracle-based stage rule to the survey |
| `tools/presentation_audit.py` | compares ways of presenting the CT slice and fixes each model's presentation |
| `tools/zoom_probe.py` | tests whether small targets fail for lack of resolution or of recognition |
| `tools/mirror_position.py` | describes where wrong masks land relative to the spine |
| `tracefix/oracle.py`, `tracefix/attribution.py` | oracle inputs and the early stage rule |
| `tracefix/records.py`, `tracefix/scoring.py` | the per-case stage record and its scores (Dice, sizes, landing place) |

## Perception check

| file | what it does |
|---|---|
| `backbones/vision_features.py` | frozen vision-tower features on the token grid each language model receives |
| `backbones/linear_probe.py` | the linear probe fitted on those features |
| `tools/perception_probe.py` | builds the probe cohort, extracts features, fits the probes, reads every case (top-3 tokens on the target) |
| `tools/perception_issue.py` | tests a second perception issue (encoded only when enlarged); a negative result, not used |
| `tools/repair_probe_maps.py` | stores each case's probe map for the repairs and checks that use it |

## Reasoning check: the pointing meter

| file | what it does |
|---|---|
| `tracefix/issues/reasoning.py` | the meter: after each sentence of the rationale, the side the box is about to land on; the verdicts |
| `tracefix/issues/claims.py` | finds the image-side claims in a rationale |
| `tools/reasoning_meter.py` | runs the meter on natural failures, on empty rationales and on planted sentences |
| `tools/reasoning_read.py` | gives each failure its verdict and reads the meter's validation checks |
| `tools/rationale_edit.py` | edits the model's own rationale and tests whether the mask follows |

## Localisation check: the side readout

| file | what it does |
|---|---|
| `tools/laterality_battery.py` | runs a model on every case in four conditions (the request, the request naming the twin, the mirrored image, both), and the placebos |
| `tools/laterality_read.py`, `tools/laterality_extra.py` | where each condition's mask lands, and the battery's validation checks |
| `tracefix/issues/sidepref.py`, `tools/side_score.py` | side preference S from the model's own probabilities of drawing the target or its twin |
| `tracefix/issues/sideprob.py`, `tools/side_prob.py` | side preference S of the box models from the probability of the box coordinates |
| `tools/side_read.py`, `tools/side_prob_read.py` | split a wrong side into its causes and set each model's noise level sigma from the placebos |
| `tools/c1b_predictions.py`, `tools/c1b_read.py` | predict the effect of two side repairs and test the predictions on fresh scans; shared helpers |
| `tracefix/issues/mirror.py`, `tracefix/issues/test_mirror.py` | an exploratory position-code mirror and its unit test |

## Localisation check: place, size, request following; mask check

| file | what it does |
|---|---|
| `tools/loc_geometry.py` | wrong place and wrong size, with size limits from each model's correct outputs |
| `tools/loc_condition.py` | whether a model's box follows the request (model level) |
| `tools/loc_intervene.py` | the true box and 27 nearby boxes given to the model's decoder: the mask check |

## The stage walk

| file | what it does |
|---|---|
| `tools/stage_refresh.py` | walks every failure through the checks with reference masks; one stage, one issue, one explanation |
| `tracefix/diagnose.py` | the stage rule and the place and size read as functions |
| `tools/labelfree_reread.py` | re-reads the meter and the side readout with a midline taken from the image alone |
| `tools/labelfree_walk.py` | the stage walk without reference masks, validated against the walk with them |

## Repairs and the loop

| file | what it does |
|---|---|
| `tracefix/repair.py` | shared parts of the repairs and of the checks without reference masks |
| `tools/repair_run.py` | runs every repair on the design-split failures it is meant for |
| `tools/repair_read.py` | chooses one variant for each repair that has two |
| `tools/loop_run.py` | the loop: diagnose, repair, re-run, re-check, at most three rounds; with or without reference masks |
| `tools/loop_read.py` | tests H1, H2 and H4, the per-failure agreement and the cost |
| `tracefix/generic.py` | self-consistency, self-refine and re-run, the generic repairs |
| `tools/generic_run.py` | runs the generic repairs alone, one round (a test runner; the loop runs them as policies) |

## Tests H3 and H5

| file | what it does |
|---|---|
| `tools/h3_natural.py` | H3 on natural failures: repair the reasoning before or after the decision |
| `tools/h3_planted.py` | H3 on planted sentences, where the decisive sentence is known |
| `tools/h3_routing.py` | H3b: does the meter's verdict tell whether to repair the reasoning at all |
| `tools/h5_run.py` | H5: the repair chosen from TRACE-Fix's diagnosis against the one chosen from the output-only rules |
| `tools/h5_side_best.py` | the side repair of the output-only rules, chosen on the design split |

## Planted faults and baselines

| file | what it does |
|---|---|
| `tracefix/faults.py` | fault operators of known stage (perception, reasoning, localisation, mask) |
| `tools/planted.py` | plants the faults into cases the model gets right |
| `tools/planted_score.py` | scores the early stage rule on the plants |
| `tools/planted_cause.py` | runs the inputs of TRACE-Fix's stage rule on the plants |
| `tools/planted_compare.py` | who names the planted stage: TRACE-Fix, the output-only rules, the LLM judges |
| `tools/diag_baselines.py` | the output-only rules against TRACE-Fix's diagnosis |
| `tools/llm_judge.py` | the LLM judge: builds the inputs, runs the API calls within a budget, reads the answers |
| `tools/h5_judge.py` | H5 with the LLM judge as the diagnosis source |

## Models

| file | what it does |
|---|---|
| `backbones/box_models.py` | native inference of VisionReasoner-7B, MedReasoner-Soft-7B and MedGemma-4B |
| `backbones/medreasoner_840.py` | MedReasoner with its input resized to 840 by 840 |
| `backbones/vr_session.py` | VisionReasoner session and the reader of the image side named in a rationale |
| `backbones/lens_model.py`, `backbones/lens_device.py` | LENS-3B: checkpoint, preprocessing, device |
| `tracefix/adapters/` | one stage interface for the four models |
