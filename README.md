# TRACE-Fix: Diagnosing and Repairing the Failing Stage in Reasoning Segmentation

Code for the paper *TRACE-Fix: Diagnosing and Repairing the Failing Stage in Reasoning Segmentation* by Muzammil
Behzad and Thuraya Alzubaidi (King Fahd University of Petroleum and Minerals).

Reasoning segmentation models answer a text request about an image with a mask. They work in stages: a vision
encoder perceives the image, a language model reasons about the request and points to the target with a box, and a
decoder turns the box into a mask. TRACE-Fix checks every stage of a frozen model, names the first stage that
failed and the issue behind it, applies the repair matched to that issue, and re-runs the model until the checks
pass. The models are never trained; the only fitted parts are linear probes on their visual tokens.

## How it works

```
request + CT slice ──► model ──► mask
                         │
                         ▼
 check each stage in order: perception ► reasoning ► localisation ► mask
                         │
                         ▼
 first failing stage ► issue ► one-line explanation ► matched repair
                         │
                         ▼
 re-run the model and check again (at most three rounds)
```

| stage | check | issues it names | matched repairs |
|---|---|---|---|
| perception | a linear probe scores every visual token for lying on the target; the target is readable if one of the three highest-scoring tokens lies on it | not readable | Zoom in |
| reasoning | the pointing meter: after each sentence of the rationale, which side of the image the box is about to land on | a decisive sentence moved the pointer to the twin; the pointer drifted | Edit the sentence; Re-decode |
| localisation | side readout in four conditions (the request, the request naming the twin, the mirrored image, both); geometry of the box | wrong side (four causes), wrong place, wrong size, box does not follow the request | Restate the side; Flip and check; Verify the side; Move the box; Re-fit the box |
| mask | the box is right but the mask is not; 27 nearby boxes are tried | limited by the prompt | Search nearby boxes |

A case is a failure when the Dice score of its mask is below 0.5. TRACE-Fix runs in two modes: with reference masks
(an audit, where the checks may use the reference mask) and without them (every check reads the model alone). The
"twin" of a target is its counterpart across the spine: left and right kidney, left and right upper lobe of the
lung, and liver and spleen.

## Results

On the test split (275 cases on 78 of the 109 official TotalSegmentator test scans, 4 models, 1,100 runs, 740
failures):

| without reference masks | failures resolved | correct outputs broken |
|---|---|---|
| TRACE-Fix | 265 of 740 (35.8 %) | 4 of 360 |
| self-consistency | 39 of 740 | 3 of 360 |
| self-refine | 50 of 740 | 4 of 360 |
| re-run without repair | 60 of 740 | 5 of 360 |

With reference masks, the repair matched to the diagnosed issue resolves 519 of the 740 failures (70.1 %) within
three rounds, against 430 for a repair of a different issue, 78 for self-consistency and 66 for self-refine.

On 365 planted faults of known stage, TRACE-Fix names the planted stage in 296 (81.1 %), the output-only rules in
202 (55.3 %), and the LLM judges gpt-6.3-astra and GPT-4o in 196 (53.7 %) and 170 (46.6 %).

## Repository

```
tracefix/          the library: stage records, diagnosis, repairs, generic repairs, planted faults
  issues/          the checks: side readout (sidepref, sideprob), pointing meter (reasoning), mirror geometry
  adapters/        one stage interface for the four models
  data/            reading the TotalSegmentator volumes and presenting a slice to each model
backbones/         native inference of the four models, vision-tower features and the linear probe
tools/             one script per experiment step (docs/CODE_MAP.md lists them)
scripts/           the run scripts that chain the steps (docs/PIPELINE.md)
cohorts/, splits/  the cases of every cohort and the split of the dataset
third_party/       a small device patch for VisionReasoner and notes on the upstream code
docs/              installation, data, pipeline, code map
```

## Getting started

1. Install the two environments, the model code and the weights: [docs/INSTALL.md](docs/INSTALL.md).
2. Download and convert the dataset: [docs/DATA.md](docs/DATA.md).
3. Run the pipeline ([docs/PIPELINE.md](docs/PIPELINE.md)):

```bash
scripts/development.sh                                        # surveys, and everything chosen on the design split
scripts/evaluate_split.sh totalseg_c1_deva totalseg_c1_deva2  # validation split
scripts/evaluate_split.sh totalseg_c1_test                    # test split
scripts/llm_judge.sh                                          # LLM-judge baseline (needs OPENAI_API_KEY)
```

Every step writes its records under `results/` and skips what it has already written, so a stopped run can be
started again. All results in the paper were produced on one Apple M1 Max with 32 GB of memory, one model at a time;
one evaluation of the test split takes about four days there.

## From the paper to the code

| in the paper | script | output |
|---|---|---|
| perception check | `tools/perception_probe.py`, `backbones/linear_probe.py` | `results/survey/perception_<model>_<cohort>.json` |
| pointing meter | `tracefix/issues/reasoning.py`, `tools/reasoning_meter.py`, `tools/reasoning_read.py` | `results/reasoning/` |
| side readout | `tracefix/issues/sidepref.py`, `tracefix/issues/sideprob.py`, `tools/side_score.py`, `tools/side_prob.py` | `results/laterality/` |
| place, size, request following, mask | `tools/loc_geometry.py`, `tools/loc_condition.py`, `tools/loc_intervene.py` | `results/localisation/` |
| diagnosis with reference masks | `tools/stage_refresh.py` | `results/stage/stage_c1_<cohort>.json` |
| diagnosis without reference masks | `tools/labelfree_walk.py`, `tools/labelfree_reread.py` | `results/repair/labelfree_devb.json` |
| repair library | `tracefix/repair.py`, `tools/repair_run.py`, `tools/repair_read.py` | `results/repair/devb_choices.json` |
| the loop, main results (H1, H2, H4) | `tools/loop_run.py`, `tools/loop_read.py` | `results/loop/read_<cohort>.json` |
| where to repair the reasoning (H3, H3b) | `tools/h3_natural.py`, `tools/h3_planted.py`, `tools/h3_routing.py` | `results/repair/h3nat_*`, `h3_planted_vr*`, `h3route_*` |
| diagnosis source (H5) | `tools/h5_run.py`, `tools/h5_side_best.py`, `tools/diag_baselines.py` | `results/repair/h5_<cohort>.*` |
| generic repairs (loop policies `sc`, `sr`, `rr`) | `tracefix/generic.py`, `tools/loop_run.py` | `results/loop/` |
| planted faults | `tracefix/faults.py`, `tools/planted.py`, `tools/planted_cause.py`, `tools/planted_compare.py` | `results/planted/`, `results/judge/planted_compare.json` |
| LLM judge | `tools/llm_judge.py`, `tools/h5_judge.py` | `results/judge/`, `results/repair/h5judge_*` |

## Names in the code

The code uses short keys; the paper uses descriptive names.

| key | paper name | key | paper name |
|---|---|---|---|
| `dev_b`, `totalseg_c1_devb` | design split, its evaluation cohort | `dev_a`, `totalseg_c1_deva` | validation split, its evaluation cohort |
| `totalseg_c1_test` | test split cohort | `audit` / `product` | with / without reference masks |
| `pz` | Zoom in | `rs` | Edit the sentence |
| `rd` | Re-decode | `ra` | Anchor the convention (a control) |
| `lw` | Restate the side | `lf` | Flip and check |
| `lv` | Verify the side | `lp` | Move the box |
| `lz` | Re-fit the box | `mb` | Search nearby boxes |
| `matched` | repair matched to the diagnosed issue | `mismatched` | repair of a different issue (a control) |
| `sc` | self-consistency | `sr` | self-refine |
| `rr` | re-run without repair | `tracefix` | TRACE-Fix without reference masks |
| `native`, `qswap` | the request; the request naming the twin | `flip`, `flipswap` | the mirrored image; mirrored and naming the twin |
| `qpara`, `shift` | placebos: reworded request; image shifted | `L0` | the box does not follow the request |
| `P1`, `P2` | not encoded; encoded only when enlarged | `M1`, `M2` | limited by the prompt; limited by the decoder |
| `F2`, `F4` | planted perception, reasoning fault | `F5`, `F6` | planted localisation, mask fault |
| `H1` to `H5` | the pre-specified tests of the paper | `vr`, `medreasoner`, `medgemma`, `lens` | VisionReasoner-7B, MedReasoner-7B, MedGemma-4B, LENS-3B |

## Citation

```bibtex
@misc{behzad2026tracefix,
  title  = {{TRACE-Fix}: Diagnosing and Repairing the Failing Stage in Reasoning Segmentation},
  author = {Behzad, Muzammil and Alzubaidi, Thuraya},
  year   = {2026},
  note   = {Code: https://github.com/TThuraya/TRACE-Fix}
}
```

## Acknowledgements

TRACE-Fix runs the published inference code of VisionReasoner, LENS, MedReasoner and MedGemma, with SAM 2 and
MedSAM2 as decoders, on the TotalSegmentator dataset. See [third_party/README.md](third_party/README.md) for the
versions used and their licences.
