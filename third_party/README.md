# Third-party code

TRACE-Fix does not train or modify any model. It runs four published models through their own inference code.
Two of them are used from a clone of their repository; the other two are loaded with `transformers`.

| Model | Code | Commit used | Licence of the code |
|---|---|---|---|
| VisionReasoner-7B | https://github.com/JIA-Lab-research/VisionReasoner | `c013132276d85a3a3a4f03a6cd78d3e901e0128d` | Apache-2.0 |
| LENS-3B | https://github.com/hustvl/LENS | `28cf510939331d381e8dce5a41e234a6161b30ec` | Apache-2.0 |

## `visionreasoner_device.patch` (required)

A small patch to the VisionReasoner repository. It is required on every platform, because
`backbones/box_models.py` imports `vision_reasoner.models.device_utils`, the file the patch adds.

What it changes:

- adds `vision_reasoner/models/device_utils.py`, which selects the device, the attention implementation and the
  dtype: CUDA with `flash_attention_2` and bfloat16 (the settings of the original code), Apple Silicon (MPS) with
  `sdpa` and bfloat16, or CPU with `sdpa` and float32;
- loads the language model, the SAM 2 predictor and the optional depth and pose models on that device instead of
  a hard-coded `"cuda"`. With several GPUs the original code spreads the model with `device_map="auto"`; the
  patched code places it on the default device;
- builds the task router on first use instead of at start-up. The router is only needed for automatic task
  detection, which TRACE-Fix does not use, so its memory is never allocated.

The patch does not change prompts, generation settings, box parsing or mask decoding.

```bash
git clone https://github.com/JIA-Lab-research/VisionReasoner.git
cd VisionReasoner
git checkout c013132276d85a3a3a4f03a6cd78d3e901e0128d
git apply /path/to/TRACE-Fix/third_party/visionreasoner_device.patch
```

The patch is a modification of VisionReasoner and is distributed under the licence of that project
(Apache-2.0, see `LICENSE-VisionReasoner.txt`).

## LENS (no patch)

The LENS repository is used unchanged. `backbones/lens_device.py` selects the device for LENS in the same way,
and `backbones/lens_model.py` reproduces the image preprocessing and the prompt of the LENS inference code.

## Other code this repository builds on

- SAM 2 (`sam2` package) decodes the boxes of VisionReasoner and MedGemma.
- MedSAM2 (https://github.com/bowang-lab/MedSAM2) decodes the boxes of MedReasoner. `backbones/box_models.py`
  sets the feature sizes of the SAM 2 predictor for the 512 pixel input of MedSAM2 by the rule of that repository.
- The prompt of MedReasoner in `backbones/box_models.py` is the published prompt of the MedReasoner paper
  (arXiv:2508.08177).
