# Installation

TRACE-Fix runs four published models through their own inference code and never trains or changes them. It needs
two Python environments, because LENS requires an older `transformers` than the other three models:

| environment | Python | used for |
|---|---|---|
| main | 3.12 | VisionReasoner-7B, MedReasoner-Soft-7B, MedGemma-4B, every check, repair and analysis |
| LENS | 3.11 | LENS-3B only |

The scripts are started with the main environment. When a script is given the model `lens`, it re-executes itself
with the interpreter named by the environment variable `LENS_PYTHON`.

All results in the paper were produced on one Apple M1 Max with 32 GB of memory (PyTorch on MPS), one model at a
time. The code also runs on CUDA (with `flash_attention_2`) or on the CPU; `backbones/lens_device.py` and the
VisionReasoner patch choose the device.

## 1. Code of the models

```bash
# VisionReasoner, at the commit used in the paper, with the device patch (see third_party/README.md)
git clone https://github.com/JIA-Lab-research/VisionReasoner.git ~/VisionReasoner
cd ~/VisionReasoner
git checkout c013132276d85a3a3a4f03a6cd78d3e901e0128d
git apply /path/to/TRACE-Fix/third_party/visionreasoner_device.patch

# LENS, at the commit used in the paper, unchanged
git clone https://github.com/hustvl/LENS.git ~/LENS
cd ~/LENS
git checkout 28cf510939331d381e8dce5a41e234a6161b30ec
```

Other locations are possible: set `VISIONREASONER_DIR` and `LENS_DIR`.

## 2. Environments

```bash
# main environment
conda create -n tracefix python=3.12
conda activate tracefix
pip install -r requirements.txt

# LENS environment: follow the installation steps of the LENS repository, then
conda create -n lens python=3.11
conda activate lens
pip install -r requirements-lens.txt
export LENS_PYTHON=$(which python)      # the scripts use this interpreter for LENS
```

On a CUDA machine, also install `flash-attn` in both environments.

## 3. Model weights

| model | weights | revision used | where the code looks |
|---|---|---|---|
| VisionReasoner-7B | `Ricky06662/VisionReasoner-7B` | `d27f35b206b877ffacb6d0ae63c920bbd0d4a7c3` | `$VISIONREASONER_DIR/pretrained_models/VisionReasoner-7B` |
| SAM 2 (decoder of VisionReasoner and MedGemma) | `facebook/sam2-hiera-large` | `e6a8e8809b8f1bfa2238b6d080f3d05cc76bd251` | Hugging Face cache |
| MedReasoner-Soft-7B | `zzzyzh/MedReasoner-Soft-7B` | `14c68998667e0336643bfbca8a15f9bbbdb81423` | Hugging Face cache |
| MedSAM2 (decoder of MedReasoner) | `wanglab/MedSAM2`, file `MedSAM2_latest.pt` | `e4a6f35edd7e091619cbc0750f462f1574e23955` | Hugging Face cache |
| MedGemma-4B | `google/medgemma-4b-it` (gated: accept the terms on its model page) | `290cda5eeccbee130f987c4ad74a59ae6f196408` | Hugging Face cache |
| LENS-3B | `OuyBin/LENS_ReasonSeg_FT` | `c87e031fa5e03b62b08e26b5b2bf6e0d0b717ead` | `$LENS_DIR/pretrained/qwen2p5_reasonseg_ft` |
| SAM 2 checkpoint of LENS | `sam2_hiera_large.pt` | as in the LENS instructions | `$LENS_DIR/pretrained/sam2_hiera_large.pt` |

```bash
cd ~/VisionReasoner && mkdir -p pretrained_models
huggingface-cli download Ricky06662/VisionReasoner-7B --revision d27f35b206b877ffacb6d0ae63c920bbd0d4a7c3 \
    --local-dir pretrained_models/VisionReasoner-7B
huggingface-cli download facebook/sam2-hiera-large --revision e6a8e8809b8f1bfa2238b6d080f3d05cc76bd251
huggingface-cli download zzzyzh/MedReasoner-Soft-7B --revision 14c68998667e0336643bfbca8a15f9bbbdb81423
huggingface-cli download wanglab/MedSAM2 MedSAM2_latest.pt --revision e4a6f35edd7e091619cbc0750f462f1574e23955
huggingface-cli download google/medgemma-4b-it --revision 290cda5eeccbee130f987c4ad74a59ae6f196408
cd ~/LENS && mkdir -p pretrained
huggingface-cli download OuyBin/LENS_ReasonSeg_FT --revision c87e031fa5e03b62b08e26b5b2bf6e0d0b717ead \
    --local-dir pretrained/qwen2p5_reasonseg_ft
wget -O pretrained/sam2_hiera_large.pt \
    "https://huggingface.co/facebook/sam2-hiera-large/resolve/main/sam2_hiera_large.pt"
```

MedReasoner, MedGemma and MedSAM2 are loaded from the local cache at the pinned revisions only
(`local_files_only=True`), so they must be downloaded first. The task router of VisionReasoner is not needed: the
patch builds it only on first use, and TRACE-Fix never uses it.

## 4. Environment variables

| variable | default | meaning |
|---|---|---|
| `TOTALSEG_DIR` | `data/totalseg_v300_compact` | the dataset in compact form (docs/DATA.md) |
| `VISIONREASONER_DIR` | `~/VisionReasoner` | the patched VisionReasoner clone |
| `LENS_DIR` | `~/LENS` | the LENS clone |
| `LENS_PYTHON` | `/opt/anaconda3/envs/lens/bin/python` | the interpreter of the LENS environment |
| `PYTHON` | `python` | the interpreter of the main environment, used by `scripts/*.sh` |
| `OPENAI_API_KEY` | none | only for the LLM-judge baseline (`tools/llm_judge.py`) |

## 5. Check the installation

```bash
python tracefix/issues/test_mirror.py                                            # unit test, CPU, seconds
python tools/laterality_battery.py medgemma --cohort totalseg_c1_devb --limit 3 --conds native,qswap
```

The second command runs MedGemma on three design-split cases and writes
`results/laterality/medgemma_totalseg_c1_devb.jsonl`; it needs the dataset (docs/DATA.md).
