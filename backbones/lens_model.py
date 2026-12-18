"""LENS-3B: imports, checkpoint and preprocessing. Runs in the LENS environment.

Preprocessing and prompt follow the inference code of the LENS repository, which is found through the environment
variable LENS_DIR (default ~/LENS). The model itself is loaded by `tracefix/adapters/lens.py`.
"""
import os
import pathlib
import sys

import numpy as np
import torch
from torchvision.transforms.functional import resize as resize_api

HOME = pathlib.Path.home()
LENS = pathlib.Path(os.environ.get("LENS_DIR", HOME / "LENS"))
sys.path.insert(0, str(LENS))
from lens_device import DEVICE, ATTN_IMPL, DTYPE                                   # noqa: E402
from transformers import AutoProcessor                                            # noqa: E402
from qwen_vl_utils import smart_resize                                            # noqa: E402
from src.open_r1.trainer.samr1 import SAMR1ForConditionalGeneration_qwen2p5       # noqa: E402
from src.open_r1.constants import system_prompt_registry, question_template_registry  # noqa: E402
from src.open_r1.utils import parse_float_sequence_within                         # noqa: E402

QUERY = "the abnormal region"
CKPT = "pretrained/qwen2p5_reasonseg_ft"          # relative to LENS_DIR
PM = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
PS = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)


def preprocess(img):
    w, h = img.size
    rh, rw = smart_resize(h, w, 28, max_pixels=1000000)
    llm_image = img.resize((rw, rh))
    sam = resize_api(img, (1024, 1024))
    sam = torch.from_numpy(np.array(sam)).permute(2, 0, 1).contiguous()
    sam = (sam - PM) / PS
    msg = [{"role": "system", "content": system_prompt_registry["default"]},
           {"role": "user", "content": [{"type": "image"},
                                        {"type": "text", "text": question_template_registry["pr1_grounding"].format(question=QUERY)}]}]
    return {"image": llm_image, "message": msg, "sam_image": sam, "ori_hw": (h, w)}






