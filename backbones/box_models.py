"""Native inference of the three box models: VisionReasoner-7B, MedReasoner-Soft-7B and MedGemma-4B.

Each class loads one model with its mask decoder and maps an RGB image to the model's text, its box (and points) and
the decoded mask, with the prompt and the decoding settings of the model's published inference code. Load one model
per process. The VisionReasoner repository is found through the environment variable VISIONREASONER_DIR (default
~/VisionReasoner); MedReasoner, MedGemma and MedSAM2 are read from the local Hugging Face cache at the revisions
pinned in REV.
"""
import ast
import json
import os
import pathlib
import re
import sys

import numpy as np
import torch

HOME = pathlib.Path.home()
VR = pathlib.Path(os.environ.get("VISIONREASONER_DIR", HOME / "VisionReasoner"))
sys.path.insert(0, str(VR))
from vision_reasoner.models.device_utils import DEVICE, ATTN_IMPL, DTYPE  # noqa: E402

QUERY = "the abnormal region"
REV = {"medreasoner": ("zzzyzh/MedReasoner-Soft-7B", "14c68998667e0336643bfbca8a15f9bbbdb81423"),
       "medgemma": ("google/medgemma-4b-it", "290cda5eeccbee130f987c4ad74a59ae6f196408"),
       "medsam2": ("wanglab/MedSAM2", "e4a6f35edd7e091619cbc0750f462f1574e23955")}

# MedReasoner, Figure 10 of arXiv:2508.08177v3, verbatim; lines joined by single spaces.
# Filled with str.replace, not str.format: the example answer contains literal braces.
MEDREASONER_PROMPT = " ".join([
    "This is a medical image localization task. Modalities include X-ray, CT, MRI, ultrasound, endoscopy, fundus, pathology, dermoscopy, and mammography.",
    "The question provides only implicit cues about the target region. Begin by inferring its likely focus as a clinician would.",
    "Your goal is to use rigorous visual reasoning to identify the anatomical or pathological region implied by the question and precisely locate it in the image.",
    "Think step by step to answer the question and accurately ground the target in the image.",
    "Question: {question} ",
    "Step-by-step guidelines:",
    "1. Interpreting the vague question: The question may not explicitly describe the target. Start by hypothesizing its implied intent using prior clinical knowledge and general context.",
    "2. Gathering visual evidence: Systematically inspect the image and extract relevant visual features—such as shape, edge definition, brightness or density, symmetry, texture, and structural heterogeneity—to validate or revise your initial hypothesis.",
    "3. Inferring the most likely target region: Integrate your clinical hypothesis with visual observations. Narrow down to a single region that best matches the implied intent of the question, guided by the most salient visual cues.",
    "4. Delivering precise localization: Express your conclusion by providing only spatial location details (bounding box and points). Omit diagnosis or classification.",
    "5. Resolving inconsistencies: If earlier reasoning conflicts with visible evidence, revise your interpretation and prioritize the observed visual data.",
    "Output Formats:",
    "Your response must adhere to a strict format, containing exactly one <think> block followed immediately by one <answer> block:",
    "- <think>...</think>: Use clinical reasoning to precisely explain how the observed visual features and relevant medical context were integrated to determine the target region in the image.",
    "- <answer>...</answer>: This section must contain a JSON object with the following keys and values:",
    "    \"bbox\": the tightest bounding box enclosing the target region.",
    "    \"points_1\": a primary key point within the bbox, on the target region.",
    "    \"points_2\": a second, distinct key point within the target region.",
    "Response Rules:",
    "- The entire output must be a single continuous string, containing precisely one <think> block and one <answer> block, with no additional text or formatting.",
    "- The <think> section must exclusively reflect confident clinical reasoning focused on precise localization, without any hedging, ambiguity, or expressions of uncertainty.",
    "- The <answer> block must not be empty. You must always output a valid bounding box and two key points.",
    "- The bounding box must be the tightest possible rectangle that completely encloses the target region, excluding any background pixels.",
    "- The two key points must have distinct coordinates, lie strictly within the target region, and correspond to different salient visual cues.",
    "Example Output:",
    "<think> thinking process here </think>",
    "<answer>{'bbox': [xmin, ymin, xmax, ymax], 'points_1': [x1, y1], 'points_2': [x2, y2]}</answer>",
])

MEDGEMMA_PROMPT = ("Locate {question} in this medical image. Respond with only a JSON object of the form "
                   '{{"bbox": [x_min, y_min, x_max, y_max]}}, with coordinates normalised to the range 0 to 1 '
                   "relative to the image width and height.")


def dice(p, g):
    s = p.sum() + g.sum()
    return None if s == 0 else float(2 * (p & g).sum() / s)


def snapshot(key):
    from huggingface_hub import snapshot_download
    repo, rev = REV[key]
    return snapshot_download(repo, revision=rev, local_files_only=True)


# ------------------------------------------------------------------ coordinate handling
def to_pixels(vals, w, h, resized_wh=None):
    """Return (pixel coords in the original image, convention used)."""
    v = np.asarray(vals, dtype=float)
    if v.size and np.all((v >= 0) & (v <= 1.0)):
        conv = "normalised[0,1]"
        scale = np.array([w, h] * (v.size // 2))
    elif resized_wh is not None:
        conv = "pixels-of-resized-input"
        rw, rh = resized_wh
        scale = np.array([w / rw, h / rh] * (v.size // 2))
    else:
        conv = "pixels-of-original"
        scale = np.ones(v.size)
    return (v * scale).tolist(), conv


def clip_box(b, w, h):
    x1, y1, x2, y2 = b
    x1, x2 = sorted((min(max(x1, 0), w - 1), min(max(x2, 0), w - 1)))
    y1, y2 = sorted((min(max(y1, 0), h - 1), min(max(y2, 0), h - 1)))
    return [x1, y1, x2, y2]


# ------------------------------------------------------------------ decoders
def sam2_large():
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large", device=DEVICE)


def medsam2():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    ov = ["++model.image_size=512",
          "++model.memory_attention.layer.self_attention.feat_sizes=[32,32]",
          "++model.memory_attention.layer.cross_attention.feat_sizes=[32,32]"]
    ckpt = pathlib.Path(snapshot("medsam2")) / "MedSAM2_latest.pt"
    m = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(ckpt), device=DEVICE, hydra_overrides_extra=ov)
    pred = SAM2ImagePredictor(m)
    # Stock SAM2ImagePredictor hard-codes feature sizes for 1024-px input. MedSAM2 runs at 512,
    # so apply the rule from bowang-lab/MedSAM2 @332f30d4 sam2/sam2_image_predictor.py L62-63.
    hires = m.image_size // 4
    pred._bb_feat_sizes = [[hires // (2 ** k)] * 2 for k in range(3)]
    return pred


def decode(pred, rgb, box, points=None):
    pred.set_image(rgb)
    kw = {"box": np.asarray(box, dtype=np.float32)[None], "multimask_output": False}
    if points:
        kw["point_coords"] = np.asarray(points, dtype=np.float32)
        kw["point_labels"] = np.ones(len(points), dtype=np.int32)
    masks, _, _ = pred.predict(**kw)
    return np.asarray(masks[0]) > 0


# ------------------------------------------------------------------ models
class VisionReasoner:
    name = "VisionReasoner-7B"

    def __init__(self):
        from vision_reasoner.models.vision_reasoner_model import VisionReasonerModel
        self.m = VisionReasonerModel(reasoning_model_path=str(VR / "pretrained_models/VisionReasoner-7B"),
                                     task_router_model_path=str(VR / "pretrained_models/TaskRouter-1.5B"),
                                     segmentation_model_path="facebook/sam2-hiera-large")

    def __call__(self, img):
        r = self.m.segment_objects(img, QUERY)
        mk = np.array(r.get("masks"), dtype=bool)
        if mk.ndim == 3:
            mk = mk.any(0)
        return {"text": r.get("thinking", "") or "", "boxes": r.get("bboxes", []) or [],
                "mask": mk if mk.size else None, "convention": "VisionReasoner native"}


class MedReasoner:
    name = "MedReasoner-Soft-7B"

    def __init__(self):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        path = snapshot("medreasoner")
        self.proc = AutoProcessor.from_pretrained(path)
        self.m = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, dtype=DTYPE, attn_implementation=ATTN_IMPL).to(DEVICE).eval()
        self.dec = medsam2()

    def __call__(self, img):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                              {"type": "text", "text": MEDREASONER_PROMPT.replace("{question}", QUERY)}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = self.m.generate(**inp, max_new_tokens=1024, do_sample=False, repetition_penalty=1.05)
        txt = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        _, gh, gw = inp["image_grid_thw"][0].tolist()
        resized = (gw * 14, gh * 14)
        m = re.search(r"<answer>(.*?)</answer>", txt, flags=re.S)
        if not m:
            return {"text": txt, "boxes": [], "mask": None, "convention": "no <answer> block"}
        raw = m.group(1).strip()
        try:
            ans = ast.literal_eval(raw)
        except Exception:                               # noqa: BLE001
            ans = json.loads(raw)
        w, h = img.size
        box, conv = to_pixels(ans["bbox"], w, h, resized)
        p1, _ = to_pixels(ans["points_1"], w, h, resized)
        p2, _ = to_pixels(ans["points_2"], w, h, resized)
        box = clip_box(box, w, h)
        mask = decode(self.dec, np.asarray(img), box, [p1, p2])
        return {"text": txt, "boxes": [box], "points": [p1, p2], "mask": mask, "convention": conv,
                "raw_answer": raw, "resized_input_wh": resized}


class MedGemma:
    name = "MedGemma-4B"

    def __init__(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        path = snapshot("medgemma")
        self.proc = AutoProcessor.from_pretrained(path)
        self.m = AutoModelForImageTextToText.from_pretrained(
            path, dtype=DTYPE, attn_implementation=ATTN_IMPL).to(DEVICE).eval()
        self.dec = sam2_large()

    def __call__(self, img):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                              {"type": "text", "text": MEDGEMMA_PROMPT.format(question=QUERY)}]}]
        inp = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = self.m.generate(**inp, max_new_tokens=256, do_sample=False)
        txt = self.proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        nums = re.search(r"\[\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*\]", txt)
        if not nums:
            return {"text": txt, "boxes": [], "mask": None, "convention": "no box found"}
        w, h = img.size
        box, conv = to_pixels([float(x) for x in nums.groups()], w, h, None)
        box = clip_box(box, w, h)
        return {"text": txt, "boxes": [box], "mask": decode(self.dec, np.asarray(img), box),
                "convention": conv}


MODELS = {"vr": VisionReasoner, "medreasoner": MedReasoner, "medgemma": MedGemma}




