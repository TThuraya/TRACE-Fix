"""LENS-3B under the stage interface (segmentation-token family). Runs in the `lens` environment.

The action is the language model's query embedding handed to LENS's SAM decoder as a text prompt.
  native          LENS's own preprocessing, prompt and generation (`backbones/lens_model.py`)
  with_rationale  generation continues from a given prefix; the mask comes from the full sequence
  with_action     LOCALISATION SWAP inside LENS's own decoder: the oracle box replaces the query
                  embedding as the SAM prompt; image encoder and mask decoder unchanged
Text paths take `query` (default: "the abnormal region"; see tracefix.adapters._query).
"""
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backbones"))
import lens_model as NL                                                       # noqa: E402  (sets LENS paths)
from lens_model import DEVICE, DTYPE                                          # noqa: E402
from tracefix.adapters._query import using                                     # noqa: E402


class LENSStages:
    name, family = "LENS-3B", "segmentation-token"

    def __init__(self):
        self.model = NL.SAMR1ForConditionalGeneration_qwen2p5.from_pretrained(
            str(NL.LENS / NL.CKPT), torch_dtype=DTYPE, attn_implementation=NL.ATTN_IMPL,
            ignore_mismatched_sizes=True).to(DEVICE).eval()
        self.proc = NL.AutoProcessor.from_pretrained(str(NL.LENS / NL.CKPT))

    @torch.no_grad()
    def _run(self, img, prefix="", query=None):
        with using(NL, query):
            d = NL.preprocess(img)
        text = self.proc.apply_chat_template(d["message"], tokenize=False, add_generation_prompt=True) + prefix
        inputs = self.proc(text=[text], images=[d["image"]], padding=True, return_tensors="pt").to(device=DEVICE, dtype=DTYPE)
        plen = inputs["input_ids"].shape[1]
        o = self.model.generate(max_new_tokens=256, use_cache=True, do_sample=False, **inputs)
        gen = self.proc.tokenizer.decode(o[0, plen:], skip_special_tokens=True)
        am = torch.ones_like(o, dtype=torch.int64); am[torch.where(o == self.proc.tokenizer.pad_token_id)] = 0
        inputs.update({"input_ids": o, "attention_mask": am,
                       "sam_images": d["sam_image"].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)})
        _, low = self.model(output_hidden_states=True, use_learnable_query=True, **inputs)
        mk = self.model.postprocess_masks(low[0], orig_hw=d["ori_hw"])[0].float().cpu().numpy() > 0
        return prefix + gen, (mk.any(0) if mk.ndim == 3 else mk)

    def native(self, img, query=None):
        txt, mk = self._run(img, query=query)
        return self._pack(txt, mk)

    def with_rationale(self, img, rationale=None, prefix=None, query=None):
        txt, mk = self._run(img, prefix if prefix is not None else f"<think> {rationale} </think>\n", query)
        return self._pack(txt, mk)

    @torch.no_grad()
    def with_action(self, img, box):
        """Oracle box (inclusive pixel coordinates of `img`) through LENS's own prompt encoder and decoder."""
        m = self.model
        d = NL.preprocess(img)
        h, w = d["ori_hw"]
        si = d["sam_image"].unsqueeze(0).to(device=DEVICE, dtype=DTYPE)
        bo = m.sam.forward_image(si)
        _, emb, _, _ = m.sam._prepare_backbone_features(bo)
        emb = [e.to(DTYPE) for e in emb]
        if m.sam.directly_add_no_mem_embed:
            emb[-1] = emb[-1] + m.sam.no_mem_embed
        feats = [f.permute(1, 2, 0).view(1, -1, *fs) for f, fs in zip(emb[::-1], m._bb_feat_sizes[::-1])][::-1]
        x1, y1, x2, y2 = box
        b = torch.tensor([[x1 * 1024 / w, y1 * 1024 / h, (x2 + 1) * 1024 / w, (y2 + 1) * 1024 / h]], device=DEVICE, dtype=torch.float32)
        sp, de = m.sam.sam_prompt_encoder(points=None, boxes=b, masks=None, text_embeds=None)
        low, _, _, _ = m.sam.sam_mask_decoder(image_embeddings=feats[-1], image_pe=m.sam.sam_prompt_encoder.get_dense_pe(),
                                              sparse_prompt_embeddings=sp.to(DTYPE), dense_prompt_embeddings=de.to(DTYPE),
                                              multimask_output=False, repeat_image=True, high_res_features=feats[:-1])
        mk = m.postprocess_masks(low, orig_hw=(h, w))[0].float().cpu().numpy() > 0
        return self._pack(None, mk.any(0) if mk.ndim == 3 else mk)

    def _pack(self, txt, mk):
        return {"reasoning": {"text": txt, "full": txt}, "localisation": {"type": "segmentation-token"}, "mask_array": mk}
