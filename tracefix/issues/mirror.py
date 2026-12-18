"""Position-code mirror for Qwen2.5-VL vision towers (the position-code counterfactual of arXiv 2611.14060), used by
the exploratory `posmirror` condition of the laterality battery (tools/laterality_battery.py).

Inside the context, the vision transformer's WIDTH position index of every patch is mirrored, w -> W - 1 - w, while
the pixels, the window partition and the language-model side are unchanged. A model that reads left/right from the
ViT position code then answers as if the image were flipped. Works with transformers >= 5 (module-level
`get_vision_position_ids`) and 4.x (`rot_pos_emb` on the vision tower).
"""
import contextlib

import torch


def _mirror_w(pos, grid_thw):
    """pos: (tokens, 2) [h, w] laid out per image in grid_thw order -> width-mirrored copy."""
    pos = pos.clone()
    off = 0
    for t, h, w in grid_thw.tolist():
        n = int(t * h * w)
        pos[off:off + n, -1] = (w - 1) - pos[off:off + n, -1]
        off += n
    assert off == pos.shape[0], (off, pos.shape)
    return pos


@contextlib.contextmanager
def mirror_vit_width():
    import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as M
    if hasattr(M, "get_vision_position_ids"):                       # transformers >= 5
        orig = M.get_vision_position_ids

        def patched(grid_thw, spatial_merge_size, *a, **k):
            return _mirror_w(orig(grid_thw, spatial_merge_size, *a, **k), grid_thw)
        M.get_vision_position_ids = patched
        try:
            yield
        finally:
            M.get_vision_position_ids = orig
    else:                                                           # transformers 4.x
        cls = M.Qwen2_5_VisionTransformerPretrainedModel
        orig = cls.rot_pos_emb

        def rot_pos_emb(self, grid_thw):
            m = self.spatial_merge_size
            pos_ids = []
            for t, h, w in grid_thw.tolist():                              # plain ints: grid_thw may live on MPS
                hp = torch.arange(h).unsqueeze(1).expand(-1, w)
                wp = (w - 1 - torch.arange(w)).unsqueeze(0).expand(h, -1)        # mirrored width index
                blk = lambda x: x.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
                pos_ids.append(torch.stack([blk(hp), blk(wp)], dim=-1).repeat(t, 1))
            pos_ids = torch.cat(pos_ids, dim=0)
            full = self.rotary_pos_emb(grid_thw[:, 1:].max())
            return full[pos_ids.to(full.device)].flatten(1)
        cls.rot_pos_emb = rot_pos_emb
        try:
            yield
        finally:
            cls.rot_pos_emb = orig
