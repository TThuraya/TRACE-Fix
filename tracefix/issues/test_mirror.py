"""CPU unit test of the position-code mirror (mirror.py); in both transformers versions the patch is undone on exit.
transformers >= 5: only the width index changes, exactly to W-1-w. transformers 4.x: the rotary table changes but
keeps its shape and its height half."""
import pathlib, sys
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tracefix.issues.mirror import mirror_vit_width
import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as M

grid = torch.tensor([[1, 4, 6], [1, 2, 4]])
if hasattr(M, "get_vision_position_ids"):
    a = M.get_vision_position_ids(grid, 2)
    with mirror_vit_width():
        b = M.get_vision_position_ids(grid, 2)
    c = M.get_vision_position_ids(grid, 2)
    assert torch.equal(a[:, 0], b[:, 0]) and torch.equal(a, c)
    assert torch.equal(b[:24, 1], 5 - a[:24, 1]) and torch.equal(b[24:, 1], 3 - a[24:, 1])
    print("transformers>=5: ok", tuple(a.shape))
else:
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
    cfg = Qwen2_5_VLVisionConfig(depth=1, hidden_size=32, num_heads=2, intermediate_size=32, out_hidden_size=32)
    vt = M.Qwen2_5_VisionTransformerPretrainedModel._from_config(cfg)
    a = vt.rot_pos_emb(grid)
    with mirror_vit_width():
        b = vt.rot_pos_emb(grid)
    c = vt.rot_pos_emb(grid)
    assert torch.equal(a, c) and not torch.equal(a, b) and a.shape == b.shape
    # each row is the height index's rotary code followed by the width index's: the first half must not change
    half = a.shape[1] // 2
    assert torch.equal(a[:, :half], b[:, :half])                  # height part untouched
    print("transformers 4.x: ok", tuple(a.shape))
