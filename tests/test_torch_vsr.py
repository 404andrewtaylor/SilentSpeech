from pathlib import Path

import torch

from silentspeech.inference.torch_vsr import VisualCtc, remap_lrs3_state


def test_remap_lrs3_state_maps_frontend_and_ctc():
    ckpt = {
        "encoder.frontend.frontend3D.0.weight": torch.zeros(1),
        "encoder.embed.0.weight": torch.zeros(2),
        "encoder.encoders.0.norm_ff.weight": torch.zeros(3),
        "encoder.after_norm.bias": torch.zeros(4),
        "ctc.ctc_lo.weight": torch.zeros(5),
        "decoder.output_layer.weight": torch.zeros(6),
    }
    mapped = remap_lrs3_state(ckpt)
    assert "frontend.frontend3D.0.weight" in mapped
    assert "proj.weight" in mapped
    assert "encoder.encoders.0.norm_ff.weight" in mapped
    assert "encoder.after_norm.bias" in mapped
    assert "ctc_lo.weight" in mapped
    assert "decoder.output_layer.weight" not in mapped


def test_visual_ctc_forward_shapes():
    model = VisualCtc()
    model.eval()
    video = torch.zeros(1, 1, 12, 88, 88)
    with torch.no_grad():
        lp = model.log_probs(video)
    assert lp.shape[0] == 1
    assert lp.shape[1] == 12
    assert lp.shape[2] == 5049
    assert Path("third_party/auto_avsr/LICENSE").is_file()
