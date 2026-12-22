import pytest
import numpy as np
import torch

from bseg.engine import bce_dice_loss, predict_probs
from bseg.imio import IGNORE
from bseg.metrics import BinaryConfusion
from bseg.models import UNet
from bseg.prepare import tile_scene


def test_unet_shape():
    y = UNet(base=8)(torch.zeros(2, 3, 64, 64))
    assert y.shape == (2, 1, 64, 64)


def test_tiling_pads_with_ignore_and_covers_scene():
    img = np.random.randint(0, 255, (1500, 1500, 3), np.uint8)
    mask = np.random.randint(0, 2, (1500, 1500), np.uint8)
    tiles = list(tile_scene(img, mask, 512))
    assert len(tiles) == 9
    y, x, ti, tm = tiles[-1]
    assert (y, x) == (1024, 1024) and ti.shape == (512, 512, 3)
    assert (tm[476:, :] == IGNORE).all() and (tm[:476, :476] == mask[1024:, 1024:]).all()
    assert sum(int((t[3] != IGNORE).sum()) for t in tiles) == 1500 * 1500


def test_metrics_ignore_and_values():
    target = torch.tensor([1, 1, 0, 0, IGNORE])
    pred = torch.tensor([1, 0, 1, 0, 1])
    m = BinaryConfusion(); m.update(pred, target)
    r = m.compute()
    assert (m.tp, m.fp, m.fn, m.tn) == (1, 1, 1, 1)
    assert abs(r["iou"] - 1 / 3) < 1e-9 and abs(r["f1"] - 0.5) < 1e-9


def test_loss_ignores_padding():
    logits = torch.randn(1, 1, 4, 4)
    t = torch.randint(0, 2, (1, 4, 4))
    t2 = t.clone(); t2[0, 0] = IGNORE
    l2 = logits.clone(); l2[0, 0, 0] = 100.0  # changes only ignored pixels
    assert torch.allclose(bce_dice_loss(logits, t2), bce_dice_loss(l2, t2))


def test_tta_equivariant_model():
    model = torch.nn.Conv2d(3, 1, 1)  # pointwise, so TTA equals plain prediction
    x = torch.randn(2, 3, 8, 8)
    assert torch.allclose(predict_probs(model, x, tta=True), predict_probs(model, x), atol=1e-6)


def test_window_sums_match_direct_sums():
    from bseg.plot_scenes import window_sums
    a = np.random.randint(0, 2, (37, 41))
    s, Y, X = window_sums(a, 8, 4)
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            y, x = Y[i, j], X[i, j]
            assert s[i, j] == a[y:y + 8, x:x + 8].sum()


def _receptive_radius(model, size=129):
    """Half-width of the input region that influences the centre output pixel."""
    model.eval()
    x = torch.randn(1, 3, size, size, requires_grad=True)  # zeros would sit at ReLU kinks
    model(x)[0, 0, size // 2, size // 2].backward()
    cols = (x.grad.abs().sum((0, 1, 2)) > 0).nonzero()
    return int(size // 2 - cols.min())


def test_no_downsampling_variants():
    from bseg.models import build_model
    for arch in ("unet_nods", "unet_flat"):
        m = build_model(arch)
        assert m(torch.zeros(1, 3, 40, 40)).shape == (1, 1, 40, 40)
    # 18 3x3 convs at full resolution: radius 18, i.e. a 37 px field of view
    assert _receptive_radius(build_model("unet_flat")) == 18
    assert _receptive_radius(build_model("unet_nods"), 257) > 64


def test_unet_state_dict_keys_unchanged():
    # checkpoints of the original unet must still load
    keys = set(UNet().state_dict())
    assert {"downs.0.0.weight", "ups.0.weight", "dec.3.3.weight", "head.weight"} <= keys


def test_transformer_models_shape():
    pytest.importorskip("segmentation_models_pytorch")
    from bseg.models import TRANSFORMER_ARCHS, build_model
    for arch in TRANSFORMER_ARCHS:
        m = build_model(arch, pretrained=False).eval()
        with torch.no_grad():
            assert m(torch.zeros(1, 3, 512, 512)).shape == (1, 1, 512, 512), arch
        assert len(list(m.encoder.parameters())) > 0
