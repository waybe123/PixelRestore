"""Tests for neural network architectures, PixelShuffle geometry, and exact loss values."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from pixelrestore.losses import (
    CharbonnierLoss,
    CombinedRestorationLoss,
    GradientConsistencyLoss,
    SSIMLoss,
    build_loss,
)
from pixelrestore.models import (
    ESPCN,
    SRCNN,
    DeblurringNetwork,
    DnCNN,
    JPEGArtifactNetwork,
    ResidualSRNetwork,
    build_model,
)


@pytest.mark.parametrize("scale", [2, 3, 4])
@pytest.mark.parametrize("channels", [1, 3])
def test_srcnn_espcn_residual_sr_dimensions(scale: int, channels: int) -> None:
    lr = torch.rand(2, channels, 16, 20)
    up = torch.rand(2, channels, 16 * scale, 20 * scale)

    srcnn = SRCNN(in_channels=channels, scale=scale)
    assert tuple(srcnn(up).shape) == (2, channels, 16 * scale, 20 * scale)
    assert tuple(srcnn(lr, input_is_upsampled=False).shape) == (2, channels, 16 * scale, 20 * scale)

    espcn = ESPCN(in_channels=channels, scale=scale)
    assert tuple(espcn(lr).shape) == (2, channels, 16 * scale, 20 * scale)

    res_sr = ResidualSRNetwork(in_channels=channels, scale=scale, channels=16, num_blocks=2)
    assert tuple(res_sr(lr).shape) == (2, channels, 16 * scale, 20 * scale)


def test_espcn_pixelshuffle_spatial_rearrangement() -> None:
    # Verify exact sub-pixel channel-to-spatial mapping for scale=2:
    # PixelShuffle maps channel (c*r^2 + dy*r + dx) at (y, x) -> output[c, y*r + dy, x*r + dx]
    ps = nn.PixelShuffle(2)
    x = torch.tensor([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]])  # (1, 4, 1, 1)
    y = ps(x)
    expected = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    assert torch.allclose(y, expected)

    # End-to-end deterministic check inside ESPCN with identity-like subpixel weights
    model = ESPCN(in_channels=1, scale=2, feature_channels=4, mapping_channels=4, residual_learning=False)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.subpixel_conv.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    out = model(torch.zeros(1, 1, 2, 2))
    assert tuple(out.shape) == (1, 1, 4, 4)
    assert torch.allclose(out[0, 0, 0:2, 0:2], torch.tensor([[0.1, 0.2], [0.3, 0.4]]))


@pytest.mark.parametrize("channels", [1, 3])
def test_dncnn_deblur_and_jpeg_models(channels: int) -> None:
    x = torch.rand(2, channels, 24, 24)
    dncnn = DnCNN(in_channels=channels, depth=5, channels=16)
    noise = dncnn.predict_noise(x)
    denoised = dncnn(x)
    assert tuple(noise.shape) == tuple(x.shape)
    assert torch.allclose(denoised, x - noise, atol=1e-6)

    deblur = DeblurringNetwork(in_channels=channels, channels=16, num_blocks=2, multiscale=True)
    assert tuple(deblur(x).shape) == tuple(x.shape)

    jpeg_net = JPEGArtifactNetwork(in_channels=channels, channels=16, depth=4)
    assert tuple(jpeg_net(x).shape) == tuple(x.shape)

    built = build_model("espcn", in_channels=channels, scale=3)
    assert isinstance(built, ESPCN)


def test_loss_functions_exact_hand_calculated_values() -> None:
    pred = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]) / 10.0
    target = torch.tensor([[[[1.0, 1.0], [1.0, 1.0]]]]) / 10.0
    # diffs: 0.0, 0.1, 0.2, 0.3
    l1 = build_loss("l1")(pred, target).item()
    mse = build_loss("mse")(pred, target).item()
    assert abs(l1 - 0.15) < 1e-6
    assert abs(mse - 0.035) < 1e-6

    eps = 1e-3
    expected_charb = sum(math.sqrt(d * d + eps * eps) for d in (0.0, 0.1, 0.2, 0.3)) / 4.0
    charb = CharbonnierLoss(eps=eps)(pred, target).item()
    assert abs(charb - expected_charb) < 1e-6

    # Gradient consistency:
    # pred dx: [0.1, 0.1] vs target dx: [0.0, 0.0] -> mean 0.1
    # pred dy: [0.2, 0.2] vs target dy: [0.0, 0.0] -> mean 0.2
    # avg(0.1, 0.2) = 0.15
    grad_loss = GradientConsistencyLoss()(pred, target).item()
    assert abs(grad_loss - 0.15) < 1e-6

    # SSIM identical tensors -> 0 loss; opposite tensors -> positive loss
    ssim_loss = SSIMLoss(window_size=11)
    assert abs(ssim_loss(pred, pred).item()) < 1e-6
    assert ssim_loss(torch.zeros(1, 3, 16, 16), torch.ones(1, 3, 16, 16)).item() > 0.9

    comb = CombinedRestorationLoss(l1_weight=0.5, mse_weight=0.5)
    assert abs(comb(pred, target).item() - (0.5 * 0.15 + 0.5 * 0.035)) < 1e-6
