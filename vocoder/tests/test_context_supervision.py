import torch

from vocoder.src.nes_vocoder.training.supervision import build_extended_supervision


def test_extended_supervision():
    real_extended = torch.randn(
        2,
        1,
        65536,
    )

    real_center = real_extended[
        ...,
        16384:49152,
    ].clone()

    fake_center = torch.randn(
        2,
        1,
        32768,
        requires_grad=True,
    )

    result = build_extended_supervision(
        prediction=fake_center,
        target=real_center,
        extended_target=real_extended,
        start_sample=torch.tensor(
            [16384, 16384]
        ),
        end_sample=torch.tensor(
            [49152, 49152]
        ),
    )

    assert result.prediction.shape == (
        2,
        1,
        65536,
    )

    torch.testing.assert_close(
        result.prediction[
            ...,
            16384:49152,
        ],
        fake_center,
    )

    torch.testing.assert_close(
        result.prediction[
            ...,
            :16384,
        ],
        real_extended[
            ...,
            :16384,
        ],
    )


def test_extended_supervision_gradients():
    real_extended = torch.randn(
        1,
        1,
        65536,
    )

    fake_center = torch.randn(
        1,
        1,
        32768,
        requires_grad=True,
    )

    result = build_extended_supervision(
        prediction=fake_center,
        target=real_extended[
            ...,
            16384:49152,
        ],
        extended_target=real_extended,
        start_sample=16384,
        end_sample=49152,
    )

    result.prediction.square().mean().backward()

    assert fake_center.grad is not None

    assert torch.isfinite(
        fake_center.grad
    ).all()

    assert fake_center.grad.abs().sum() > 0


def test_zero_context_supervision():
    real = torch.randn(
        2,
        1,
        32768,
    )

    fake = torch.randn_like(
        real
    )

    result = build_extended_supervision(
        prediction=fake,
        target=real,
        extended_target=real,
        start_sample=0,
        end_sample=32768,
    )

    torch.testing.assert_close(
        result.prediction,
        fake,
    )

    torch.testing.assert_close(
        result.target,
        real,
    )


