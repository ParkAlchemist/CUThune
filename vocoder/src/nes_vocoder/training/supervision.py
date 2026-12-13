from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ExtendedSupervision:
    prediction: torch.Tensor
    target: torch.Tensor

    start_sample: int
    end_sample: int


def _batch_scalar(
    value: torch.Tensor | int,
    *,
    name: str,
    batch_size: int,
) -> int:
    """
    Extract one shared integer from a DataLoader-collated
    scalar or batch of identical scalars.
    """
    values = torch.as_tensor(
        value,
        dtype=torch.long,
    ).reshape(-1)

    if values.numel() not in {
        1,
        batch_size,
    }:
        raise ValueError(
            f"{name} must contain one value or "
            "{batch_size} values, got "
            f"{values.numel()}."
        )

    first = int(values[0].item())

    if not bool((values == first).all()):
        raise ValueError(
            f"{name} differs between samples "
            "in the same batch."
        )

    return first


def build_extended_supervision(
    *,
    prediction: torch.Tensor,
    target: torch.Tensor,
    extended_target: torch.Tensor,
    start_sample: torch.Tensor | int,
    end_sample: torch.Tensor | int,
) -> ExtendedSupervision:
    """
    Construct a context-extended prediction:

    Prediction and target:
        [B, 1, N]

    Extended target:
        [B, 1, N + left_context + right_context]

    The generated waveform replaces the central supervised
    region of the extended target.

    Gradients flow through prediction, not through
    the surrounding reference context.
    """

    if prediction.ndim != 3:
        raise ValueError(
            "Expected prediction [B,1,N], got "
            f"{tuple(prediction.shape)}."
        )

    if target.shape != prediction.shape:
        raise ValueError(
            "Prediction and target shapes differ: "
            f"{tuple(prediction.shape)} versus "
            f"{tuple(target.shape)}."
        )

    if extended_target.ndim != 3:
        raise ValueError(
            "Expected extended target [B,1,T], "
            f"got {tuple(extended_target.shape)}."
        )

    if prediction.shape[1] != 1 or extended_target.shape[1] != 1:
        raise ValueError(
            "Extended supervision require mono waveforms."
        )

    if prediction.shape[0] != extended_target.shape[0]:
        raise ValueError(
            "Prediction and extended target "
            "batch sizes differ."
        )

    if prediction.device != extended_target.device:
        raise ValueError(
            "Prediction and extended target "
            "must be on the same device."
        )

    batch_size = int(prediction.shape[0])

    start = _batch_scalar(
        start_sample,
        name="start_sample",
        batch_size=batch_size,
    )

    end = _batch_scalar(
        end_sample,
        name="end_sample",
        batch_size=batch_size,
    )

    if not (0 <= start < end <= extended_target.shape[-1]):
        raise ValueError(
            "Invalid supervision boundaries: "
            f"[{start}, {end}) for extended "
            f"length {extended_target.shape[-1]}."
        )

    if end - start != prediction.shape[-1]:
        raise ValueError(
            "Supervision length does not match "
            "generated waveform length: "
            f"{end - start} versus "
            f"{prediction.shape[-1]}."
        )

    # Use FP32 for the spectral-analysis waveform.
    # This also ensures consistent dtype across
    # generated and real context.
    prediction = prediction.float()
    extended_target = extended_target.float().detach()

    reference_center = extended_target[..., start:end]

    if not torch.allclose(
        reference_center,
        target.float(),
        atol=1e-6,
        rtol=1e-6,
    ):
        raise RuntimeError(
            "Extended target center does not "
            "match the supervised target. "
            "Check dataset alignment and "
            "gain augmentation."
        )

    extended_prediction = torch.cat(
        (
            extended_target[..., :start],
            prediction,
            extended_target[..., end:],
        ),
        dim=-1,
    )

    if extended_prediction.shape != extended_target.shape:
        raise RuntimeError(
            "Extended prediction shape mismatch."
        )

    return ExtendedSupervision(
        prediction=extended_prediction,
        target=extended_target,
        start_sample=start,
        end_sample=end,
    )

