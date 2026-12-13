from __future__ import annotations

import torch


def crop_spectral_supervision(
    features: torch.Tensor,
    *,
    hop_length: int,
    start_sample: int,
    end_sample: int,
    waveform_length: int,
) -> torch.Tensor:
    """
    Select spectral frames whose centers fall inside
    [start_sample, end_sample).

    Expected features:
        [B, F, T]

    Assumes a centered transform with frame centers
    aligned to sample positions k * hop_length.
    """

    if features.ndim != 3:
        raise ValueError(
            "Expected spectral features [B,F,T], "
            f"got {tuple(features.shape)}."
        )

    if hop_length <= 0:
        raise ValueError(
            "hop_length must be positive."
        )

    if not (0 <= start_sample < end_sample <= waveform_length):
        raise ValueError(
            "Invalid supervision interval: "
            f"[{start_sample}, {end_sample}) "
            f"for waveform length {waveform_length}."
        )

    # First frame center >= start_sample.
    start_frame = (start_sample + hop_length - 1) // hop_length

    # Exclusive end: first frame center >= end_sample.
    end_frame = (end_sample + hop_length - 1) // hop_length

    if end_frame > features.shape[-1]:
        raise ValueError(
            "Supervision interval exceeds available "
            "spectral frames: "
            f"end_frame={end_frame}, "
            f"available={features.shape[-1]}."
        )

    if end_frame <= start_frame:
        raise ValueError(
            "Supervision interval contains no "
            "spectral frame centers."
        )

    return features[..., start_frame:end_frame]

