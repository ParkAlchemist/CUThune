from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn as nn


@dataclass(frozen=True)
class RMSEnvelopeEmbeddingOutput:
    activity_mean: torch.Tensor
    silence_fraction: torch.Tensor

    embedding_mean: torch.Tensor
    embedding_rms: torch.Tensor
    embedding_max_abs: torch.Tensor

    to_cqt_ratio: torch.Tensor

    layer_scale_mean_abs: torch.Tensor
    layer_scale_max_abs: torch.Tensor


class RMSEnvelopeEmbedding(nn.Module):
    def __init__(
        self,
        *,
        hidden_channels: int = 64,
        kernel_size: int = 7,
        layer_scale_initial: float = 1e-3,
        remap_to_activity: bool = True,
    ) -> None:
        super().__init__()

        if hidden_channels <= 0:
            raise ValueError(
                "hidden_channels must be positive."
            )

        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be positive "
                "and odd."
            )

        if layer_scale_initial < 0.0:
            raise ValueError(
                "layer_scale_initial must be "
                "non-negative."
            )

        self.remap_to_activity = remap_to_activity

        self.input_projection = nn.Conv1d(
            in_channels=1,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

        self.activation = nn.SiLU()

        self.output_projection = nn.Conv1d(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(
            self.input_projection.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.normal_(
            self.output_projection.weight,
            mean=0.0,
            std=0.01,
        )

    def forward(
        self,
        envelope: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if envelope.ndim != 3 or envelope.shape[1] != 1:
            raise ValueError(
                "Expected RMS envelope [B,1,T], "
                f"got {tuple(envelope.shape)}."
            )

        if self.remap_to_activity:
            activity = (envelope + 1.0) * 0.5
            activity = activity.clamp(min=0.0, max=1.0)
        else:
            activity = envelope

        embedding = self.input_projection(activity)
        embedding = self.activation(embedding)
        embedding = self.output_projection(embedding)
        embedding = self.activation(embedding)

        return embedding, activity
