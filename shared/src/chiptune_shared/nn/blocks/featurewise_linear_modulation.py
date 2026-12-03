from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BoundedFiLMOutput:
    output: torch.Tensor

    scale_delta_mean: torch.Tensor
    scale_delta_max_abs: torch.Tensor

    shift_mean: torch.Tensor | None
    shift_max_abs: torch.Tensor | None

    modulation_ratio: torch.Tensor


class BoundedTemporalFiLM1d(
    nn.Module
):
    """
    Bounded, time-varying FiLM modulation.

    Feature input:
        [B, C, L]

    Conditioning input:
        [B, E, T]

    The condition is interpolated to L when necessary and projected
    to channel-wise, time-varying modulation parameters.

    Scale:
        gamma = 1 + scale_bound * tanh(raw_scale)

    Optional shift:
        beta = shift_bound * tanh(raw_shift)

    Output:
        gamma * features + beta
    """

    def __init__(
        self,
        *,
        condition_channels: int,
        feature_channels: int,
        hidden_channels: int = 64,
        kernel_size: int = 3,
        scale_bound: float = 0.10,
        shift_bound: float = 0.0,
    ) -> None:
        super().__init__()

        if condition_channels <= 0:
            raise ValueError(
                "condition_channels must be "
                "positive."
            )

        if feature_channels <= 0:
            raise ValueError(
                "feature_channels must be positive."
            )

        if hidden_channels <= 0:
            raise ValueError(
                "hidden_channels must be positive."
            )

        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be positive "
                "and odd."
            )

        if scale_bound < 0.0 or scale_bound >= 1.0:
            raise ValueError(
                "scale_bound must lie in "
                "[0,1), got "
                f"{scale_bound}."
            )

        if shift_bound < 0.0:
            raise ValueError(
                "shift_bound must be "
                "non-negative."
            )

        self.condition_channels = int(condition_channels)
        self.feature_channels = int(feature_channels)
        self.scale_bound = float(scale_bound)
        self.shift_bound = float(shift_bound)
        self.shift_enabled = (shift_bound > 0.0)

        output_channels = feature_channels * (2 if self.shift_enabled else 1)

        self.condition_encoder = nn.Sequential(
            nn.Conv1d(
                in_channels=condition_channels,
                out_channels=hidden_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=True,
            ),
            nn.SiLU(),
        )

        self.parameter_projection = nn.Conv1d(
            in_channels=hidden_channels,
            out_channels=output_channels,
            kernel_size=1,
            bias=True,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # The hidden encoder may start normally.
        first = self.condition_encoder[0]

        if not isinstance(first, nn.Conv1d):
            raise RuntimeError(
                "Unexpected FiLM encoder layout."
            )

        nn.init.normal_(first.weight, mean=0.0, std=0.01)

        if first.bias is not None:
            nn.init.zeros_(first.bias)

        # Zero output projection makes the complete
        # FiLM operation an exact identity initially.
        nn.init.zeros_(self.parameter_projection.weight)

        if self.parameter_projection.bias is not None:
            nn.init.zeros_(self.parameter_projection.bias)

    def forward(
        self,
        features: torch.Tensor,
        condition: torch.Tensor,
        activity: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | BoundedFiLMOutput:
        if features.ndim != 3:
            raise ValueError(
                "Expected features [B,C,L], "
                f"got {tuple(features.shape)}."
            )

        if condition.ndim != 3:
            raise ValueError(
                "Expected condition [B,E,T], "
                f"got {tuple(condition.shape)}."
            )

        if features.shape[0] != condition.shape[0]:
            raise ValueError(
                "Feature and condition batch "
                "sizes differ: "
                f"{features.shape[0]} and "
                f"{condition.shape[0]}."
            )

        if features.shape[1] != self.feature_channels:
            raise ValueError(
                "Feature channel mismatch: "
                f"expected {self.feature_channels}, "
                f"got {features.shape[1]}."
            )

        if condition.shape[1] != self.condition_channels:
            raise ValueError(
                "Condition channel mismatch: "
                f"expected {self.condition_channels}, "
                f"got {condition.shape[1]}."
            )

        if condition.shape[-1] != features.shape[-1]:
            condition = F.interpolate(
                condition.float(),
                size=features.shape[-1],
                mode="linear",
                align_corners=False,
            ).to(dtype=features.dtype)

        if activity.ndim != 3:
            raise ValueError(
                "Expected activity [B,1,T], "
                f"got {tuple(activity.shape)}."
            )

        if activity.shape[1] != 1:
            raise ValueError(
                "Expected one activity channel, "
                f"got {activity.shape[1]}."
            )

        if activity.shape[0] != features.shape[0]:
            raise ValueError(
                "Feature and activity batch sizes "
                "differ."
            )

        if activity.shape[-1] != features.shape[-1]:
            activity = F.interpolate(
                activity.float(),
                size=features.shape[-1],
                mode="linear",
                align_corners=False,
            ).to(dtype=features.dtype)

        activity = activity.clamp(min=0.0, max=1.0)

        encoded = self.condition_encoder(condition)

        parameters = self.parameter_projection(encoded)

        if self.shift_enabled:
            raw_scale, raw_shift = parameters.chunk(2, dim=1)
        else:
            raw_scale = parameters
            raw_shift = None

        scale_delta = self.scale_bound * torch.tanh(raw_scale)

        scale = 1.0 + scale_delta

        if raw_shift is not None:
            shift = self.shift_bound * torch.tanh(raw_shift)
            shift = shift * activity

            output = scale * features + shift
        else:
            shift = None

            output = scale * features

        if not return_diagnostics:
            return output

        features_detached = features.detach().float()
        output_detached = output.detach().float()
        scale_delta_detached = scale_delta.detach().float()
        modulation_delta = output_detached - features_detached

        return BoundedFiLMOutput(
            output=output,
            scale_delta_mean=scale_delta_detached.mean(),
            scale_delta_max_abs=scale_delta_detached.abs().amax(),
            shift_mean=shift.detach().float().mean() if shift is not None else None,
            shift_max_abs=shift.detach().float().abs().amax() if shift is not None else None,
            modulation_ratio=modulation_delta.norm() / features_detached.norm().clamp_min(1e-8),
        )


