from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


EncoderNormalization = Literal[
    "none",
    "channel_layer_norm",
]


@dataclass(frozen=True)
class CQTEncoderStageInfo:
    index: int

    input_channels: int
    output_channels: int

    input_bins: int
    output_bins: int

    frequency_kernel_size: int
    temporal_kernel_size: int

    cumulative_frequency_stride_before: int
    cumulative_frequency_stride_after: int

    approximate_original_bin_span: int
    approximate_octave_span: float


def largest_odd_at_most(
    value: int,
    *,
    minimum: int = 3,
) -> int:
    """
    Return the largest odd integer not larger than `value`.

    The returned value is at least `minimum`. `minimum` must itself
    be a positive odd integer.
    """
    if minimum <= 0 or minimum % 2 == 0:
        raise ValueError(
            "minimum must be a positive odd "
            f"integer, got {minimum}."
        )

    if value < minimum:
        return minimum

    return value if value % 2 == 1 else value - 1


def convolution_output_size(
    input_size: int,
    *,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int = 1,
) -> int:
    if input_size <= 0:
        raise ValueError(
            "input_size must be positive, "
            f"got {input_size}."
        )

    if kernel_size <= 0:
        raise ValueError(
            "kernel_size must be positive, "
            f"got {kernel_size}."
        )

    if stride <= 0:
        raise ValueError(
            "stride must be positive, "
            f"got {stride}."
        )

    if padding < 0:
        raise ValueError(
            "padding must be non-negative, "
            f"got {padding}."
        )

    if dilation <= 0:
        raise ValueError(
            "dilation must be positive, "
            f"got {dilation}."
        )

    output_size = floor(
        (input_size + 2 * padding - dilation * (kernel_size - 1) - 1)
        / stride + 1
    )

    if output_size <= 0:
        raise ValueError(
            "Convolution would produce a "
            "non-positive output dimension: "
            f"input={input_size}, "
            f"kernel={kernel_size}, "
            f"stride={stride}, "
            f"padding={padding}, "
            f"dilation={dilation}."
        )

    return output_size


def target_frequency_bin_count(
    *,
    bins_per_octave: int,
    target_frequency_octaves: float,
    output_frequency_slots: int,
) -> int:
    """
    Convert the desired musical frequency height into CQT bins.

    The target may not be smaller than output_frequency_slots because
    adaptive pooling should reduce frequency height, not invent extra
    frequency positions.
    """
    if bins_per_octave <= 0:
        raise ValueError(
            "bins_per_octave must be positive, "
            f"got {bins_per_octave}."
        )

    if target_frequency_octaves <= 0.0:
        raise ValueError(
            "target_frequency_octaves must be "
            "positive, got "
            f"{target_frequency_octaves}."
        )

    if output_frequency_slots <= 0:
        raise ValueError(
            "output_frequency_slots must be "
            "positive, got "
            f"{output_frequency_slots}."
        )

    musical_target = int(round(bins_per_octave * target_frequency_octaves))

    return max(output_frequency_slots, musical_target)


def should_add_frequency_stage(
    *,
    current_bins: int,
    target_bins: int,
) -> bool:
    """
    Add another stride-two stage only when its output is closer to the
    target than the current frequency height.

    Examples:
        29 -> 15 with target 16:
            add the stage

        22 -> 11 with target 16:
            keep 22, because 22 is closer than 11
    """
    if current_bins <= target_bins:
        return False

    next_bins = (current_bins + 1) // 2

    current_error = abs(current_bins - target_bins)
    next_error = abs(next_bins - target_bins)

    return next_error < current_error


def stage_frequency_kernel_size(
    *,
    input_bins: int,
    bins_per_octave: int,
    octave_fraction: float,
    cumulative_frequency_stride: int,
    maximum_kernel_size: int = 17,
    maximum_input_fraction: float = 0.75,
    minimum_kernel_size: int = 3,
) -> int:
    """
    Select a stage-specific frequency kernel.

    The requested musical span is expressed in original CQT bins, then
    divided by cumulative_frequency_stride because each deeper feature
    bin represents a wider range of the original CQT.

    The result is also capped by:
        - maximum_kernel_size;
        - maximum_input_fraction of the current tensor height;
        - the current tensor height.

    The final kernel is positive and odd.
    """
    if input_bins <= 0:
        raise ValueError(
            "input_bins must be positive, "
            f"got {input_bins}."
        )

    if bins_per_octave <= 0:
        raise ValueError(
            "bins_per_octave must be positive, "
            f"got {bins_per_octave}."
        )

    if not 0.0 < octave_fraction <= 1.0:
        raise ValueError(
            "octave_fraction must lie in "
            "(0,1], got "
            f"{octave_fraction}."
        )

    if cumulative_frequency_stride <= 0:
        raise ValueError(
            "cumulative_frequency_stride must "
            "be positive, got "
            f"{cumulative_frequency_stride}."
        )

    if maximum_kernel_size <= 0:
        raise ValueError(
            "maximum_kernel_size must be "
            "positive, got "
            f"{maximum_kernel_size}."
        )

    if not 0.0 < maximum_input_fraction <= 1.0:
        raise ValueError(
            "maximum_input_fraction must lie "
            "in (0,1], got "
            f"{maximum_input_fraction}."
        )

    if minimum_kernel_size <= 0 or minimum_kernel_size % 2 == 0:
        raise ValueError(
            "minimum_kernel_size must be a "
            "positive odd integer, got "
            f"{minimum_kernel_size}."
        )

    original_bin_span = bins_per_octave * octave_fraction
    stage_bin_span = original_bin_span / cumulative_frequency_stride

    musical_target = max(minimum_kernel_size, int(round(stage_bin_span)))

    stage_fraction_limit = max(
        minimum_kernel_size,
        int(floor(input_bins * maximum_input_fraction)),
    )

    selected = min(
        musical_target,
        maximum_kernel_size,
        stage_fraction_limit,
        input_bins,
    )

    return largest_odd_at_most(selected, minimum=minimum_kernel_size)


class ChannelLayerNorm2d(nn.Module):
    """
    LayerNorm over channels independently at each frequency-time
    position.

    Input and output:
        [B, C, F, T]
    """

    def __init__(
        self,
        channels: int,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(
                "channels must be positive, "
                f"got {channels}."
            )

        self.channels = int(channels)

        self.norm = nn.LayerNorm(channels)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                "ChannelLayerNorm2d expects "
                "[B,C,F,T], got "
                f"{tuple(x.shape)}."
            )

        if x.shape[1] != self.channels:
            raise ValueError(
                "ChannelLayerNorm2d channel "
                "mismatch: expected "
                f"{self.channels}, got "
                f"{x.shape[1]}."
            )

        # [B,C,F,T] -> [B,F,T,C]
        x = x.permute(0, 2, 3, 1)

        x = self.norm(x)

        # [B,F,T,C] -> [B,C,F,T]
        return x.permute(0, 3, 1, 2)


class CQTEncoderLayer(nn.Module):
    """
    One frequency-downsampling CQT encoder layer.

    Input:
        [B, C_in, F, T]

    Output:
        [B, C_out, ceil(F / stride), T]

    Only frequency is downsampled. Time remains unchanged.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        frequency_kernel_size: int,
        temporal_kernel_size: int = 3,
        frequency_stride: int = 2,
        normalization: EncoderNormalization = "none",
        cqt_floor_value: float = -1.0,
    ) -> None:
        super().__init__()

        if in_channels <= 0:
            raise ValueError(
                "CQTEncoderLayer expected "
                "in_channels > 0, got "
                f"{in_channels}."
            )

        if out_channels <= 0:
            raise ValueError(
                "CQTEncoderLayer expected "
                "out_channels > 0, got "
                f"{out_channels}."
            )

        for name, value in (
            ("frequency_kernel_size", frequency_kernel_size),
            ("temporal_kernel_size", temporal_kernel_size),
        ):
            if value <= 0 or value % 2 == 0:
                raise ValueError(
                    f"{name} must be positive "
                    f"and odd, got {value}."
                )

        if frequency_stride <= 0:
            raise ValueError(
                "frequency_stride must be "
                "positive, got "
                f"{frequency_stride}."
            )

        if normalization not in {
            "none",
            "channel_layer_norm",
        }:
            raise ValueError(
                "Unsupported normalization: "
                f"{normalization!r}."
            )

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.frequency_kernel_size = int(frequency_kernel_size)
        self.temporal_kernel_size = int(temporal_kernel_size)
        self.frequency_stride = int(frequency_stride)

        self.frequency_padding = frequency_kernel_size // 2
        self.temporal_padding = temporal_kernel_size // 2

        self.cqt_floor_value = float(cqt_floor_value)

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(
                frequency_kernel_size,
                temporal_kernel_size,
            ),
            stride=(
                frequency_stride,
                1,
            ),
            padding=0,
            bias=False,
        )

        if normalization == "none":
            self.norm: nn.Module = nn.Identity()
        else:
            self.norm = ChannelLayerNorm2d(channels=out_channels)

        self.activation = nn.SiLU()

        self.reset_parameters()

    def reset_parameters(
        self,
    ) -> None:
        nn.init.kaiming_normal_(
            self.conv.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise RuntimeError(
                "CQTEncoderLayer expected a "
                "4D tensor [B,C,F,T], got "
                f"{tuple(x.shape)}."
            )

        if x.shape[1] != self.in_channels:
            raise RuntimeError(
                "CQTEncoderLayer input-channel "
                "mismatch: expected "
                f"{self.in_channels}, got "
                f"{x.shape[1]}."
            )

        input_frames = int(x.shape[-1])

        x = F.pad(
            x,
            (
                self.temporal_padding,
                self.temporal_padding,
                self.frequency_padding,
                self.frequency_padding,
            ),
            mode="constant",
            value=self.cqt_floor_value,
        )

        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)

        if x.shape[1] != self.out_channels:
            raise RuntimeError(
                "CQTEncoderLayer output-channel "
                "mismatch: expected "
                f"{self.out_channels}, got "
                f"{x.shape[1]}."
            )

        if x.shape[-1] != input_frames:
            raise RuntimeError(
                "CQTEncoderLayer changed the "
                "temporal dimension: input="
                f"{input_frames}, output="
                f"{x.shape[-1]}."
            )

        return x


class CQTEncoder(nn.Module):
    """
    Frequency-aware CQT encoder.

    Input:
        [B, F, T]
        or [B, 1, F, T]

    Output:
        [B, out_channels, T]

    The encoder progressively downsamples only the frequency axis.
    Stage depth is selected so the reduced frequency height is close
    to a target expressed in musical octaves.

    Frequency-kernel sizes shrink with cumulative stride to preserve
    an approximately consistent original-CQT musical receptive field.
    """

    def __init__(
        self,
        *,
        n_bins: int,
        bins_per_octave: int,
        out_channels: int,
        initial_channels: int = 32,
        max_channels: int = 128,
        target_frequency_octaves: float = 1.0,
        output_frequency_slots: int = 12,
        maximum_stages: int = 6,
        channel_multiplier: float = 2.0,
        frequency_kernel_octaves: float = 0.5,
        maximum_frequency_kernel: int = 17,
        maximum_kernel_input_fraction: float = 0.75,
        minimum_frequency_kernel: int = 3,
        temporal_kernel_size: int = 3,
        output_temporal_kernel_size: int = 3,
        normalization: EncoderNormalization = "none",
        cqt_floor_value: float = -1.0,
    ) -> None:
        super().__init__()

        if n_bins <= 0:
            raise ValueError(
                "n_bins must be positive, "
                f"got {n_bins}."
            )

        if bins_per_octave <= 0:
            raise ValueError(
                "bins_per_octave must be "
                "positive, got "
                f"{bins_per_octave}."
            )

        if out_channels <= 0:
            raise ValueError(
                "out_channels must be positive, "
                f"got {out_channels}."
            )

        if initial_channels <= 0:
            raise ValueError(
                "initial_channels must be "
                "positive, got "
                f"{initial_channels}."
            )

        if max_channels < initial_channels:
            raise ValueError(
                "max_channels must be at least "
                "initial_channels, got "
                f"{max_channels} and "
                f"{initial_channels}."
            )

        if target_frequency_octaves <= 0.0:
            raise ValueError(
                "target_frequency_octaves must "
                "be positive, got "
                f"{target_frequency_octaves}."
            )

        if output_frequency_slots <= 0:
            raise ValueError(
                "output_frequency_slots must be "
                "positive, got "
                f"{output_frequency_slots}."
            )

        if maximum_stages <= 0:
            raise ValueError(
                "maximum_stages must be positive, "
                f"got {maximum_stages}."
            )

        if channel_multiplier < 1.0:
            raise ValueError(
                "channel_multiplier must be at "
                "least 1.0, got "
                f"{channel_multiplier}."
            )

        if not 0.0 < frequency_kernel_octaves <= 1.0:
            raise ValueError(
                "frequency_kernel_octaves must "
                "lie in (0,1], got "
                f"{frequency_kernel_octaves}."
            )

        if not 0.0 < maximum_kernel_input_fraction <= 1.0:
            raise ValueError(
                "maximum_kernel_input_fraction "
                "must lie in (0,1], got "
                f"{maximum_kernel_input_fraction}."
            )

        if temporal_kernel_size <= 0 or temporal_kernel_size % 2 == 0:
            raise ValueError(
                "temporal_kernel_size must be "
                "positive and odd, got "
                f"{temporal_kernel_size}."
            )

        if output_temporal_kernel_size <= 0 or output_temporal_kernel_size % 2 == 0:
            raise ValueError(
                "output_temporal_kernel_size must "
                "be positive and odd, got "
                f"{output_temporal_kernel_size}."
            )

        self.n_bins = int(n_bins)
        self.bins_per_octave = int(bins_per_octave)
        self.out_channels = int(out_channels)
        self.output_frequency_slots = int(output_frequency_slots)

        self.cqt_floor_value = float(cqt_floor_value)
        self.target_frequency_octaves = float(target_frequency_octaves)

        self.target_bins = target_frequency_bin_count(
            bins_per_octave=bins_per_octave,
            target_frequency_octaves=target_frequency_octaves,
            output_frequency_slots=output_frequency_slots,
        )

        stages: list[nn.Module] = []
        stage_info: list[CQTEncoderStageInfo] = []

        current_bins = n_bins
        current_channels = 1
        next_channels = initial_channels

        cumulative_frequency_stride = 1
        stage_index = 0

        while should_add_frequency_stage(
            current_bins=current_bins,
            target_bins=self.target_bins,
        ):
            if stage_index >= maximum_stages:
                raise ValueError(
                    "maximum_stages was "
                    "insufficient: "
                    f"{n_bins} bins reduced to "
                    f"{current_bins}, target was "
                    f"{self.target_bins}."
                )

            output_channels = min(
                max_channels,
                int(round(next_channels)),
            )

            frequency_kernel_size = stage_frequency_kernel_size(
                input_bins=current_bins,
                bins_per_octave=bins_per_octave,
                octave_fraction=frequency_kernel_octaves,
                cumulative_frequency_stride=cumulative_frequency_stride,
                maximum_kernel_size=maximum_frequency_kernel,
                maximum_input_fraction=maximum_kernel_input_fraction,
                minimum_kernel_size=minimum_frequency_kernel,
            )

            frequency_padding = frequency_kernel_size // 2

            output_bins = convolution_output_size(
                current_bins,
                kernel_size=frequency_kernel_size,
                stride=2,
                padding=frequency_padding,
            )

            stages.append(
                CQTEncoderLayer(
                    in_channels=current_channels,
                    out_channels=output_channels,
                    frequency_kernel_size=frequency_kernel_size,
                    temporal_kernel_size=temporal_kernel_size,
                    frequency_stride=2,
                    normalization=normalization,
                    cqt_floor_value=cqt_floor_value if stage_index == 0 else 0.0,
                )
            )

            approximate_original_bin_span = frequency_kernel_size * cumulative_frequency_stride

            stage_info.append(
                CQTEncoderStageInfo(
                    index=stage_index,
                    input_channels=current_channels,
                    output_channels=output_channels,
                    input_bins=current_bins,
                    output_bins=output_bins,
                    frequency_kernel_size=frequency_kernel_size,
                    temporal_kernel_size=temporal_kernel_size,
                    cumulative_frequency_stride_before=cumulative_frequency_stride,
                    cumulative_frequency_stride_after=cumulative_frequency_stride * 2,
                    approximate_original_bin_span=approximate_original_bin_span,
                    approximate_octave_span=approximate_original_bin_span / bins_per_octave,
                )
            )

            current_bins = output_bins
            current_channels = output_channels

            cumulative_frequency_stride *= 2

            next_channels = min(
                max_channels,
                max(
                    current_channels,
                    int(round(current_channels * channel_multiplier)),
                ),
            )

            stage_index += 1

        if not stages:
            raise ValueError(
                "Encoder would contain no "
                "frequency stages. Increase "
                "n_bins, reduce "
                "target_frequency_octaves, or "
                "add a no-downsample stem policy."
            )

        if current_bins < output_frequency_slots:
            raise ValueError(
                "The realized frequency height "
                "is smaller than "
                "output_frequency_slots: "
                f"realized={current_bins}, "
                f"slots={output_frequency_slots}. "
                "Reduce output_frequency_slots or "
                "adjust the target."
            )

        self.layers = nn.ModuleList(stages)
        self.stage_info = tuple(stage_info)
        self.reduced_bins = int(current_bins)
        self.encoder_channels = int(current_channels)
        self.cumulative_frequency_stride = int(cumulative_frequency_stride)

        flattened_channels = self.encoder_channels * self.output_frequency_slots

        self.frequency_projection = nn.Conv1d(
            in_channels=flattened_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=False,
        )

        self.frequency_norm = nn.GroupNorm(
            num_groups=1,
            num_channels=out_channels,
        ) if normalization == "channel_layer_norm" else nn.Identity()

        self.output_activation = nn.SiLU()

        self.temporal_projection = nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=output_temporal_kernel_size,
            padding=0,
            bias=False,
        )

        self.output_temporal_padding = output_temporal_kernel_size // 2

        self.reset_output_parameters()

    def reset_output_parameters(
        self,
    ) -> None:
        nn.init.kaiming_normal_(
            self.frequency_projection.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

        nn.init.normal_(
            self.temporal_projection.weight,
            mean=0.0,
            std=0.01,
        )

    def architecture_summary(
        self,
    ) -> str:
        lines = [
            (
                "CQTEncoder("
                f"n_bins={self.n_bins}, "
                f"bpo={self.bins_per_octave}, "
                "target_octaves="
                f"{self.target_frequency_octaves}, "
                f"target_bins={self.target_bins}, "
                f"reduced_bins={self.reduced_bins}, "
                "output_frequency_slots="
                f"{self.output_frequency_slots}, "
                f"out_channels={self.out_channels}"
                ")"
            )
        ]

        for stage in self.stage_info:
            lines.append(
                "  "
                f"stage {stage.index}: "
                f"[C={stage.input_channels}, "
                f"F={stage.input_bins}] -> "
                f"[C={stage.output_channels}, "
                f"F={stage.output_bins}], "
                f"kernel_f={stage.frequency_kernel_size}, "
                "original_span≈"
                f"{stage.approximate_original_bin_span} bins "
                f"({stage.approximate_octave_span:.3f} oct)"
            )

        return "\n".join(
            lines
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)

        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(
                "Expected CQT [B,F,T] or "
                "[B,1,F,T], got "
                f"{tuple(x.shape)}."
            )

        if x.shape[2] != self.n_bins:
            raise ValueError(
                "CQT mismatch: expected "
                f"{self.n_bins} bins, got "
                f"{x.shape[2]}."
            )

        if x.shape[-1] <= 0:
            raise ValueError(
                "CQT time dimension must be "
                "positive."
            )

        input_frames = int(x.shape[-1])

        for layer in self.layers:
            x = layer(x)

        batch, channels, frequency_bins, frames = x.shape

        if channels != self.encoder_channels:
            raise RuntimeError(
                "Unexpected encoder channel "
                "count: expected "
                f"{self.encoder_channels}, got "
                f"{channels}."
            )

        if frequency_bins != self.reduced_bins:
            raise RuntimeError(
                "Unexpected reduced frequency "
                "height: expected "
                f"{self.reduced_bins}, got "
                f"{frequency_bins}."
            )

        if frames != input_frames:
            raise RuntimeError(
                "Encoder changed time length: "
                f"{input_frames} -> {frames}."
            )

        # Reduce the ordered frequency axis to a fixed number of slots.
        # This operation must not upsample frequency.
        x = F.adaptive_avg_pool2d(
            x,
            output_size=(
                self.output_frequency_slots,
                input_frames,
            ),
        )

        x = x.reshape(batch, channels * self.output_frequency_slots, input_frames)

        x = self.frequency_projection(x)
        x = self.frequency_norm(x)
        x = self.output_activation(x)

        # This is now a latent feature tensor, so zero padding is
        # appropriate. The CQT-floor padding is only used while the
        # tensor remains in normalized CQT-like feature space.
        x = F.pad(
            x,
            (
                self.output_temporal_padding,
                self.output_temporal_padding,
            ),
            mode="constant",
            value=0.0,
        )

        x = self.temporal_projection(x)

        expected_shape = (batch, self.out_channels, input_frames)

        if x.shape != expected_shape:
            raise RuntimeError(
                "Unexpected encoder output "
                f"shape: expected "
                f"{expected_shape}, got "
                f"{tuple(x.shape)}."
            )

        return x


