from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from shared.src.chiptune_shared.cqt.features import load_audio
from vocoder.src.nes_vocoder.config.schema import VocoderWindowSamplingConfig, VocoderAugmentationConfig


@dataclass(frozen=True)
class WindowCandidates:
    # Boundary frame positions, not window starts.
    active_to_silent: torch.Tensor
    silent_to_active: torch.Tensor
    # Actual valid window starts.
    silence_rich_starts: torch.Tensor


@dataclass(frozen=True)
class AugmentationResult:
    cqt: torch.Tensor
    linear_rms: torch.Tensor
    normalized_rms: torch.Tensor
    audio: torch.Tensor

    gain_applied: bool
    requested_gain_db: float
    applied_gain_db: float
    gain_was_limited: bool

    cqt_noise_applied: bool
    white_noise_std: float
    correlated_noise_std: float
    cqt_noise_rms: float
    cqt_noise_max_abs: float


@dataclass(frozen=True)
class ExtendedWaveformWindow:
    audio: torch.Tensor

    supervision_start_sample: int
    supervision_end_sample: int

    left_valid_samples: int
    right_valid_samples: int


def extract_extended_waveform(
    waveform: torch.Tensor,
    *,
    start_sample: int,
    segment_samples: int,
    context_samples: int,
) -> ExtendedWaveformWindow:
    """
    Extract a waveform window with symmetric context.

    Input:
        waveform: [N]

    Output:
        audio:
            [1, segment_samples + 2 * context_samples]

    The central supervised region always begins at context_samples,
    even when the requested context extends beyond track boundaries.

    Missing waveform samples are zero-padded.
    """
    if waveform.ndim != 1:
        raise ValueError(
            "Expected waveform [N], got "
            f"{tuple(waveform.shape)}."
        )

    if start_sample < 0:
        raise ValueError(
            "start_sample must be non-negative."
        )

    if segment_samples <= 0:
        raise ValueError(
            "segment_samples must be positive."
        )

    if context_samples < 0:
        raise ValueError(
            "context_samples must be non-negative."
        )

    total_samples = int(waveform.shape[-1])

    requested_start = start_sample - context_samples
    requested_end = start_sample + segment_samples + context_samples

    actual_start = max(0, min(total_samples, requested_start))
    actual_end = max(actual_start, min(total_samples, requested_end))

    left_padding = actual_start - requested_start
    right_padding = requested_end - actual_end

    audio = waveform[actual_start:actual_end]

    audio = F.pad(
        audio,
        (left_padding, right_padding),
        mode="constant",
        value=0.0,
    )

    expected_length = segment_samples + 2 * context_samples

    if audio.shape[-1] != expected_length:
        raise RuntimeError(
            "Extended waveform length mismatch: "
            f"expected {expected_length}, "
            f"got {audio.shape[-1]}."
        )

    supervision_start = context_samples
    supervision_end = context_samples + segment_samples

    # Count real samples available in the requested context regions.
    left_valid_start = max(0, start_sample - context_samples)
    left_valid_end = min(total_samples, start_sample)

    left_valid = max(0, left_valid_end - left_valid_start)
    right_start = start_sample + segment_samples
    right_valid = max(0, min(total_samples, right_start + context_samples) - right_start)

    return ExtendedWaveformWindow(
        audio=audio.unsqueeze(0),
        supervision_start_sample=supervision_start,
        supervision_end_sample=supervision_end,
        left_valid_samples=left_valid,
        right_valid_samples=right_valid,
    )


def pad_to_length(
    value: torch.Tensor,
    *,
    target_length: int,
    padding_value: float,
) -> torch.Tensor:
    current_length = int(value.shape[-1])
    if current_length >= target_length:
        return value[..., :target_length]
    return F.pad(
        value,
        (0, target_length - current_length),
        value=padding_value,
    )


def stable_split_key(record: dict[str, Any]) -> str:
    value = (
        record.get("id")
        or record.get("source_path")
        or record.get("cache_path")
    )
    if value is None:
        raise KeyError("Cache record lacks id, source_path, and cache_path.")
    return str(value)


def stable_split_value(
    record: dict[str, Any],
    *,
    split_seed: int,
) -> float:
    digest = hashlib.sha1(
        f"{split_seed}:{stable_split_key(record)}".encode("utf-8")
    ).digest()
    integer = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return integer / float(2**64)


def split_cache_records(
    records: Sequence[dict[str, Any]],
    *,
    validation_fraction: float,
    split_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            "validation_fraction must lie strictly between zero and one."
        )

    train_records: list[dict[str, Any]] = []
    validation_records: list[dict[str, Any]] = []

    for record in records:
        if stable_split_value(record, split_seed=split_seed) < validation_fraction:
            validation_records.append(record)
        else:
            train_records.append(record)

    if not train_records:
        raise RuntimeError("Track split produced no training records.")
    if not validation_records:
        raise RuntimeError("Track split produced no validation records.")

    return train_records, validation_records


def write_split_manifest(
    path: Path,
    *,
    train_records: Sequence[dict[str, Any]],
    validation_records: Sequence[dict[str, Any]],
    split_seed: int,
    validation_fraction: float,
) -> None:
    value = {
        "split_seed": split_seed,
        "validation_fraction": validation_fraction,
        "train_ids": sorted(stable_split_key(record) for record in train_records),
        "validation_ids": sorted(
            stable_split_key(record) for record in validation_records
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def stable_transition_indices(
    silent: torch.Tensor,
    *,
    minimum_state_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if silent.ndim != 1:
        raise ValueError(f"Expected silence mask [T], got {tuple(silent.shape)}.")

    total_frames = int(silent.numel())
    active_to_silent: list[int] = []
    silent_to_active: list[int] = []

    for boundary in range(minimum_state_frames, total_frames - minimum_state_frames + 1):
        left = silent[boundary - minimum_state_frames : boundary]
        right = silent[boundary : boundary + minimum_state_frames]

        if not bool(left.any()) and bool(right.all()):
            active_to_silent.append(boundary)
        elif bool(left.all()) and not bool(right.any()):
            silent_to_active.append(boundary)

    return (
        torch.tensor(active_to_silent, dtype=torch.long),
        torch.tensor(silent_to_active, dtype=torch.long),
    )


def build_window_candidates(
    frame_rms: torch.Tensor,
    *,
    segment_frames: int,
    sampling: VocoderWindowSamplingConfig,
) -> WindowCandidates:
    if segment_frames <= 0:
        raise ValueError("segment_frames must be positive.")

    if frame_rms.ndim == 2:
        if frame_rms.shape[0] != 1:
            raise ValueError(
                f"Expected frame RMS [1,T], got {tuple(frame_rms.shape)}."
            )
        frame_rms = frame_rms[0]

    if frame_rms.ndim != 1:
        raise ValueError(f"Expected frame RMS [T], got {tuple(frame_rms.shape)}.")
    if not bool(torch.isfinite(frame_rms).all()):
        raise ValueError("Frame RMS contains non-finite values.")

    total_frames = int(frame_rms.shape[-1])
    empty = torch.empty(0, dtype=torch.long)
    if total_frames == 0:
        return WindowCandidates(empty, empty, empty)

    silent = frame_rms < sampling.silence_rms_threshold

    if total_frames >= 2 * sampling.minimum_state_frames:
        active_to_silent, silent_to_active = stable_transition_indices(
            silent,
            minimum_state_frames=sampling.minimum_state_frames,
        )
    else:
        active_to_silent, silent_to_active = empty, empty

    max_start = max(0, total_frames - segment_frames)

    if total_frames < segment_frames:
        padded_silent_frames = segment_frames - total_frames
        silence_fraction = (
            int(silent.sum().item()) + padded_silent_frames
        ) / float(segment_frames)
        silence_rich_starts = (
            torch.tensor([0], dtype=torch.long)
            if silence_fraction >= sampling.silence_rich_fraction
            else empty
        )
    else:
        window_silence_fraction = F.avg_pool1d(
            silent.float().reshape(1, 1, -1),
            kernel_size=segment_frames,
            stride=1,
        )[0, 0]
        silence_rich_starts = torch.nonzero(
            window_silence_fraction >= sampling.silence_rich_fraction,
            as_tuple=False,
        ).flatten()

    return WindowCandidates(
        # Boundaries remain absolute frame positions.
        active_to_silent=active_to_silent.unique(),
        silent_to_active=silent_to_active.unique(),
        silence_rich_starts=silence_rich_starts.clamp(
            min=0,
            max=max_start,
        ).unique(),
    )


def load_processed_waveform(
    source_path: Path,
    *,
    sample_rate: int,
    metadata: dict[str, Any],
) -> torch.Tensor:
    waveform, _ = load_audio(source_path, sample_rate=sample_rate, mono=True)

    trim_interval = metadata.get("trim_interval_samples")
    if trim_interval is not None:
        if not isinstance(trim_interval, list) or len(trim_interval) != 2:
            raise ValueError(
                "Invalid trim_interval_samples in cache metadata: "
                f"{trim_interval!r}."
            )
        start, end = int(trim_interval[0]), int(trim_interval[1])
        if not 0 <= start <= end <= len(waveform):
            raise ValueError(
                f"Invalid trim interval [{start}, {end}] for waveform "
                f"length {len(waveform)}."
            )
        waveform = waveform[start:end]

    normalization_gain = float(metadata.get("normalization_gain", 1.0))
    if not math.isfinite(normalization_gain):
        raise ValueError("normalization_gain must be finite.")

    waveform = (waveform * normalization_gain).astype(np.float32)
    if not np.isfinite(waveform).all():
        raise RuntimeError("Processed waveform contains non-finite values.")

    processed_stats = metadata.get("processed_stats", {})
    expected_samples = processed_stats.get("num_samples")
    if expected_samples is not None:
        difference = abs(len(waveform) - int(expected_samples))
        if difference > 1:
            raise RuntimeError(
                "Reconstructed waveform length does not match cache metadata: "
                f"{len(waveform)} versus {expected_samples}."
            )

    return torch.from_numpy(waveform)


def linear_rms_to_normalized(
    rms: torch.Tensor,
    *,
    floor_db: float,
    eps: float,
) -> torch.Tensor:
    if floor_db >= 0.0:
        raise ValueError(
            "floor_db must be negative."
        )

    if eps <= 0.0:
        raise ValueError(
            "eps must be positive."
        )

    if not bool(torch.isfinite(rms).all()):
        raise ValueError(
            "RMS tensor contains non-finite "
            "values."
        )

    rms_db = 20.0 * torch.log10(rms.clamp_min(eps))

    rms_db = rms_db.clamp(min=floor_db, max=0.0)

    normalized = 2.0 * ((rms_db - floor_db) / -floor_db) - 1.0

    return normalized.clamp(-1.0,1.0)


def normalized_rms_to_activity(
    normalized_rms: torch.Tensor,
) -> torch.Tensor:
    return ((normalized_rms + 1.0) * 0.5).clamp(0.0,1.0)


def apply_gain_jitter(
    *,
    audio: torch.Tensor,
    linear_rms: torch.Tensor,
    normalized_rms: torch.Tensor,
    config: VocoderAugmentationConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, bool]:
    requested_gain_db = float(
        torch.empty((), dtype=torch.float32).uniform_(config.gain_min_db, config.gain_max_db,).item()
    )

    current_peak = float(audio.detach().float().abs().amax().item())

    applied_gain_db = requested_gain_db

    gain_was_limited = False

    if current_peak > 1e-8:
        maximum_gain = config.gain_max_target_peak / current_peak

        maximum_gain_db = 20.0 * math.log10(maximum_gain)

        if applied_gain_db > maximum_gain_db:
            applied_gain_db = maximum_gain_db

            gain_was_limited = True

    gain = 10.0 ** (applied_gain_db / 20.0)

    augmented_audio = audio * gain

    augmented_linear_rms = linear_rms * gain

    augmented_normalized_rms = linear_rms_to_normalized(
        augmented_linear_rms,
        floor_db=config.rms_floor_db,
        eps=config.rms_eps,
    )

    if not bool(torch.isfinite(augmented_audio).all()):
        raise FloatingPointError(
            "Gain augmentation produced "
            "non-finite audio."
        )

    return (
        augmented_audio,
        augmented_linear_rms,
        augmented_normalized_rms,
        requested_gain_db,
        applied_gain_db,
        gain_was_limited,
    )


def generate_correlated_cqt_noise(
    *,
    frequency_bins: int,
    frames: int,
    frequency_scale: int,
    temporal_scale: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if frequency_bins <= 0:
        raise ValueError(
            "frequency_bins must be positive."
        )

    if frames <= 0:
        raise ValueError(
            "frames must be positive."
        )

    coarse_frequency_bins = max(
        1,
        math.ceil(frequency_bins / frequency_scale),
    )

    coarse_frames = max(
        1,
        math.ceil(frames / temporal_scale),
    )

    coarse_noise = torch.randn(
        1,
        1,
        coarse_frequency_bins,
        coarse_frames,
        dtype=torch.float32,
        device=device,
    )

    noise = F.interpolate(
        coarse_noise,
        size=(frequency_bins,frames),
        mode="bilinear",
        align_corners=False,
    )[0, 0]

    # Normalize after interpolation so the configured standard
    # deviation has a consistent interpretation.
    noise = noise / noise.std(unbiased=False).clamp_min(1e-8)

    return noise.to(dtype=dtype)


def apply_cqt_noise(
    *,
    cqt: torch.Tensor,
    normalized_rms: torch.Tensor,
    config: VocoderAugmentationConfig,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
]:
    if cqt.ndim != 2:
        raise ValueError(
            "Expected CQT segment [F,T], "
            f"got {tuple(cqt.shape)}."
        )

    if normalized_rms.ndim != 2 or normalized_rms.shape[0] != 1:
        raise ValueError(
            "Expected normalized RMS [1,T], "
            f"got {tuple(normalized_rms.shape)}."
        )

    if cqt.shape[-1] != normalized_rms.shape[-1]:
        raise ValueError(
            "CQT and RMS frame counts differ "
            "during augmentation."
        )

    noise = torch.zeros_like(cqt)

    if config.white_noise_std > 0.0:
        white_noise = torch.randn_like(cqt)

        noise = noise + config.white_noise_std * white_noise

    if config.correlated_noise_std > 0.0:
        correlated_noise = generate_correlated_cqt_noise(
            frequency_bins=int(cqt.shape[-2]),
            frames=int(cqt.shape[-1]),
            frequency_scale=config.correlated_frequency_scale,
            temporal_scale=config.correlated_temporal_scale,
            dtype=cqt.dtype,
            device=cqt.device,
        )

        noise = noise + config.correlated_noise_std * correlated_noise

    activity = normalized_rms_to_activity(normalized_rms)

    noise_gate = config.silence_noise_floor + (1.0 - config.silence_noise_floor) * activity

    # [F,T] multiplied by [1,T].
    effective_noise = noise * noise_gate

    augmented_cqt = (cqt + effective_noise).clamp(-1.0,1.0)

    # Clipping means the actual perturbation may be smaller than
    # the proposed noise near the normalized range boundaries.
    applied_noise = augmented_cqt - cqt

    if not bool(torch.isfinite(augmented_cqt).all()):
        raise FloatingPointError(
            "CQT augmentation produced "
            "non-finite values."
        )

    return (
        augmented_cqt,
        applied_noise,
    )


def augment_vocoder_segment(
    *,
    cqt: torch.Tensor,
    linear_rms: torch.Tensor,
    normalized_rms: torch.Tensor,
    audio: torch.Tensor,
    config: VocoderAugmentationConfig,
    audio_extended: torch.Tensor | None = None,
) -> AugmentationResult:
    config.validate()

    # Avoid mutating cached or sliced tensors.
    cqt = cqt.clone()
    linear_rms = linear_rms.clone()
    normalized_rms = normalized_rms.clone()
    audio = audio_extended.clone() if audio_extended is not None else audio.clone()

    gain_applied = False
    requested_gain_db = 0.0
    applied_gain_db = 0.0
    gain_was_limited = False

    if config.gain_probability > 0.0 and float(torch.rand(()).item()) < config.gain_probability:
        (
            audio,
            linear_rms,
            normalized_rms,
            requested_gain_db,
            applied_gain_db,
            gain_was_limited,
        ) = apply_gain_jitter(
            audio=audio,
            linear_rms=linear_rms,
            normalized_rms=normalized_rms,
            config=config,
        )

        gain_applied = True

    cqt_noise_applied = False
    applied_noise = torch.zeros_like(cqt)

    if config.cqt_noise_probability > 0.0 and float(torch.rand(()).item()) < config.cqt_noise_probability:
        cqt, applied_noise = apply_cqt_noise(
            cqt=cqt,
            normalized_rms=normalized_rms,
            config=config,
        )

        cqt_noise_applied = True

    applied_noise_float = applied_noise.detach().float()

    cqt_noise_rms = float(torch.sqrt(applied_noise_float.square().mean() + 1e-12).item())

    cqt_noise_max_abs = float(applied_noise_float.abs().amax().item())

    return AugmentationResult(
        cqt=cqt,
        linear_rms=linear_rms,
        normalized_rms=normalized_rms,
        audio=audio,
        gain_applied=gain_applied,
        requested_gain_db=requested_gain_db,
        applied_gain_db=applied_gain_db,
        gain_was_limited=gain_was_limited,
        cqt_noise_applied=cqt_noise_applied,
        white_noise_std=config.white_noise_std if cqt_noise_applied else 0.0,
        correlated_noise_std=config.correlated_noise_std if cqt_noise_applied else 0.0,
        cqt_noise_rms=cqt_noise_rms,
        cqt_noise_max_abs=cqt_noise_max_abs,
    )


def extract_aligned_window(
    value: torch.Tensor,
    *,
    start: int,
    length: int,
    padding_value: float,
) -> torch.Tensor:
    """
    Extract a window using absolute sequence coordinates.

    Supports negative starts and windows extending beyond
    the available sequence.

    Input:
        [..., T]

    Output:
        [..., length]
    """
    if length <= 0:
        raise ValueError(
            "length must be positive."
        )

    total = int(value.shape[-1])
    end = start + length

    source_start = max(0, min(total, start))
    source_end = max(source_start, min(total, end))

    left_padding = max(0, -start)
    right_padding = max(0, end - total)

    result = value[..., source_start:source_end]

    result = F.pad(
        result,
        (left_padding, right_padding),
        mode="constant",
        value=padding_value,
    )

    if result.shape[-1] != length:
        raise RuntimeError(
            "Aligned window length mismatch: "
            f"expected {length}, "
            f"got {result.shape[-1]}."
        )

    return result

