from __future__ import annotations

from dataclasses import asdict
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import json
import shutil
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.src.chiptune_shared.nn.blocks.convnext import ConvNeXtContextBlock1d, MultiKernelConvNeXtContextBlock1d
from shared.src.chiptune_shared.nn.blocks.featurewise_linear_modulation import BoundedFiLMOutput
from shared.src.chiptune_shared.nn.blocks.global_response_norm import GlobalResponseNorm1d
from shared.src.chiptune_shared.nn.blocks.temporal_attention import RoPETemporalSelfAttention1d
from vocoder.src.nes_vocoder.config.schema import VocoderExperimentConfig
from typing import TYPE_CHECKING

from vocoder.src.nes_vocoder.models.blocks.rms_embedding import RMSEnvelopeEmbeddingOutput

if TYPE_CHECKING:
    from vocoder.src.nes_vocoder.training.context import (
        RunPaths,
        TrainingState,
    )



def save_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def save_config_snapshot(
    *,
    config: VocoderExperimentConfig,
    source_path: Path,
    paths: RunPaths,
) -> None:
    save_json(
        paths.resolved_config_path,
        asdict(config),
    )

    shutil.copy2(
        source_path,
        paths.source_config_path,
    )


def write_status(
    *,
    paths: RunPaths,
    state: TrainingState,
    losses: dict[str, float],
) -> None:
    save_json(
        paths.status_path,
        {
            "epoch": state.epoch,
            "global_step": state.global_step,
            "micro_step": state.micro_step,
            "segments_seen": state.segments_seen,
            "audio_samples_seen": state.audio_samples_seen,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "losses": losses,
            "latest_checkpoint": state.latest_checkpoint,
            "latest_preview": state.latest_preview,
        },
    )


def summarize_output_tensors(
    outputs: Sequence[torch.Tensor],
) -> dict[str, torch.Tensor]:
    if not outputs:
        return {}

    values = torch.cat(
        [
            output.detach().float().reshape(-1)
            for output in outputs
        ]
    )

    sigmoid_values = torch.sigmoid(values)

    return {
        "score_mean": values.mean(),
        "score_std": values.std(unbiased=False),
        "score_min": values.min(),
        "score_max": values.max(),
        "sigmoid_mean": sigmoid_values.mean(),
        "sigmoid_std": sigmoid_values.std(unbiased=False),
    }


def discriminator_health_metrics(
    outputs: dict[str, list],
) -> dict[str, torch.Tensor]:
    metrics: dict[str, torch.Tensor] = {}

    for family in ("combined", "mpd", "msd", "mrd"):
        if family == "combined":
            real_outputs = outputs["real_outputs"]
            fake_outputs = outputs["fake_outputs"]
        else:
            real_outputs = outputs[
                f"{family}_real_outputs"
            ]
            fake_outputs = outputs[
                f"{family}_fake_outputs"
            ]

        for domain, tensors in (
            ("real", real_outputs),
            ("fake", fake_outputs),
        ):
            statistics = summarize_output_tensors(
                tensors
            )

            for statistic, value in statistics.items():
                metrics[
                    "discriminator_health/"
                    f"{family}/{domain}_{statistic}"
                ] = value

    return metrics


def discriminator_branch_metrics(
    outputs: dict[str, list],
    *,
    mpd_periods: tuple[int, ...],
    mrd_resolutions: tuple[
        tuple[int, int, int],
        ...,
    ],
) -> dict[str, torch.Tensor]:
    metrics: dict[str, torch.Tensor] = {}

    mpd_real_outputs = outputs["mpd_real_outputs"]
    mpd_fake_outputs = outputs["mpd_fake_outputs"]

    if len(mpd_periods) != len(mpd_real_outputs):
        raise RuntimeError(
            "MPD branch metadata does not match realized " 
            "discriminator outputs: " 
            f"periods={len(mpd_periods)}, " 
            f"real_outputs={len(mpd_real_outputs)}."
        )

    if len(mpd_real_outputs) != len(mpd_fake_outputs):
        raise RuntimeError("MPD real and fake branch counts differ.")

    mrd_real_outputs = outputs["mrd_real_outputs"]
    mrd_fake_outputs = outputs["mrd_fake_outputs"]

    if len(mrd_resolutions) != len(mrd_real_outputs):
        raise RuntimeError(
            "MRD branch metadata does not match realized " 
            "discriminator outputs: " 
            f"resolutions={len(mrd_resolutions)}, " 
            f"real_outputs={len(mrd_real_outputs)}."
        )

    if len(mrd_real_outputs) != len(mrd_fake_outputs):
        raise RuntimeError("MRD real and fake branch counts differ.")

    branch_groups = (
        (
            "mpd",
            [f"period_{period}" for period in mpd_periods],
        ),
        (
            "msd",
            [f"scale_{index}" for index in range(len(outputs["msd_real_outputs"]))],
        ),
        (
            "mrd",
            [f"fft_{fft}_hop_{hop}" for fft, hop, _ in mrd_resolutions],
        ),
    )

    for family, branch_names in branch_groups:
        real_outputs = outputs[f"{family}_real_outputs"]
        fake_outputs = outputs[f"{family}_fake_outputs"]

        for branch_name, real, fake in zip(
            branch_names,
            real_outputs,
            fake_outputs,
        ):
            real_values = real.detach().float().reshape(-1)
            fake_values = fake.detach().float().reshape(-1)

            prefix = f"discriminator_health/{family}/{branch_name}"

            metrics[f"{prefix}/real_score_mean"] = real_values.mean()
            metrics[f"{prefix}/fake_score_mean"] = fake_values.mean()
            metrics[f"{prefix}/real_sigmoid_mean"] = torch.sigmoid(real_values).mean()
            metrics[f"{prefix}/fake_sigmoid_mean"] = torch.sigmoid(fake_values).mean()

    return metrics


def collect_context_parameter_metrics(
    generator: nn.Module,
) -> dict[str, torch.Tensor]:
    metrics: dict[str, torch.Tensor] = {}

    convnext_index = 0
    attention_index = 0
    grn_index = 0

    for module in generator.modules():
        if isinstance(
            module,
            (ConvNeXtContextBlock1d, MultiKernelConvNeXtContextBlock1d),
        ):
            scale = module.layer_scale.detach().float()

            prefix = f"context/convnext_{convnext_index:02d}"

            metrics[f"{prefix}/layer_scale_mean"] = scale.mean()
            metrics[f"{prefix}/layer_scale_mean_abs"] = scale.abs().mean()
            metrics[f"{prefix}/layer_scale_max_abs"] = scale.abs().max()

            convnext_index += 1

        elif isinstance(module, RoPETemporalSelfAttention1d):
            scale = module.layer_scale.detach().float()

            prefix = f"context/attention_{attention_index:02d}"

            metrics[f"{prefix}/layer_scale_mean"] = scale.mean()
            metrics[f"{prefix}/layer_scale_mean_abs"] = scale.abs().mean()
            metrics[f"{prefix}/layer_scale_max_abs"] = scale.abs().max()

            attention_index += 1

        elif isinstance(module, GlobalResponseNorm1d):
            gamma = module.gamma.detach().float()
            beta = module.beta.detach().float()

            prefix = f"context/grn_{grn_index:02d}"

            metrics[f"{prefix}/gamma_mean_abs"] = gamma.abs().mean()
            metrics[f"{prefix}/gamma_max_abs"] = gamma.abs().max()
            metrics[f"{prefix}/beta_mean_abs"] = beta.abs().mean()

            grn_index += 1

    return metrics


def write_model_structure(
    *,
    generator: nn.Module,
    discriminator: nn.Module,
    output_path: Path,
) -> None:
    generator_parameters = sum(
        parameter.numel()
        for parameter in generator.parameters()
    )

    discriminator_parameters = sum(
        parameter.numel()
        for parameter in discriminator.parameters()
    )

    text = (
        "GENERATOR\n"
        "=========\n"
        f"Parameters: {generator_parameters:,}\n\n"
        f"{generator}\n\n"
        "DISCRIMINATOR\n"
        "=============\n"
        f"Parameters: {discriminator_parameters:,}\n\n"
        f"{discriminator}\n"
    )

    output_path.write_text(
        text,
        encoding="utf-8",
    )


def module_type_counts(
    module: nn.Module,
) -> dict[str, int]:
    return dict(
        sorted(
            Counter(
                type(child).__name__
                for child in module.modules()
            ).items()
        )
    )


def write_model_manifest(
    *,
    generator: nn.Module,
    discriminator: nn.Module,
    output_path: Path,
) -> dict:
    manifest = {
        "generator": {
            "parameter_count": sum(
                parameter.numel()
                for parameter
                in generator.parameters()
            ),
            "module_type_counts": (
                module_type_counts(generator)
            ),
        },
        "discriminator": {
            "parameter_count": sum(
                parameter.numel()
                for parameter
                in discriminator.parameters()
            ),
            "module_type_counts": (
                module_type_counts(discriminator)
            ),
        },
    }

    save_json(output_path, manifest)

    return manifest


def write_torchinfo_generator_summary(
    *,
    generator: nn.Module,
    output_path: Path,
    cqt_bins: int,
    segment_frames: int,
    device: torch.device,
    context_frames: int = 0,
) -> str:
    from torchinfo import summary

    was_training = generator.training
    generator.eval()

    try:
        result = summary(
            generator,
            input_size=[(1, cqt_bins, segment_frames), (1, 1, segment_frames)],
            device=str(device),
            depth=7,
            col_names=(
                "input_size",
                "output_size",
                "num_params",
                "trainable",
                "mult_adds",
            ),
            verbose=0,
            context_frames=context_frames,
        )

        text = str(result)

        output_path.write_text(
            text,
            encoding="utf-8",
        )

        return text
    finally:
        generator.train(was_training)


def waveform_diagnostic_metrics(
    *,
    pre_tanh: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    silence_window_size: int = 256,
    silence_rms_threshold: float = 1e-3,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    pre = pre_tanh.detach().float()
    pred = prediction.detach().float()
    real = target.detach().float()

    pre_abs = pre.abs()
    pred_abs = pred.abs()

    tanh_derivative = (1.0 - pred.square()).clamp_min(0.0)

    pred_rms = torch.sqrt(pred.square().mean() + eps)
    target_rms = torch.sqrt(real.square().mean() + eps)

    pred_peak = pred_abs.amax()
    target_peak = real.abs().amax()

    target_local_rms = torch.sqrt(
        F.avg_pool1d(
            real.square(),
            kernel_size=silence_window_size,
            stride=1,
            padding=silence_window_size // 2,
            count_include_pad=False,
        )[..., :real.shape[-1]]
        + eps
    )

    silence_mask = target_local_rms <= silence_rms_threshold
    silence_fraction = silence_mask.float().mean()
    silence_weights = silence_mask.float()
    silence_count = silence_weights.sum()
    safe_silence_count = silence_count.clamp_min(1.0)
    silence_pre_mean = (pre * silence_weights).sum() / safe_silence_count
    silence_output_mean = (pred * silence_weights).sum() / safe_silence_count
    silence_output_rms = torch.sqrt((pred.square() * silence_weights).sum() / safe_silence_count + eps)
    silence_negative_rail = ((pred <= -0.99).float() * silence_weights).sum() / safe_silence_count
    silence_positive_rail = ((pred >= 0.99).float() * silence_weights).sum() / safe_silence_count
    silence_pre_min = torch.where(silence_mask, pre, torch.inf).amin()
    silence_pre_max = torch.where(silence_mask, pre, -torch.inf).amax()

    has_silence = silence_count > 0
    silence_pre_min = torch.where(has_silence, silence_pre_min, pre.new_zeros(()))
    silence_pre_max = torch.where(has_silence, silence_pre_max, pre.new_zeros(()))
    silence_output_rms = torch.where(has_silence, silence_output_rms, pred.new_zeros(()))

    return {
        "generator_output/rms": pred_rms,
        "generator_output/target_rms": target_rms,
        "generator_output/rms_ratio": pred_rms / target_rms.clamp_min(eps),
        "generator_output/peak": pred_peak,
        "generator_output/target_peak": target_peak,
        "generator_output/peak_ratio": pred_peak / target_peak.clamp_min(eps),
        "generator_output/mean": pred.mean(),
        "generator_output/target_mean": real.mean(),
        "generator_output/std": pred.std(unbiased=False),

        "tanh/pre_abs_mean": pre_abs.mean(),
        "tanh/pre_abs_p95": torch.quantile(pre_abs.flatten(),0.95,),
        "tanh/pre_abs_p99": torch.quantile(pre_abs.flatten(),0.99,),
        "tanh/pre_abs_max": pre_abs.amax(),
        "tanh/pre_mean": pre.mean(),

        "tanh/output_ge_090": (pred_abs >= 0.90).float().mean(),
        "tanh/output_ge_095": (pred_abs >= 0.95).float().mean(),
        "tanh/output_ge_099": (pred_abs >= 0.99).float().mean(),
        "tanh/output_ge_0999": (pred_abs >= 0.999).float().mean(),
        "tanh/positive_ge_099": (pred >= 0.99).float().mean(),
        "tanh/negative_le_m099": (pred <= -0.99).float().mean(),
        "tanh/derivative_mean": tanh_derivative.mean(),
        "tanh/derivative_lt_01": (tanh_derivative < 0.1).float().mean(),
        "tanh/derivative_lt_001": (tanh_derivative < 0.01).float().mean(),

        "silence/target_fraction": silence_fraction,
        "silence/pre_tanh_mean": silence_pre_mean,
        "silence/pre_tanh_min": silence_pre_min,
        "silence/pre_tanh_max": silence_pre_max,
        "silence/output_mean": silence_output_mean,
        "silence/output_rms": silence_output_rms,
        "silence/output_negative_rail": silence_negative_rail,
        "silence/output_positive_rail": silence_positive_rail,
    }


def rms_embedding_metrics(
        rms_diag: RMSEnvelopeEmbeddingOutput | None
) -> dict[str, torch.Tensor]:
    metrics: dict[str, torch.Tensor] = {}

    if rms_diag is not None:
        metrics.update({
            "rms_embedding/activity_mean": rms_diag.activity_mean.detach(),
            "rms_embedding/silence_fraction": rms_diag.silence_fraction.detach(),
            "rms_embedding/embedding_mean": rms_diag.embedding_mean.detach(),
            "rms_embedding/embedding_rms": rms_diag.embedding_rms.detach(),
            "rms_embedding/embedding_max_abs": rms_diag.embedding_max_abs.detach(),
            "rms_embedding/to_cqt_ratio": rms_diag.to_cqt_ratio.detach(),
        })

    return metrics


def film_metrics(
    film_diag: list[BoundedFiLMOutput | None] | None,
) -> dict[str, torch.Tensor | float]:
    metrics: dict[str, torch.Tensor | float] = {}

    if film_diag is None:
        return metrics

    for idx, film in enumerate(film_diag):
        if film is None:
            continue

        prefix = f"decoder_film/layer_{idx}"

        zero = film.scale_delta_mean.detach().new_zeros(())

        metrics.update({
            f"{prefix}/scale_delta_mean": film.scale_delta_mean.detach(),
            f"{prefix}/scale_delta_max_abs": film.scale_delta_max_abs.detach(),
            f"{prefix}/shift_mean": film.shift_mean.detach() if film.shift_mean is not None else zero,
            f"{prefix}/shift_max_abs": film.shift_max_abs.detach() if film.shift_max_abs is not None else zero,
            f"{prefix}/modulation_ratio": film.modulation_ratio.detach(),
        })

    return metrics


def augmentation_metrics(
    microbatches: Sequence[dict[str, Any]],
) -> dict[str, torch.Tensor]:
    if not microbatches:
        return {}

    total_samples = 0

    gain_applied_sum = torch.zeros(())
    gain_limited_sum = torch.zeros(())
    requested_gain_db_sum = torch.zeros(())
    applied_gain_db_sum = torch.zeros(())

    noise_applied_sum = torch.zeros(())
    noise_rms_sum = torch.zeros(())
    noise_max_abs = torch.zeros(())

    for batch in microbatches:
        gain_applied = torch.as_tensor(
            batch["augmentation_gain_applied"],
            dtype=torch.float32,
        ).reshape(-1)

        batch_size = int(gain_applied.numel())

        total_samples += batch_size
        gain_applied_sum += gain_applied.sum()

        gain_limited_sum += torch.as_tensor(
            batch["augmentation_gain_limited"],
            dtype=torch.float32,
        ).sum()

        requested_gain_db_sum += torch.as_tensor(
            batch["augmentation_requested_gain_db"],
            dtype=torch.float32,
        ).sum()

        applied_gain_db_sum += torch.as_tensor(
            batch["augmentation_applied_gain_db"],
            dtype=torch.float32,
        ).sum()

        noise_applied_sum += torch.as_tensor(
            batch["augmentation_cqt_noise_applied"],
            dtype=torch.float32,
        ).sum()

        noise_rms_sum += torch.as_tensor(
            batch["augmentation_cqt_noise_rms"],
            dtype=torch.float32,
        ).sum()

        noise_max_abs = torch.maximum(
            noise_max_abs,
            torch.as_tensor(
                batch["augmentation_cqt_noise_max_abs"],
                dtype=torch.float32,
            ).amax(),
        )

    if total_samples == 0:
        return {}

    denominator = float(total_samples)

    return {
        "augmentation/gain_applied_fraction": gain_applied_sum / denominator,
        "augmentation/gain_limited_fraction": gain_limited_sum / denominator,
        "augmentation/requested_gain_db_mean": requested_gain_db_sum / denominator,
        "augmentation/applied_gain_db_mean": applied_gain_db_sum / denominator,
        "augmentation/cqt_noise_applied_fraction": noise_applied_sum / denominator,
        "augmentation/cqt_noise_rms_mean": noise_rms_sum / denominator,
        "augmentation/cqt_noise_max_abs": noise_max_abs,
    }



def collect_generator_output_parameter_metrics(
    generator: nn.Module,
) -> dict[str, torch.Tensor | float]:
    conv_post = getattr(generator, "conv_post", None)

    if conv_post is None:
        return {}

    weight = conv_post.weight.detach().float()

    metrics = {
        "generator_output_layer/"
        "weight_norm": weight.norm(),
        "generator_output_layer/"
        "weight_mean_abs": weight.abs().mean(),
        "generator_output_layer/"
        "weight_max_abs": weight.abs().max(),
    }

    bias = getattr(conv_post, "bias", None)

    if bias is not None:
        bias_detached = bias.detach().float()

        metrics.update({
            "generator_output_layer/"
            "bias_mean": bias_detached.mean(),
            "generator_output_layer/"
            "bias_min": bias_detached.min(),
            "generator_output_layer/"
            "bias_max": bias_detached.max(),
            "generator_output_layer/"
            "bias_trainable": bias.requires_grad,
        })

    return metrics


SAMPLING_MODES = (
    "random",
    "active_to_silent",
    "silent_to_active",
    "silence_rich",
)


def sampling_metrics(
    microbatches: Sequence[
        dict[str, Any]
    ],
) -> dict[str, torch.Tensor | float]:
    """
    Aggregate dataset-sampling diagnostics over every
    microbatch used in one optimizer update.

    Metrics are weighted by samples, not by microbatches.
    This matters if the final accumulation window contains
    a smaller microbatch.
    """
    if not microbatches:
        return {}

    requested_counts = {mode: 0 for mode in SAMPLING_MODES}
    realized_counts = {mode: 0 for mode in SAMPLING_MODES}

    unknown_requested = 0
    unknown_realized = 0

    total_samples = 0
    fallback_sum = 0.0
    silence_fraction_sum = 0.0

    for batch_index, batch in enumerate(microbatches):
        realized_modes = _string_batch_values(
            batch.get("sampling_mode"),
            name="sampling_mode",
            batch_index=batch_index,
        )

        requested_modes = _string_batch_values(
            batch.get("sampling_requested_mode"),
            name="sampling_requested_mode",
            batch_index=batch_index,
        )

        if len(realized_modes) != len(requested_modes):
            raise RuntimeError(
                "Sampling mode batch lengths differ "
                f"in microbatch {batch_index}: "
                f"realized={len(realized_modes)}, "
                f"requested={len(requested_modes)}."
            )

        batch_size = len(realized_modes)

        if batch_size == 0:
            continue

        fallback = _numeric_batch_values(
            batch.get("sampling_fallback"),
            expected_size=batch_size,
            name="sampling_fallback",
            batch_index=batch_index,
        )

        silence_fraction = _numeric_batch_values(
            batch.get("silence_fraction"),
            expected_size=batch_size,
            name="silence_fraction",
            batch_index=batch_index,
        )

        total_samples += batch_size

        fallback_sum += fallback.sum().detach()

        silence_fraction_sum += silence_fraction.sum().detach()

        for mode in requested_modes:
            if mode in requested_counts:
                requested_counts[mode] += 1
            else:
                unknown_requested += 1

        for mode in realized_modes:
            if mode in realized_counts:
                realized_counts[mode] += 1
            else:
                unknown_realized += 1

    if total_samples == 0:
        return {}

    denominator = float(total_samples)

    metrics: dict[str, torch.Tensor | float] = {
        "sampling/sample_count": denominator,
        "sampling/fallback_fraction": fallback_sum / denominator,
        "sampling/silence_fraction_mean": silence_fraction_sum / denominator,
        "sampling/unknown_requested_fraction": unknown_requested / denominator,
        "sampling/unknown_realized_fraction": unknown_realized / denominator,
    }

    for mode in SAMPLING_MODES:
        metrics[f"sampling/requested_{mode}_fraction"] = requested_counts[mode] / denominator
        metrics[f"sampling/realized_{mode}_fraction"] = realized_counts[mode] / denominator

    return metrics


def _string_batch_values(
    value: Any,
    *,
    name: str,
    batch_index: int,
) -> list[str]:
    if value is None:
        raise KeyError(
            f"Microbatch {batch_index} is "
            f"missing {name!r}."
        )

    if isinstance(value, str):
        return [value]

    if isinstance(value, Sequence):
        return [str(item) for item in value]

    raise TypeError(
        f"Expected {name} to be a string "
        "or sequence of strings in "
        f"microbatch {batch_index}, got "
        f"{type(value).__name__}."
    )


def _numeric_batch_values(
    value: Any,
    *,
    expected_size: int,
    name: str,
    batch_index: int,
) -> torch.Tensor:
    if value is None:
        raise KeyError(
            f"Microbatch {batch_index} is "
            f"missing {name!r}."
        )

    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)

    if tensor.numel() == 1:
        tensor = tensor.repeat(expected_size)

    if tensor.numel() != expected_size:
        raise RuntimeError(
            f"{name} has {tensor.numel()} values "
            f"in microbatch {batch_index}, "
            f"expected {expected_size}."
        )

    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(
            f"{name} contains non-finite "
            f"values in microbatch {batch_index}."
        )

    return tensor


