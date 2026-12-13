from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from vocoder.src.nes_vocoder.losses.components.metrics import generator_loss_metrics, discriminator_loss_metrics
from vocoder.src.nes_vocoder.losses.objective import VocoderLossBundle, compute_vocoder_generator_loss, \
    family_balanced_discriminator_loss, discriminator_family_losses
from vocoder.src.nes_vocoder.training.logging import (
    discriminator_branch_metrics,
    discriminator_health_metrics, waveform_diagnostic_metrics, rms_embedding_metrics, film_metrics,
)
from vocoder.src.nes_vocoder.models.generator import GeneratorForwardOutput
from vocoder.src.nes_vocoder.training.metric_schedule import MetricCollectionSchedule
from vocoder.src.nes_vocoder.training.supervision import build_extended_supervision


@dataclass
class VocoderModels:
    generator: nn.Module
    discriminator: nn.Module


@dataclass
class VocoderOptimizers:
    generator: torch.optim.Optimizer
    discriminator: torch.optim.Optimizer


@dataclass
class VocoderMicroStepResult:
    losses: dict[str, torch.Tensor | float]
    batch_size: int


def set_requires_grad(model: nn.Module, requires_grad: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = requires_grad


def zero_vocoder_gradients(
    optimizers: VocoderOptimizers,
) -> None:
    optimizers.generator.zero_grad(
        set_to_none=True
    )

    optimizers.discriminator.zero_grad(
        set_to_none=True
    )


def require_finite(name: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor.detach())):
        raise FloatingPointError(
            f"Non-finite tensor detected: {name}"
        )


def vocoder_train_micro_step(
        *,
        batch: dict,
        models: VocoderModels,
        loss_bundle: VocoderLossBundle,
        device: torch.device,
        use_amp: bool = False,
        scaler: torch.amp.GradScaler | None = None,
        dtype: str,
        loss_divisor: int,
        metric_schedule: MetricCollectionSchedule,
) -> VocoderMicroStepResult:
    if loss_divisor < 1:
        raise ValueError(f"loss_divisor must be >= 1, got {loss_divisor}")

    generator = models.generator
    discriminator = models.discriminator

    cqt = batch["cqt_extended"].to(device, non_blocking=True)
    rms_envelope = batch["rms_envelope_extended"].to(device, non_blocking=True)
    real_audio = batch["audio"].to(device, non_blocking=True)
    real_audio_extended = batch["audio_extended"].to(device, non_blocking=True)
    supervision_start_sample = batch["supervision_start_sample"]
    supervision_end_sample = batch["supervision_end_sample"]
    context_frames = int(batch["generator_context_frames"][0])

    collect_model = metric_schedule.model
    collect_detailed = metric_schedule.detailed
    request_generator_diagnostics = collect_detailed or collect_model

    autocast_dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    autocast_enabled = (use_amp and device.type == "cuda")

    #--------------------------------------------------------
    # Discriminator Backwards Pass
    #--------------------------------------------------------
    with torch.amp.autocast(
        device_type=device.type,
        enabled=autocast_enabled,
        dtype=autocast_dtype,
    ):
        with torch.no_grad():
            fake_audio_for_d = generator(cqt, rms_envelope, context_frames=context_frames)

        discriminator_outputs_d = discriminator(
            real_audio.float(),
            fake=fake_audio_for_d.detach().float(),
        )

        discriminator_losses = family_balanced_discriminator_loss(discriminator_outputs_d)

        loss_d_total = discriminator_losses.total
        loss_d_backward = loss_d_total / loss_divisor

    require_finite("loss_d_backward", loss_d_backward)

    if scaler is not None and use_amp:
        scaler.scale(loss_d_backward).backward()
    else:
        loss_d_backward.backward()

    #-------------------------------------------------------------
    # Generator Backwards Pass
    #-------------------------------------------------------------
    set_requires_grad(discriminator, False)

    try:
        with torch.amp.autocast(
            device_type=device.type,
            enabled=autocast_enabled,
            dtype=autocast_dtype,
        ):
            generator_output = generator(
                cqt,
                rms_envelope,
                context_frames=context_frames,
                return_diagnostics=request_generator_diagnostics,
            )

            pre_tanh_for_g: torch.Tensor | None = None
            rms_diag = None
            film_diag = None

            if request_generator_diagnostics:
                if not isinstance(generator_output, GeneratorForwardOutput):
                    raise RuntimeError(
                        "Expected GeneratorForwardOutput."
                    )

                fake_audio_for_g = generator_output.audio
                pre_tanh_for_g = generator_output.pre_tanh
                rms_diag = generator_output.rms_embedding
                film_diag = generator_output.decoder_film

            else:
                if not isinstance(generator_output, torch.Tensor):
                    raise RuntimeError(
                        "Expected waveform tensor."
                    )

                fake_audio_for_g = generator_output

            extended_supervision = build_extended_supervision(
                prediction=fake_audio_for_g,
                target=real_audio,
                extended_target=real_audio_extended,
                start_sample=supervision_start_sample,
                end_sample=supervision_end_sample,
            )

            discriminator_outputs_g = discriminator(
                real_audio.float(),
                fake=fake_audio_for_g.float(),
            )

            generator_losses = compute_vocoder_generator_loss(
                discriminator_outputs=discriminator_outputs_g,
                fake_audio=fake_audio_for_g.float(),
                real_audio=real_audio.float(),
                loss_bundle=loss_bundle,
                spectral_prediction=extended_supervision.prediction,
                spectral_target=extended_supervision.target,
                supervision_start_sample=extended_supervision.start_sample,
                supervision_end_sample=extended_supervision.end_sample,
            )

        generator_backward_loss = generator_losses.total / loss_divisor

        require_finite("generator_backward_loss", generator_backward_loss)

        if scaler is not None and use_amp:
            scaler.scale(generator_backward_loss).backward()
        else:
            generator_backward_loss.backward()
    finally:
        set_requires_grad(discriminator, True)

    losses = generator_loss_metrics(generator_losses)

    losses.update(discriminator_loss_metrics(discriminator_losses))

    if collect_detailed:
        if pre_tanh_for_g is None:
            raise RuntimeError(
                "Detailed waveform diagnostics require "
                "the generator preactivation."
            )

        losses.update(
            waveform_diagnostic_metrics(
                pre_tanh=pre_tanh_for_g,
                prediction=fake_audio_for_g,
                target=real_audio,
                silence_window_size=256,
                silence_rms_threshold=1e-3,
            )
        )

        health_metrics = discriminator_health_metrics(
            discriminator_outputs_d
        )

        health_metrics.update(
            discriminator_branch_metrics(
                discriminator_outputs_d,
                mpd_periods=tuple(
                    discriminator.config.mpd.periods,
                ),
                mrd_resolutions=tuple(
                    discriminator.config.mrd.resolutions
                ),
            )
        )

        losses.update(health_metrics)

    if collect_model:
        losses.update(
            rms_embedding_metrics(
                rms_diag=rms_diag,
            )
        )

        losses.update(
            film_metrics(
                film_diag=film_diag,
            )
        )

    losses["supervision/context_samples"] = float(
        extended_supervision.start_sample
    )

    losses["supervision/center_samples"] = float(
        extended_supervision.end_sample
        - extended_supervision.start_sample
    )

    losses["supervision/extended_samples"] = float(
        extended_supervision.target.shape[-1]
    )

    return VocoderMicroStepResult(losses=losses, batch_size=int(cqt.shape[0]))


def gradients_are_finite(
    module: nn.Module,
) -> bool:
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]

    if not gradients:
        return True

    device = gradients[0].device

    finite = torch.ones((), device=device, dtype=torch.bool)

    for gradient in gradients:
        finite = finite & torch.isfinite(gradient).all()

    return bool(finite.item())



def finish_vocoder_optimizer_step(
    *,
    models: VocoderModels,
    optimizers: VocoderOptimizers,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    grad_clip_generator: float | None = None,
    grad_clip_discriminator: float | None = None,
) -> dict[str, torch.Tensor | float | None]:

    generator_grad_norm: torch.Tensor | float = 0.0
    discriminator_grad_norm: torch.Tensor | float = 0.0

    amp_enabled = scaler is not None and use_amp

    if amp_enabled:
        scaler.unscale_(optimizers.generator)
        scaler.unscale_(optimizers.discriminator)

    generator_finite = gradients_are_finite(models.generator)
    discriminator_finite = gradients_are_finite(models.discriminator)
    gradients_finite = generator_finite and discriminator_finite

    if not gradients_finite:
        # Keep the GAN pair synchronized: neither optimizer steps.
        if amp_enabled:
            # unscale_() registered the overflow state, so update() can
            # reduce the scale even though scaler.step() is not called.
            scaler.update()

        optimizers.discriminator.zero_grad(set_to_none=True)
        optimizers.generator.zero_grad(set_to_none=True)

        return {
            "grad_norm_generator": None,
            "grad_norm_discriminator": None,
            "optimizer_step_skipped": 1.0,
            "generator_grad_finite": float(generator_finite),
            "discriminator_grad_finite": float(discriminator_finite),
            "amp_scale": (
                float(scaler.get_scale()) if amp_enabled else None
            ),
        }

    conv_post = getattr(
        models.generator,
        "conv_post",
        None,
    )

    conv_post_bias_grad_norm = None
    conv_post_grad_norm = None

    if conv_post is not None:
        conv_post_bias_grad_norm = (
            parameter_gradient_norm(
                getattr(
                    conv_post,
                    "bias",
                    None,
                )
            )
        )

        conv_post_grad_norm = (
            module_parameter_gradient_norm(
                models.generator.conv_post
            )
        )

    if grad_clip_generator is not None:
        generator_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            models.generator.parameters(),
            max_norm=grad_clip_generator,
            error_if_nonfinite=True,
        )
        generator_grad_norm = generator_grad_norm_tensor.detach()

    if grad_clip_discriminator is not None:
        discriminator_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            models.discriminator.parameters(),
            max_norm=grad_clip_discriminator,
            error_if_nonfinite=True,
        )
        discriminator_grad_norm = discriminator_grad_norm_tensor.detach()

    if amp_enabled:
        scaler.step(optimizers.discriminator)
        scaler.step(optimizers.generator)
        scaler.update()
    else:
        optimizers.discriminator.step()
        optimizers.generator.step()

    optimizers.discriminator.zero_grad(set_to_none=True)
    optimizers.generator.zero_grad(set_to_none=True)

    return {
        "grad_norm_generator": generator_grad_norm,
        "grad_norm_discriminator": discriminator_grad_norm,
        "grad_norm_generator_conv_post": conv_post_grad_norm,
        "grad_norm_generator_conv_post_bias": conv_post_bias_grad_norm,
        "optimizer_step_skipped": 0.0,
        "generator_grad_finite": 1.0,
        "discriminator_grad_finite": 1.0,
        "amp_scale": float(scaler.get_scale()) if amp_enabled else None,
    }


def vocoder_train_step(
    *,
    batch: dict,
    models: VocoderModels,
    optimizers: VocoderOptimizers,
    loss_bundle: VocoderLossBundle,
    device: torch.device,
    use_amp: bool,
    scaler: torch.amp.GradScaler | None,
    dtype: str,
    grad_clip_generator: float | None,
    grad_clip_discriminator: float | None,
    metric_schedule: MetricCollectionSchedule,
) -> VocoderMicroStepResult:
    zero_vocoder_gradients(optimizers)

    micro_result = vocoder_train_micro_step(
        batch=batch,
        models=models,
        loss_bundle=loss_bundle,
        device=device,
        use_amp=use_amp,
        scaler=scaler,
        dtype=dtype,
        loss_divisor=1,
        metric_schedule=metric_schedule,
    )

    gradient_metrics = (
        finish_vocoder_optimizer_step(
            models=models,
            optimizers=optimizers,
            scaler=scaler,
            use_amp=use_amp,
            grad_clip_generator=(
                grad_clip_generator
            ),
            grad_clip_discriminator=(
                grad_clip_discriminator
            ),
        )
    )

    losses = dict(micro_result.losses)

    for name, value in gradient_metrics.items():
        if value is not None:
            losses[name] = value.detach() if isinstance(value, torch.Tensor) else float(value)

    return VocoderMicroStepResult(
        losses=losses,
        batch_size=micro_result.batch_size,
    )

def parameter_gradient_norm(
    parameter: torch.Tensor | None,
) -> torch.Tensor | None:
    if parameter is None:
        return None

    if parameter.grad is None:
        return None

    gradient = parameter.grad.detach().float()

    return gradient.norm()

def module_parameter_gradient_norm(
    module: nn.Module,
) -> torch.Tensor | None:
    squared_norm: torch.Tensor | None = None

    for parameter in module.parameters():
        if parameter.grad is None:
            continue

        gradient = parameter.grad.detach().float()
        contribution = gradient.square().sum()

        if squared_norm is None:
            squared_norm = contribution
        else:
            squared_norm = squared_norm + contribution

    if squared_norm is None:
        return None

    return squared_norm.sqrt()


