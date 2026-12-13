from __future__ import annotations

from collections import defaultdict

import torch

from vocoder.src.nes_vocoder.training.context import TrainingRuntime
from vocoder.src.nes_vocoder.training.supervision import (
    build_extended_supervision,
)


@torch.no_grad()
def compute_validation_spectral_metrics(
    *,
    prediction: torch.Tensor,
    target: torch.Tensor,
    batch: dict,
    loss_bundle,
    device: torch.device,
) -> dict[str, float]:
    """
    Compare isolated and context-aware spectral reconstruction.

    The returned metrics are unweighted raw losses.
    """
    prediction = prediction.float()
    target = target.float()

    metrics: dict[str, float] = {}

    # Original isolated MR-STFT.
    isolated_mrstft = loss_bundle.mrstft_loss(
        prediction,
        target,
    )

    metrics["validation/mrstft_isolated"] = float(
        isolated_mrstft.total.detach().item()
    )

    # Original isolated CQT.
    if loss_bundle.cqt_consistency_loss is not None:
        isolated_cqt = (
            loss_bundle.cqt_consistency_loss(
                prediction,
                target,
            )
        )

        metrics["validation/cqt_isolated"] = float(
            isolated_cqt.total.detach().item()
        )

    # Extended waveform supplied by the dataset.
    extended_target = batch[
        "audio_extended"
    ].to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    supervision = build_extended_supervision(
        prediction=prediction,
        target=target,
        extended_target=extended_target,
        start_sample=batch[
            "supervision_start_sample"
        ],
        end_sample=batch[
            "supervision_end_sample"
        ],
    )

    # Context-aware MR-STFT.
    context_mrstft = loss_bundle.mrstft_loss(
        supervision.prediction,
        supervision.target,
        supervision_start_sample=(
            supervision.start_sample
        ),
        supervision_end_sample=(
            supervision.end_sample
        ),
    )

    metrics["validation/mrstft_context"] = float(
        context_mrstft.total.detach().item()
    )

    # Context-aware CQT.
    if loss_bundle.cqt_consistency_loss is not None:
        context_cqt = (
            loss_bundle.cqt_consistency_loss(
                supervision.prediction,
                supervision.target,
                supervision_start_sample=(
                    supervision.start_sample
                ),
                supervision_end_sample=(
                    supervision.end_sample
                ),
            )
        )

        metrics["validation/cqt_context"] = float(
            context_cqt.total.detach().item()
        )

    return metrics


def add_context_comparison_ratio(
    metrics: dict[str, float],
    *,
    name: str,
    eps: float = 1e-8,
) -> None:
    isolated_key = f"validation/{name}_isolated"
    context_key = f"validation/{name}_context"

    if isolated_key not in metrics or context_key not in metrics:
        return

    isolated = metrics[isolated_key]
    context = metrics[context_key]

    metrics[f"validation/{name}_context_ratio"] = context / max(isolated, eps)


@torch.no_grad()
def run_validation(
    *,
    runtime: TrainingRuntime,
    state,
    max_batches: int,
) -> dict[str, float]:
    generator = runtime.components.models.generator
    discriminator = runtime.components.models.discriminator

    generator_was_training = generator.training
    discriminator_was_training = discriminator.training
    generator.eval()
    discriminator.eval()

    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    weighted_sums: dict[str, float] = defaultdict(float)
    sample_counts: dict[str, int] = defaultdict(int)

    processed_batches = 0
    processed_samples = 0

    try:
        for batch_index, batch in enumerate(runtime.validation_loader):
            if batch_index >= max_batches:
                break

            cqt = batch["cqt_extended"].to(runtime.device, non_blocking=True)
            rms_envelope = batch["rms_envelope_extended"].to(
                runtime.device,
                non_blocking=True,
            )
            context_frames = int(batch["generator_context_frames"][0])
            real_audio = batch["audio"].to(
                runtime.device,
                non_blocking=True,
            )

            dtype = runtime.config.amp.dtype
            use_amp = runtime.config.amp.enabled
            device = runtime.device.type
            autocast_dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
            autocast_enabled = (use_amp and device == "cuda")

            with torch.amp.autocast(
                device_type=runtime.device.type,
                dtype=autocast_dtype,
                enabled=(
                    autocast_enabled
                ),
            ):
                output = generator(
                    cqt,
                    rms_envelope,
                    context_frames=context_frames,
                    return_diagnostics=True,
                )

            fake_audio = output.audio

            spectral_metrics = compute_validation_spectral_metrics(
                prediction=fake_audio,
                target=real_audio,
                batch=batch,
                loss_bundle=runtime.components.loss_bundle,
                device=runtime.device,
            )

            batch_metrics = {
                "validation/output_rms": float(
                    torch.sqrt(fake_audio.float().square().mean() + 1e-8)
                    .cpu()
                ),
                "validation/output_mean": float(
                    fake_audio.float().mean().cpu()
                ),
                "validation/negative_rail": float(
                    fake_audio.float().le(-0.99).float().mean().cpu()
                ),
                "validation/positive_rail": float(
                    fake_audio.float().ge(0.99).float().mean().cpu()
                ),
                "validation/l1": float(
                    torch.nn.functional.l1_loss(
                        fake_audio.float(),
                        real_audio.float(),
                    ).cpu()
                ),
            }

            batch_metrics.update(spectral_metrics)

            batch_size = int(real_audio.shape[0])

            processed_batches += 1
            processed_samples += batch_size

            for name, value in batch_metrics.items():
                weighted_sums[name] += float(value) * batch_size
                sample_counts[name] += batch_size

            if output.rms_embedding is not None:
                batch_metrics["validation/rms_to_cqt_ratio"] = float(
                    output.rms_embedding.to_cqt_ratio.cpu()
                )

            for name, value in batch_metrics.items():
                sums[name] += value
                counts[name] += 1

        means = {
            name: weighted_sums[name] / sample_counts[name]
            for name in weighted_sums
            if sample_counts[name] > 0
        }

        means["validation/batches"] = float(processed_batches)
        means["validation/samples"] = float(processed_samples)

        add_context_comparison_ratio(means, name="mrstft")
        add_context_comparison_ratio(means, name="cqt")

        if runtime.writer is not None:
            for name, value in means.items():
                runtime.writer.add_scalar(name, value, state.global_step)

        print(
            "\nValidation complete: "
            f"step={state.global_step}, "
            f"batches={processed_batches}, "
            f"samples={processed_samples}"
        )

        for name in ("mrstft", "cqt"):
            isolated = means.get(f"validation/{name}_isolated")
            context = means.get(f"validation/{name}_context")

            if isolated is not None and context is not None:
                print(
                    f"  {name.upper()}: "
                    f"isolated={isolated:.6f}, "
                    f"context={context:.6f}, "
                    f"ratio={context / max(isolated, 1e-8):.4f}"
                )

        return means
    finally:

        generator.train(generator_was_training)
        discriminator.train(discriminator_was_training)


