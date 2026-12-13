from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from streamlit.runtime import RuntimeConfig
from tqdm import tqdm
import torch

from vocoder.src.nes_vocoder.config.schema import RunConfig, VocoderExperimentConfig
from vocoder.src.nes_vocoder.training.accumulation import average_loss_dicts, accumulation_windows
from vocoder.src.nes_vocoder.training.checkpointing import save_checkpoint, prune_numbered_checkpoints
from vocoder.src.nes_vocoder.training.context import TrainingComponents, TrainingState, TrainingRuntime
from vocoder.src.nes_vocoder.training.logging import (
    collect_context_parameter_metrics,
    write_status, collect_generator_output_parameter_metrics, sampling_metrics, augmentation_metrics, )
from vocoder.src.nes_vocoder.training.metric_schedule import build_metric_schedule, MetricCollectionSchedule
from vocoder.src.nes_vocoder.training.metrics import split_logging_metrics, log_interval_maxima, route_metrics, \
    assert_disjoint_metric_keys
from vocoder.src.nes_vocoder.training.preview import export_preview_wavs
from vocoder.src.nes_vocoder.training.runtime import derive_training_seed, set_seed
from vocoder.src.nes_vocoder.training.schedulers import step_vocoder_schedulers, get_vocoder_learning_rates
from vocoder.src.nes_vocoder.training.step import zero_vocoder_gradients, vocoder_train_micro_step, \
    finish_vocoder_optimizer_step
from vocoder.src.nes_vocoder.training.validation import run_validation


@dataclass
class OptimizerUpdateResult:
    losses: dict[str, torch.Tensor | float]
    samples_processed: int
    microbatches_processed: int
    metric_schedule: MetricCollectionSchedule


def amp_dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16

    if name == "bfloat16":
        return torch.bfloat16

    raise ValueError(
        f"Unsupported AMP dtype: {name!r}"
    )


def require_finite_metrics(
    metrics: dict[str, torch.Tensor | float],
    *,
    device: torch.device,
) -> None:
    finite = torch.ones(
        (),
        device=device,
        dtype=torch.bool,
    )

    for name, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(
                    f"Metric {name!r} must be scalar, "
                    f"got {tuple(value.shape)}."
                )

            metric = value.detach()

            if metric.device != device:
                metric = metric.to(device)

            finite = finite & torch.isfinite(metric).all()

        else:
            if not math.isfinite(float(value)):
                raise FloatingPointError(
                    f"Non-finite CPU metric: {name}"
                )

    if not bool(finite.item()):
        raise FloatingPointError(
            "Non-finite diagnostic metric detected."
        )


def perform_optimizer_update(
    *,
    microbatches: list[dict],
    config: VocoderExperimentConfig,
    components: TrainingComponents,
    state: TrainingState,
    device: torch.device,
) -> OptimizerUpdateResult:
    if not microbatches:
        raise ValueError(
            "Cannot perform an optimizer update with no batches."
        )

    next_global_step = state.global_step + 1

    use_amp = bool(
        config.amp.enabled
        and device.type == "cuda"
        and next_global_step >= config.amp.start_step
    )

    metric_schedule = build_metric_schedule(
        step=next_global_step,
        config=config.logging.metric_collection,
    )

    accumulation_size = len(microbatches)

    optimizers = components.optimizers

    zero_vocoder_gradients(optimizers)

    state.accumulation_in_progress = True

    micro_losses: list[dict[str, torch.Tensor | float]] = []
    samples_processed = 0

    try:
        for batch in microbatches:
            result = vocoder_train_micro_step(
                batch=batch,
                models=components.models,
                loss_bundle=components.loss_bundle,
                device=device,
                use_amp=use_amp,
                scaler=components.scaler if use_amp else None,
                dtype=config.amp.dtype,
                loss_divisor=accumulation_size,
                metric_schedule=metric_schedule,
            )

            micro_losses.append(
                result.losses
            )

            samples_processed += result.batch_size

        losses = average_loss_dicts(
            micro_losses
        )

        grad_metrics = (
            finish_vocoder_optimizer_step(
                models=components.models,
                optimizers=optimizers,
                scaler=components.scaler if use_amp else None,
                use_amp=use_amp,
                grad_clip_generator=config.training.grad_clip_generator,
                grad_clip_discriminator=config.training.grad_clip_discriminator,
            )
        )

        if grad_metrics.get("optimizer_step_skipped", 0.0) == 0.0:
            step_vocoder_schedulers(
                components=components,
                generator_config=config.scheduler_generator,
                discriminator_config=config.scheduler_discriminator,
                interval="optimizer_step",
            )

    except Exception:
        optimizers.generator.zero_grad(set_to_none=True)
        optimizers.discriminator.zero_grad(set_to_none=True)
        raise

    finally:
        state.accumulation_in_progress = False

    for key, value in grad_metrics.items():
        if value is None:
            continue

        losses[key] = value.detach() if isinstance(value, torch.Tensor) else float(value)

    losses["samples_in_update"] = float(samples_processed)
    losses["microbatches_in_update"] = float(accumulation_size)
    losses["use_amp"] = float(use_amp)

    state.global_step = next_global_step
    state.micro_step += accumulation_size
    state.segments_seen += samples_processed
    state.audio_samples_seen += (
        samples_processed
        * config.data.segment_frames
        * config.data.hop_length
    )

    losses.update(get_vocoder_learning_rates(components))

    return OptimizerUpdateResult(
        losses=losses,
        samples_processed=samples_processed,
        microbatches_processed=accumulation_size,
        metric_schedule=metric_schedule,
    )


def should_run(
    step: int,
    interval: int,
) -> bool:
    return interval > 0 and step % interval == 0


def save_scheduled_checkpoints(
    *,
    config,
    paths,
    components,
    state,
) -> None:
    step_path = (
        paths.checkpoint_dir
        / f"step_{state.global_step:09d}.pt"
    )

    save_checkpoint(
        step_path,
        state=state,
        components=components,
        config=config,
    )

    print(f"\nSaved checkpoint: {step_path}")

    prune_numbered_checkpoints(
        paths.checkpoint_dir,
        config.logging.keep_numbered_checkpoints,
    )

    latest_path = paths.checkpoint_dir / "latest.pt"

    save_checkpoint(
        latest_path,
        state=state,
        components=components,
        config=config,
    )
    state.latest_checkpoint = str(latest_path)


from collections import defaultdict
import math

import torch


@torch.no_grad()
def materialize_metrics(
    metrics: dict[str, torch.Tensor | float],
) -> dict[str, float]:
    """
    Convert scalar metrics to Python floats.

    CUDA metrics are stacked and transferred to CPU
    once per device.

    CPU tensors are processed separately.

    No CUDA synchronization occurs until this
    function is called.
    """
    result: dict[str, float] = {}

    device_groups: dict[torch.device, list[tuple[str, torch.Tensor]]] = defaultdict(list)

    for name, value in metrics.items():

        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(
                    f"Metric {name!r} must be scalar, "
                    f"got {tuple(value.shape)}."
                )

            metric = value.detach().float().reshape(())

            device_groups[metric.device].append((name, metric))

        else:
            scalar = float(value)

            if not math.isfinite(scalar):
                raise FloatingPointError(
                    f"Non-finite metric {name!r}: "
                    f"{scalar}"
                )

            result[name] = scalar

    for device, entries in device_groups.items():

        names = [name for name, _ in entries]
        tensors = [tensor for _, tensor in entries]

        values = torch.stack(tensors).cpu().tolist()

        for name, value in zip(names, values):
            if not math.isfinite(value):
                raise FloatingPointError(
                    f"Non-finite metric {name!r}: "
                    f"{value}"
                )

            result[name] = float(value)

    return result


def run_epoch(
    *,
    epoch: int,
    runtime: TrainingRuntime,
    state: TrainingState,
    resume_seed_offset: int = 0,
) -> None:

    epoch_seed = derive_training_seed(
        base_seed=runtime.config.run.seed,
        epoch=epoch,
        resume_global_step=resume_seed_offset,
    )

    set_seed(epoch_seed)

    print(f"Epoch: {epoch + 1}, random seed: {epoch_seed}")

    if runtime.writer is not None:
        runtime.writer.add_scalar(
            "run/epoch_seed",
            epoch_seed,
            state.global_step,
        )

    config = runtime.config
    components = runtime.components

    components.models.generator.train()
    components.models.discriminator.train()
    epoch_iterable = (
        runtime.overfit_batches
        if runtime.overfit_batches is not None
        else runtime.train_loader
    )

    accumulation_steps = (
        config.training.gradient_accumulation_steps
    )

    number_of_microbatches = len(epoch_iterable)
    number_of_updates = math.ceil(
        number_of_microbatches
        / accumulation_steps
    )

    progress = tqdm(
        accumulation_windows(
            epoch_iterable,
            accumulation_steps,
        ),
        total=number_of_updates,
        desc=(
            f"Epoch {epoch + 1}/"
            f"{config.training.epochs}"
        ),
        leave=True,
    )

    pending_latest_metrics: dict[str, torch.Tensor | float] = {}

    for microbatches in progress:
        state.epoch = epoch

        try:
            update = perform_optimizer_update(
                microbatches=microbatches,
                config=config,
                components=components,
                state=state,
                device=runtime.device,
            )

            step_metrics = dict(update.losses)

            if update.metric_schedule.model:
                step_metrics.update(
                    collect_context_parameter_metrics(
                        components.models.generator
                    )
                )

            if update.metric_schedule.detailed:
                step_metrics.update(
                    collect_generator_output_parameter_metrics(
                        components.models.generator
                    )
                )

            if update.metric_schedule.metadata:
                step_metrics.update(
                    sampling_metrics(
                        microbatches
                    )
                )

                step_metrics.update(
                    augmentation_metrics(
                        microbatches
                    )
                )

            averaged_metrics, latest_metrics = split_logging_metrics(step_metrics)
            pending_latest_metrics.update({
                name: (
                    value.detach()
                    if isinstance(value, torch.Tensor)
                    else value
                )
                for name, value in latest_metrics.items()
            })

            core_gpu_metrics, sparse_gpu_metrics, cpu_metrics = route_metrics(averaged_metrics)

            runtime.core_metric_accumulator.update(core_gpu_metrics)
            runtime.sparse_metric_accumulator.update(sparse_gpu_metrics)
            runtime.cpu_metric_accumulator.update(cpu_metrics)

        except FloatingPointError as exc:
            emergency_path = (
                runtime.paths.checkpoint_dir
                / (
                    "nonfinite_before_step_"
                    f"{state.global_step + 1:09d}.pt"
                )
            )

            save_checkpoint(
                emergency_path,
                state=state,
                components=components,
                config=config,
            )

            message = f"{exc}. Saved {emergency_path}"

            if config.training.fail_on_nonfinite:
                raise RuntimeError(message) from exc

            print(f"\nWARNING: {message}")
            continue

        losses = update.losses
        step = state.global_step

        if (
                runtime.config.validation.enabled
                and state.global_step > 0
                and state.global_step % runtime.config.validation.every_steps == 0
        ):
            run_validation(
                runtime=runtime,
                state=state,
                max_batches=runtime.config.validation.max_batches,
            )

        if should_run(
                step,
                config.logging.log_every_steps,
        ):
            core_means, core_maxima, core_count = (
                runtime.core_metric_accumulator.flush()
            )

            sparse_means, sparse_maxima, sparse_count = (
                runtime.sparse_metric_accumulator.flush()
            )

            cpu_means, cpu_maxima, cpu_count = (
                runtime.cpu_metric_accumulator.flush()
            )

            assert_disjoint_metric_keys(
                core_means,
                sparse_means,
                cpu_means,
            )

            assert_disjoint_metric_keys(
                core_maxima,
                sparse_maxima,
                cpu_maxima,
            )

            interval_means = {
                **core_means,
                **sparse_means,
                **cpu_means,
            }

            interval_maxima = {
                **core_maxima,
                **sparse_maxima,
                **cpu_maxima,
            }

            latest_cpu = materialize_metrics(
                pending_latest_metrics
            )

            if runtime.writer is not None:
                for name, value in interval_means.items():
                    runtime.writer.add_scalar(
                        name,
                        value,
                        step,
                    )

                for name, value in latest_cpu.items():
                    runtime.writer.add_scalar(
                        name,
                        value,
                        step,
                    )

                runtime.writer.add_scalar(
                    "logging/core_observations",
                    core_count,
                    step,
                )

                runtime.writer.add_scalar(
                    "logging/sparse_observations",
                    sparse_count,
                    step,
                )

                runtime.writer.add_scalar(
                    "logging/cpu_observations",
                    cpu_count,
                    step,
                )

                log_interval_maxima(
                    writer=runtime.writer,
                    maxima=interval_maxima,
                    global_step=step,
                )

            pending_latest_metrics.clear()

            progress.set_postfix({
                "G": f"{interval_means.get('loss_g_total', 0.0):.2f}",
                "D": f"{interval_means.get('loss_d_total', 0.0):.3f}",
                "MR": f"{interval_means.get('loss_g_mrstft', 0.0):.3f}",
            })

        if should_run(step, config.logging.save_every_steps):
            save_scheduled_checkpoints(
                config=config,
                paths=runtime.paths,
                components=components,
                state=state,
            )

        if should_run(step, config.logging.preview_every_steps):
            preview_path = (
                runtime.paths.preview_dir
                / f"step_{step:09d}"
            )

            preview_batches = (
                runtime.overfit_batches
                if runtime.overfit_batches is not None
                else runtime.validation_loader
            )

            export_preview_wavs(
                preview_dir=preview_path,
                generator=components.models.generator,
                preview_batches=preview_batches,
                device=runtime.device,
                sample_rate=config.data.sample_rate,
                num_samples=(
                    config.logging.preview_num_samples
                ),
                use_amp=bool(losses["use_amp"]),
                amp_dtype=amp_dtype_from_name(
                    config.amp.dtype
                ),
                writer=runtime.writer,
                global_step=step,
                hop_length=config.data.hop_length,
                cqt_bins=config.data.cqt_bins,
                bins_per_octave=config.data.bins_per_octave,
                fmin=config.data.fmin,
            )

            state.latest_preview = str(preview_path)

            print(
                f"\nSaved preview WAVs: {preview_path}"
            )

        if should_run(step, config.logging.status_every_steps):
            learning_rates = get_vocoder_learning_rates(runtime.components)

            status_losses = materialize_metrics(
                {
                    **losses,
                    **learning_rates,
                }
            )

            write_status(
                paths=runtime.paths,
                state=state,
                losses=status_losses,
            )

        if (
            config.training.max_steps is not None
            and step >= config.training.max_steps
        ):
            print("Reached max_steps.")
            runtime.stop_controller.stop_requested = True

        if runtime.stop_controller.stop_requested:
            raise KeyboardInterrupt


def save_latest(
    runtime,
    state: TrainingState,
) -> Path:
    latest_path = (
        runtime.paths.checkpoint_dir
        / "latest.pt"
    )

    save_checkpoint(
        latest_path,
        state=state,
        components=runtime.components,
        config=runtime.config,
    )

    state.latest_checkpoint = str(latest_path)

    return latest_path


def _count_model_parameters(
    model: torch.nn.Module,
) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_training(
    runtime,
    state: TrainingState,
) -> None:
    config = runtime.config

    torch.autograd.set_detect_anomaly(
        config.training.detect_anomaly
    )

    print("Starting components training.")
    print(f"Run dir: {runtime.paths.run_dir}")
    print(f"Device: {runtime.device}")
    print(
        "Train batches per epoch: "
        f"{len(runtime.train_loader)}"
    )
    print(
        f"Physical batch size: {config.data.batch_size}"
    )
    print(
        "Gradient accumulation steps: "
        f"{config.training.gradient_accumulation_steps}"
    )
    print(
        "Effective batch size: "
        f"{config.data.batch_size * config.training.gradient_accumulation_steps}"
    )
    print(
        f"Segment frames: {config.data.segment_frames}"
    )
    print(
        "Segment samples: "
        f"{config.data.segment_frames * config.data.hop_length}"
    )

    print(f"Validation batches: {len(runtime.validation_loader)}")
    print(
        "RMS embedding: "
        f"enabled={runtime.config.generator.rms_embedding.enabled}, "
        f"hidden={runtime.config.generator.rms_embedding.hidden_channels}, "
        f"kernel={runtime.config.generator.rms_embedding.kernel_size}, "
        "gate="
        f"{runtime.config.generator.rms_embedding.layer_scale_initial}"
    )

    first_epoch = state.epoch

    try:
        for epoch in range(
            state.epoch,
            config.training.epochs,
        ):
            is_first_epoch_in_process = epoch == first_epoch

            resume_seed_offset = state.global_step if (
                    runtime.resumed_from_checkpoint and is_first_epoch_in_process) else 0

            run_epoch(
                epoch=epoch,
                runtime=runtime,
                state=state,
                resume_seed_offset=resume_seed_offset,
            )

            step_vocoder_schedulers(
                components=runtime.components,
                generator_config=config.scheduler_generator,
                discriminator_config=config.scheduler_discriminator,
                interval="epoch"
            )

            state.epoch = epoch + 1
            save_latest(runtime, state)

            if runtime.stop_controller.stop_requested:
                break

    except KeyboardInterrupt:
        if state.accumulation_in_progress:
            runtime.components.optimizers.generator.zero_grad(
                set_to_none=True
            )
            runtime.components.optimizers.discriminator.zero_grad(
                set_to_none=True
            )

            print(
                "\nDiscarded incomplete accumulated gradients."
            )

        stop_path = (
            runtime.paths.checkpoint_dir
            / f"stop_step_{state.global_step:09d}.pt"
        )

        save_checkpoint(
            stop_path,
            state=state,
            components=runtime.components,
            config=config,
        )

        save_latest(runtime, state)

        print(
            f"\nTraining stopped cleanly. Saved: {stop_path}"
        )

