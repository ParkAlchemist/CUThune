from pathlib import Path

import torch

from vocoder.src.nes_vocoder.training.builders import (
    build_training_components,
)
from vocoder.src.nes_vocoder.training.checkpointing import unwrap_compiled_module
from vocoder.src.nes_vocoder.training.context import TrainingRuntime
from vocoder.src.nes_vocoder.training.data import build_vocoder_dataloaders, collect_overfit_batches, save_overfit_debug_data
from vocoder.src.nes_vocoder.training.logging import (
    write_model_manifest,
    write_model_structure,
    write_torchinfo_generator_summary, )
from vocoder.src.nes_vocoder.training.metrics import ScalarMetricAccumulator, TensorMetricAccumulator, \
    VectorMetricAccumulator
from vocoder.src.nes_vocoder.training.runtime import build_run_paths, create_run_directories, configure_stop_controller


def build_training_runtime(
    *,
    config,
    config_path: Path,
    device: torch.device,
):
    paths = build_run_paths(config)
    create_run_directories(paths)

    data_loaders = build_vocoder_dataloaders(config, split_manifest_path = paths.run_dir / "dataset_split.json")

    overfit_batches = collect_overfit_batches(
        data_loaders.train,
        config.training.overfit_batches,
    )

    save_overfit_debug_data(
        overfit_batches,
        paths.debug_dir,
    )

    components = build_training_components(
        config,
        device,
    )

    write_model_structure(
        generator=unwrap_compiled_module(components.models.generator),
        discriminator=unwrap_compiled_module(components.models.discriminator),
        output_path=(
                paths.run_dir / "model_structure.txt"
        ),
    )

    manifest = write_model_manifest(
        generator=unwrap_compiled_module(components.models.generator),
        discriminator=unwrap_compiled_module(components.models.discriminator),
        output_path=(
                paths.run_dir / "model_structure.json"
        ),
    )

    generator_input_frames = (
            config.data.segment_frames
            + 2 * config.data.generator_context_frames
    )

    torchinfo_text = write_torchinfo_generator_summary(
        generator=unwrap_compiled_module(
            components.models.generator
        ),
        output_path=(
                paths.run_dir
                / "torchinfo_generator.txt"
        ),
        cqt_bins=config.data.cqt_bins,
        segment_frames=generator_input_frames,
        context_frames=(
            config.data.generator_context_frames
        ),
        device=device,
    )

    writer = None

    if config.logging.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(
                log_dir=str(paths.tensorboard_dir)
            )
        except Exception as exc:
            print(
                "WARNING: TensorBoard writer unavailable: "
                f"{exc}"
            )

    if writer is not None:
        writer.add_text(
            "model/torchinfo_generator",
            f"```\n{torchinfo_text}\n```",
            global_step=0,
        )

        writer.add_scalar(
            "model/generator_parameter_count",
            manifest["generator"][
                "parameter_count"
            ],
            global_step=0,
        )

        writer.add_scalar(
            "model/discriminator_parameter_count",
            manifest["discriminator"][
                "parameter_count"
            ],
            global_step=0,
        )

    stop_controller = configure_stop_controller(
        config.control
    )

    return TrainingRuntime(
        config=config,
        config_path=config_path,
        device=device,
        paths=paths,
        components=components,
        train_loader=data_loaders.train,
        validation_loader=data_loaders.validation,
        overfit_batches=overfit_batches,
        writer=writer,
        stop_controller=stop_controller,
        core_metric_accumulator=VectorMetricAccumulator(device=device),
        sparse_metric_accumulator=TensorMetricAccumulator(device=device),
        cpu_metric_accumulator=ScalarMetricAccumulator(),
    )

