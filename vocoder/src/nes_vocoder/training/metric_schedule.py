from __future__ import annotations

from dataclasses import dataclass

from vocoder.src.nes_vocoder.config.schema import MetricCollectionConfig


@dataclass(frozen=True)
class MetricCollectionSchedule:
    core: bool
    model: bool
    detailed: bool
    metadata: bool


def should_collect(
    step: int,
    interval: int,
) -> bool:
    if interval <= 0:
        raise ValueError(
            "Collection interval must be positive."
        )

    if step <= 0:
        return False

    return step % interval == 0


def build_metric_schedule(
    *,
    step: int,
    config: MetricCollectionConfig,
) -> MetricCollectionSchedule:
    return MetricCollectionSchedule(
        core=should_collect(
            step,
            config.core_interval,
        ),
        model=should_collect(
            step,
            config.model_interval,
        ),
        detailed=should_collect(
            step,
            config.detailed_interval,
        ),
        metadata=should_collect(
            step,
            config.metadata_interval,
        ),
    )


