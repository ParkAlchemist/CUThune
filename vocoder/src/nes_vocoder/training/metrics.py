from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

AVERAGED_METRIC_PREFIXES = (
    "loss_",
    "discriminator_health/",
    "generator_output/",
    "tanh/",
    "silence/",
    "grad_",
    "performance/",
    "rms_embedding/",
    "conditioning/",
    "sampling/",
    "augmentation/",
    "decoder_film/",
    "rail_occupancy/",
    "cqt/",
)
LATEST_METRIC_PREFIXES = (
    "learning_rate_",
    "context/",
    "scheduler/",
    "amp/",
    "generator_output_layer/",
)
CRITICAL_MAXIMUM_METRICS = (
    "loss_g_total",
    "loss_d_total",
    "loss_g_mrstft_spectral_convergence",
    "grad_norm_generator",
    "grad_norm_discriminator",
    "generator_output/peak",
    "generator_output/rms_ratio",
    "tanh/pre_abs_p99",
    "tanh/pre_abs_max",
    "tanh/output_ge_099",
    "tanh/negative_le_m099",
    "silence/output_negative_rail",
    "silence/output_rms",
    "rms_embedding/to_cqt_ratio",
    "rms_embedding/embedding_max_abs",
    "rms_embedding/layer_scale_max_abs",
    "conditioning/generated_rms_l1",
)
CPU_METRIC_PREFIXES = (
    "sampling/",
    "augmentation/",
    "performance/",
)

VECTOR_GPU_METRIC_PREFIXES = (
    "loss_",
    "grad_",
)

SPARSE_GPU_METRIC_PREFIXES = (
    "discriminator_health/",
    "generator_output/",
    "tanh/",
    "silence/",
    "rms_embedding/",
    "conditioning/",
    "decoder_film/",
    "rail_occupancy/",
    "cqt/",
)


def should_average_metric(
    name: str,
) -> bool:
    if name.startswith(
        LATEST_METRIC_PREFIXES
    ):
        return False

    return name.startswith(
        AVERAGED_METRIC_PREFIXES
    )


def split_logging_metrics(
    metrics: dict[str, torch.Tensor | float],
) -> tuple[
    dict[str, torch.Tensor | float],
    dict[str, torch.Tensor | float],
]:
    averaged = {}
    latest = {}

    for name, value in metrics.items():
        if should_average_metric(name):
            averaged[name] = value
        else:
            latest[name] = value

    return averaged, latest


def log_interval_maxima(
    *,
    writer,
    maxima: dict[str, float],
    global_step: int,
) -> None:
    for metric_name in CRITICAL_MAXIMUM_METRICS:
        if metric_name not in maxima:
            continue

        writer.add_scalar(
            f"{metric_name}_interval_maxima",
            maxima[metric_name],
            global_step,
        )


def assert_disjoint_metric_keys(
     *metric_groups: dict,
) -> None:
    seen: set[str] = set()

    for group in metric_groups:
        overlap = seen & group.keys()
        if overlap:
           raise RuntimeError(
               "Duplicate metric names across "
               "accumulators: "
               f"{sorted(overlap)}"
         )

        seen.update(group.keys())


def route_metrics(
    metrics: dict[
        str,
        torch.Tensor | float,
    ],
) -> tuple[
    dict[str, torch.Tensor | float],
    dict[str, torch.Tensor | float],
    dict[str, torch.Tensor | float],
]:
    vector_gpu = {}
    sparse_gpu = {}
    cpu = {}

    for name, value in metrics.items():

        if name.startswith(CPU_METRIC_PREFIXES):
            cpu[name] = value

        elif name.startswith(VECTOR_GPU_METRIC_PREFIXES):
            vector_gpu[name] = value

        elif name.startswith(SPARSE_GPU_METRIC_PREFIXES):
            sparse_gpu[name] = value

        elif isinstance(value, torch.Tensor):
            # Unknown tensor metric:
            # preserve its device and treat
            # it as a sparse diagnostic.
            sparse_gpu[name] = value

        else:
            cpu[name] = value

    return (
        vector_gpu,
        sparse_gpu,
        cpu,
    )


@dataclass
class VectorMetricAccumulator:
    device: torch.device

    names: list[str] = field(
        default_factory=list
    )

    indices: dict[str, int] = field(
        default_factory=dict
    )

    sums: torch.Tensor | None = None
    maxima: torch.Tensor | None = None
    counts: torch.Tensor | None = None

    def _register(
        self,
        new_names: list[str],
    ) -> None:
        if not new_names:
            return

        for name in new_names:
            if name in self.indices:
                continue

            self.indices[name] = len(self.names)
            self.names.append(name)

        new_size = len(self.names)

        if self.sums is None:
            self.sums = torch.zeros(
                new_size,
                device=self.device,
                dtype=torch.float32,
            )

            self.maxima = torch.full(
                (new_size,),
                -torch.inf,
                device=self.device,
                dtype=torch.float32,
            )

            self.counts = torch.zeros(
                new_size,
                device=self.device,
                dtype=torch.int32,
            )

            return

        old_size = int(self.sums.numel())

        if new_size == old_size:
            return

        additional = new_size - old_size

        self.sums = torch.cat(
            (
                self.sums,
                torch.zeros(
                    additional,
                    device=self.device,
                    dtype=torch.float32,
                ),
            )
        )

        self.maxima = torch.cat(
            (
                self.maxima,
                torch.full(
                    (additional,),
                    -torch.inf,
                    device=self.device,
                    dtype=torch.float32,
                ),
            )
        ) if self.maxima is not None else torch.full(
            (additional,),
                -torch.inf,
                device=self.device,
                dtype=torch.float32,
            )


        self.counts = torch.cat(
            (
                self.counts,
                torch.zeros(
                    additional,
                    device=self.device,
                    dtype=torch.int32,
                ),
            )
        ) if self.counts is not None else torch.zeros(
            additional,
            device=self.device,
            dtype=torch.int32,
        )

    @torch.no_grad()
    def update(
        self,
        metrics: dict[
            str,
            torch.Tensor | float,
        ],
    ) -> None:
        if not metrics:
            return

        self._register(
            [
                name
                for name in metrics
                if name not in self.indices
            ]
        )

        assert self.sums is not None
        assert self.maxima is not None
        assert self.counts is not None

        names = list(metrics.keys())
        indices = [self.indices[name] for name in names]

        values = []

        for name in names:
            value = metrics[name]

            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    raise ValueError(
                        f"Metric {name!r} must be scalar, "
                        f"got {tuple(value.shape)}."
                    )

                metric = value.detach().to(
                    device=self.device,
                    dtype=torch.float32,
                ).reshape(())

            else:
                metric = torch.tensor(
                    float(value),
                    device=self.device,
                    dtype=torch.float32,
                )

            values.append(metric)

        vector = torch.stack(values)

        index_tensor = torch.tensor(
            indices,
            device=self.device,
            dtype=torch.long,
        )

        self.sums.index_add_(
            0,
            index_tensor,
            vector,
        )

        self.maxima.index_put_(
            (index_tensor,),
            torch.maximum(
                self.maxima[
                    index_tensor
                ],
                vector,
            ),
        )

        self.counts.index_add_(
            0,
            index_tensor,
            torch.ones(
                len(indices),
                device=self.device,
                dtype=torch.int32,
            ),
        )

    @torch.no_grad()
    def flush(
        self,
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        int,
    ]:
        if (
            self.sums is None
            or self.counts is None
            or self.maxima is None
        ):
            return {}, {}, 0

        valid = self.counts > 0
        safe_counts = self.counts.clamp_min(1)
        means = self.sums / safe_counts

        values = torch.stack(
            (
                means,
                self.maxima,
                self.counts.float(),
            ),
            dim=0,
        ).cpu()

        mean_values = values[0].tolist()
        maximum_values = values[1].tolist()
        count_values = values[2].tolist()

        mean_result = {}
        maximum_result = {}

        for index, name in enumerate(
            self.names
        ):
            if count_values[index] <= 0:
                continue

            mean_result[name] = mean_values[index]
            maximum_result[name] = maximum_values[index]

        maximum_count = int(max(count_values, default=0))

        self.reset()

        return (
            mean_result,
            maximum_result,
            maximum_count,
        )

    def reset(self) -> None:
        if self.sums is not None:
            self.sums.zero_()

        if self.maxima is not None:
            self.maxima.fill_(
                -torch.inf
            )

        if self.counts is not None:
            self.counts.zero_()


@dataclass
class ScalarMetricAccumulator:
    sums: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    maxima: dict[str, float] = field(default_factory=dict)

    def update(
            self,
            metrics: dict[str, float],
    ) -> None:
        for name, raw_value in metrics.items():
            value = float(raw_value)

            if not math.isfinite(value):
                raise RuntimeError(
                    f"Metric {name!r} is a non-finite value: {value} "
                )

            self.sums[name] = self.sums.get(name, 0) + value
            self.counts[name] = self.counts.get(name, 0) + 1
            self.maxima[name] = max(self.maxima.get(name, value), value)

    def flush(
            self,
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        int,
    ]:
        means = self.means()
        maxima = self.maximums()
        count = self.maximum_count()

        self.reset()

        return means, maxima, count

    def means(self) -> dict[str, float]:
        return {
            name: total / self.counts[name]
            for name, total in self.sums.items()
            if self.counts[name] > 0
        }

    def maximums(self) -> dict[str, float]:
        return dict(self.maxima)

    def maximum_count(self) -> int:
        return max(self.counts.values(), default=0)

    def reset(self) -> None:
        self.sums.clear()
        self.counts.clear()
        self.maxima.clear()


@dataclass
class TensorMetricAccumulator:
    device: torch.device
    sums: dict[str, torch.Tensor] = field(default_factory=dict)
    maxima: dict[str, torch.Tensor] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @torch.no_grad()
    def update(
        self,
        metrics: dict[str, torch.Tensor | float],
    ) -> None:
        for name, value in metrics.items():
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    raise ValueError(
                        f"Metric {name!r} must be scalar, "
                        f"got {tuple(value.shape)}."
                    )

                metric = value.detach().to(
                    device=self.device,
                    dtype=torch.float32,
                ).reshape(())

            else:
                metric = torch.tensor(
                    float(value),
                    device=self.device,
                    dtype=torch.float32,
                )

            if name not in self.sums:
                self.sums[name] = metric.clone()
                self.maxima[name] = metric.clone()
                self.counts[name] = 1
                continue

            self.sums[name].add_(metric)

            torch.maximum(
                self.maxima[name],
                metric,
                out=self.maxima[name],
            )

            self.counts[name] += 1

    @torch.no_grad()
    def flush(
        self,
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        int,
    ]:
        if not self.sums:
            return {}, {}, 0

        names = list(self.sums)

        means = torch.stack(
            [self.sums[name] / self.counts[name] for name in names]
        )

        maxima = torch.stack(
            [self.maxima[name] for name in names]
        )

        values = torch.stack(
            (means, maxima),
            dim=0,
        ).cpu()

        mean_values = values[0].tolist()
        maximum_values = values[1].tolist()

        mean_result = dict(zip(names, mean_values))
        maximum_result = dict(zip(names, maximum_values))

        maximum_count = max(
            self.counts.values(),
            default=0,
        )

        self.reset()

        return (
            mean_result,
            maximum_result,
            maximum_count,
        )

    def maximum_count(self) -> int:
        return max(
            self.counts.values(),
            default=0,
        )

    def reset(self) -> None:
        self.sums.clear()
        self.maxima.clear()
        self.counts.clear()


