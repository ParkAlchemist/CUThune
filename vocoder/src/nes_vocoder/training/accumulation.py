from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TypeVar

import torch

T = TypeVar("T")


def accumulation_windows(
    iterable: Iterable[T],
    window_size: int,
) -> Iterator[list[T]]:
    if window_size < 1:
        raise ValueError(
            f"window_size must be at least 1, got {window_size}."
        )

    window: list[T] = []

    for item in iterable:
        window.append(item)

        if len(window) == window_size:
            yield window
            window = []

    if window:
        yield window


def average_loss_dicts(
    loss_dicts: list[dict[str, torch.Tensor | float]],
) -> dict[str, torch.Tensor | float]:
    if not loss_dicts:
        return {}

    sums: dict[str, torch.Tensor | float] = {}
    counts: dict[str, int] = {}

    for loss_dict in loss_dicts:
        for name, value in loss_dict.items():
            metric = value.detach() if isinstance(value, torch.Tensor) else float(value)

            if name not in sums:
                sums[name] = metric
                counts[name] = 1
            else:
                sums[name] = sums[name] + metric
                counts[name] += 1

    return {
        name: value / counts[name]
        for name, value in sums.items()
    }

