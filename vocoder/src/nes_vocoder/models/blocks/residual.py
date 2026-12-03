from __future__ import annotations

import torch
from torch import nn as nn
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

from vocoder.src.nes_vocoder.config.schema import ActivationType, SnakeBetaConfig, AliasFreeConfig
from vocoder.src.nes_vocoder.models.alias_free import AliasFreeActivation1d
from vocoder.src.nes_vocoder.models.blocks.snake_beta import SnakeBeta


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return (kernel_size * dilation - dilation) // 2


def get_activation(
    activation: ActivationType,
    channels: int,
    snake_beta_config: SnakeBetaConfig,
    alias_free_config: AliasFreeConfig,
) -> nn.Module:
    if activation == "leaky_relu":
        return nn.LeakyReLU(0.1)

    elif activation == "snake_beta":

        module = SnakeBeta(
            channels=channels,
            alpha=snake_beta_config.alpha_initial,
            beta=snake_beta_config.beta_initial,
            alpha_logscale=snake_beta_config.alpha_logscale,
        )

        if alias_free_config.enabled:
            return AliasFreeActivation1d(
                activation=module,
                upsample_ratio=alias_free_config.upsample_ratio,
                downsample_ratio=alias_free_config.downsample_ratio,
                upsample_kernel_size=alias_free_config.upsample_kernel_size,
                downsample_kernel_size=alias_free_config.downsample_kernel_size,
            )
        return module

    else:
        raise ValueError(f"Unknown activation: {activation}")


def remove_parametrized_weight_norm(module: nn.Module,) -> None:
    if is_parametrized(module,"weight"):
        remove_parametrizations(
            module,
            "weight",
            leave_parametrized=True,
        )


class ResBlock1D(nn.Module):
    """
    HiFi-GAN-style residual block.

    Each dilation stage:
        activation -> dilated Conv1d -> activation -> Conv1d -> residual add
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        activation: ActivationType = "leaky_relu",
        snake_beta_config: SnakeBetaConfig = SnakeBetaConfig(),
        alias_free_config: AliasFreeConfig = AliasFreeConfig(),
    ) -> None:
        super().__init__()

        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        self.acts1 = nn.ModuleList()
        self.acts2 = nn.ModuleList()

        for dilation in dilations:
            self.acts1.append(get_activation(activation, channels, snake_beta_config, alias_free_config))
            self.convs1.append(
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=kernel_size,
                        stride=1,
                        dilation=dilation,
                        padding=get_padding(kernel_size, dilation),
                    )
                )
            )

            self.acts2.append(get_activation(activation, channels, snake_beta_config, alias_free_config))
            self.convs2.append(
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=kernel_size,
                        stride=1,
                        dilation=1,
                        padding=get_padding(kernel_size, 1),
                    )
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for act1, conv1, act2, conv2 in zip(
            self.acts1,
            self.convs1,
            self.acts2,
            self.convs2,
        ):
            residual = x
            y = conv1(act1(x))
            y = conv2(act2(y))
            x = y + residual

        return x

    def remove_weight_norm(self) -> None:
        for conv in self.convs1:
            remove_parametrized_weight_norm(conv)

        for conv in self.convs2:
            remove_parametrized_weight_norm(conv)
