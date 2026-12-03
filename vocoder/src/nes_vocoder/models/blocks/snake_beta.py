from __future__ import annotations

import math

import torch
from torch import nn as nn


class SnakeBeta(nn.Module):
    """
    Channel-wise SnakeBeta activation for [B, C, T] tensors.

    Formula:
        y = x + sin(alpha * x)^2 / beta

    When alpha_logscale=True, the learnable parameters store:

        alpha_parameter = log(alpha_effective)
        beta_parameter = log(beta_effective)

    and the effective positive values are recovered with exp().
    """

    def __init__(
        self,
        channels: int,
        alpha: float = 1.0,
        beta: float = 1.0,
        alpha_logscale: bool = True,
        eps: float = 1e-9,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(
                f"channels must be positive, got {channels}."
            )

        if alpha <= 0.0:
            raise ValueError(
                f"alpha must be positive, got {alpha}."
            )

        if beta <= 0.0:
            raise ValueError(
                f"beta must be positive, got {beta}."
            )

        if eps <= 0.0:
            raise ValueError(
                f"eps must be positive, got {eps}."
            )

        self.channels = channels
        self.alpha_logscale = alpha_logscale
        self.eps = eps

        if alpha_logscale:
            alpha_parameter = math.log(alpha)
            beta_parameter = math.log(beta)
        else:
            alpha_parameter = alpha
            beta_parameter = beta

        self.alpha = nn.Parameter(
            torch.full(
                (1, channels, 1),
                fill_value=alpha_parameter,
                dtype=torch.float32,
            )
        )

        self.beta = nn.Parameter(
            torch.full(
                (1, channels, 1),
                fill_value=beta_parameter,
                dtype=torch.float32,
            )
        )

    def effective_parameters(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the positive values used by the activation.
        """
        if self.alpha_logscale:
            alpha = torch.exp(self.alpha)
            beta = torch.exp(self.beta)
        else:
            alpha = self.alpha
            beta = self.beta.abs()

        return alpha, beta

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "SnakeBeta expects a [B,C,T] tensor, "
                f"got shape {tuple(x.shape)}."
            )

        if x.shape[1] != self.channels:
            raise ValueError(
                "SnakeBeta channel mismatch: "
                f"configured for {self.channels} channels, "
                f"received {x.shape[1]}."
            )

        orig_dtype = x.dtype
        x = x.float()

        alpha, beta = self.effective_parameters()

        sin_term = torch.sin(alpha * x)

        return (x + sin_term.square() / (beta + self.eps)).to(orig_dtype)
