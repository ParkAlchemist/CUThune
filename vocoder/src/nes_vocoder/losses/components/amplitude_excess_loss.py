from __future__ import annotations

import torch
import torch.nn.functional as F

def amplitude_excess_loss(
    waveform: torch.Tensor,
) -> torch.Tensor:

    excess = F.relu(waveform.float().abs() - 1.0)
    return excess.square().mean() + excess.mean()


