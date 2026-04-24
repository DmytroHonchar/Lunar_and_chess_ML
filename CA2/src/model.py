"""QNetwork: MLP mapping 8-dim LunarLander state to 4 Q-values.

Supports both the vanilla head and the Dueling architecture
(Wang et al., 2016) where Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a)).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(
        self,
        state_size: int = 8,
        action_size: int = 4,
        hidden: Sequence[int] = (128, 128),
        dueling: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.dueling = dueling

        trunk: list[nn.Module] = []
        in_dim = state_size
        for h in hidden:
            trunk.append(nn.Linear(in_dim, h))
            trunk.append(nn.ReLU())
            in_dim = h
        self.trunk = nn.Sequential(*trunk)

        if dueling:
            self.value_head = nn.Linear(in_dim, 1)
            self.advantage_head = nn.Linear(in_dim, action_size)
        else:
            self.head = nn.Linear(in_dim, action_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        if self.dueling:
            v = self.value_head(h)                         # [B, 1]
            a = self.advantage_head(h)                     # [B, action_size]
            return v + (a - a.mean(dim=1, keepdim=True))   # identifiable form
        return self.head(h)
