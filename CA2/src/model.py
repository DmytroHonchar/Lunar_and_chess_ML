"""QNetwork: MLP from state -> Q-values. Supports dueling head (Wang 2016)."""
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
            v = self.value_head(h)
            a = self.advantage_head(h)
            # Subtract mean advantage so V/A are identifiable (Wang 2016, eq. 9).
            return v + (a - a.mean(dim=1, keepdim=True))
        return self.head(h)
