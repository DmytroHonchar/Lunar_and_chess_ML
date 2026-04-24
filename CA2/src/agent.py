"""DQN agent with configurable upgrades.

Supports:
    double    : Double-DQN target (local selects, target evaluates).
    dueling   : Dueling QNetwork architecture.
    loss      : "mse" or "huber" (SmoothL1).
    grad_clip : optional global grad-norm clipping.
"""
from __future__ import annotations

import random
from collections import deque, namedtuple
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import QNetwork

Experience = namedtuple("Experience", ("state", "action", "reward", "next_state", "done"))

_LOSS_FNS = {
    "mse": F.mse_loss,
    "huber": F.smooth_l1_loss,
}

# Map pre-upgrade checkpoint keys (single nn.Sequential `net`) to the new
# trunk + head layout so legacy vanilla weights still load.
_LEGACY_REMAP = {
    "net.0.weight": "trunk.0.weight",
    "net.0.bias":   "trunk.0.bias",
    "net.2.weight": "trunk.2.weight",
    "net.2.bias":   "trunk.2.bias",
    "net.4.weight": "head.weight",
    "net.4.bias":   "head.bias",
}


def _migrate_state_dict(state: dict, dueling: bool) -> dict:
    if not any(k.startswith("net.") for k in state):
        return state
    if dueling:
        raise ValueError("Legacy vanilla checkpoint cannot be loaded into a dueling network.")
    return {_LEGACY_REMAP[k]: v for k, v in state.items()}


class ReplayBuffer:
    def __init__(self, buffer_size: int, batch_size: int, device: torch.device, seed: int = 0) -> None:
        self.memory: deque[Experience] = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.device = device
        self._rng = random.Random(seed)

    def add(self, state, action: int, reward: float, next_state, done: bool) -> None:
        self.memory.append(Experience(state, action, reward, next_state, done))

    def sample(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = self._rng.sample(self.memory, k=self.batch_size)
        states = torch.from_numpy(np.vstack([e.state for e in batch])).float().to(self.device)
        actions = torch.from_numpy(np.vstack([e.action for e in batch])).long().to(self.device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in batch])).float().to(self.device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in batch])).float().to(self.device)
        dones = torch.from_numpy(np.vstack([e.done for e in batch]).astype(np.uint8)).float().to(self.device)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.memory)


class DQNAgent:
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden: Sequence[int],
        buffer_size: int,
        batch_size: int,
        gamma: float,
        tau: float,
        lr: float,
        update_every: int,
        device: torch.device,
        seed: int = 0,
        *,
        double: bool = False,
        dueling: bool = False,
        loss: str = "mse",
        grad_clip: float | None = None,
    ) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.update_every = update_every
        self.device = device
        self.double = double
        self.dueling = dueling
        self.grad_clip = grad_clip

        if loss not in _LOSS_FNS:
            raise ValueError(f"loss must be one of {list(_LOSS_FNS)}, got {loss!r}")
        self._loss_fn = _LOSS_FNS[loss]
        self._loss_name = loss

        self.qnetwork_local = QNetwork(state_size, action_size, hidden, dueling=dueling, seed=seed).to(device)
        self.qnetwork_target = QNetwork(state_size, action_size, hidden, dueling=dueling, seed=seed).to(device)
        self.qnetwork_target.load_state_dict(self.qnetwork_local.state_dict())
        self.qnetwork_target.eval()

        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size, batch_size, device, seed=seed)
        self._t_step = 0
        self._rng = random.Random(seed)

    def step(self, state, action: int, reward: float, next_state, done: bool) -> float | None:
        """Store transition; learn every `update_every` steps. Returns loss if a learn step occurred."""
        self.memory.add(state, action, reward, next_state, done)
        self._t_step = (self._t_step + 1) % self.update_every
        if self._t_step == 0 and len(self.memory) >= self.batch_size:
            batch = self.memory.sample()
            return self.learn(batch)
        return None

    def act(self, state: np.ndarray, eps: float = 0.0) -> int:
        """Epsilon-greedy action selection."""
        if self._rng.random() < eps:
            return self._rng.randrange(self.action_size)
        state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            q_values = self.qnetwork_local(state_t)
        self.qnetwork_local.train()
        return int(q_values.argmax(dim=1).item())

    def learn(self, batch) -> float:
        states, actions, rewards, next_states, dones = batch

        with torch.no_grad():
            if self.double:
                # Local net selects the argmax action; target net evaluates its Q-value.
                next_actions = self.qnetwork_local(next_states).argmax(dim=1, keepdim=True)
                q_targets_next = self.qnetwork_target(next_states).gather(1, next_actions)
            else:
                q_targets_next = self.qnetwork_target(next_states).max(dim=1, keepdim=True)[0]
        q_targets = rewards + self.gamma * q_targets_next * (1.0 - dones)

        q_expected = self.qnetwork_local(states).gather(1, actions)

        loss = self._loss_fn(q_expected, q_targets)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), self.grad_clip)
        self.optimizer.step()

        self._soft_update()
        return float(loss.item())

    def _soft_update(self) -> None:
        for target_p, local_p in zip(self.qnetwork_target.parameters(), self.qnetwork_local.parameters()):
            target_p.data.copy_(self.tau * local_p.data + (1.0 - self.tau) * target_p.data)

    def save(self, path) -> None:
        torch.save(self.qnetwork_local.state_dict(), path)

    def load(self, path) -> None:
        state = torch.load(path, map_location=self.device)
        state = _migrate_state_dict(state, self.dueling)
        self.qnetwork_local.load_state_dict(state)
        self.qnetwork_target.load_state_dict(state)
