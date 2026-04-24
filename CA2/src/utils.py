"""Shared helpers: config, seeding, device pick, logging, plots, GIFs."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_logger(log_path: str | Path, name: str = "dqn") -> logging.Logger:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def _moving_average(values: Sequence[float], window: int) -> np.ndarray:
    if len(values) < window:
        return np.array([])
    arr = np.asarray(values, dtype=np.float64)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    return (cumsum[window:] - cumsum[:-window]) / window


def plot_rewards(rewards: Sequence[float], out_path: str | Path, window: int = 100) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    episodes = np.arange(1, len(rewards) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, rewards, alpha=0.3, label="Episode reward")
    ma = _moving_average(rewards, window)
    if ma.size:
        ax.plot(np.arange(window, len(rewards) + 1), ma, label=f"{window}-ep moving avg")
    ax.axhline(200, color="red", linestyle="--", linewidth=1, label="Solved (200)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title("DQN LunarLander-v3 — Learning Progress")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_loss(losses: Sequence[float], out_path: str | Path, window: int = 100) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    episodes = np.arange(1, len(losses) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, losses, alpha=0.3, label="Mean episode loss")
    ma = _moving_average(losses, window)
    if ma.size:
        ax.plot(np.arange(window, len(losses) + 1), ma, label=f"{window}-ep moving avg")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Training Loss")
    ax.set_title("DQN LunarLander-v3 — Training Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_gif(frames: Sequence[np.ndarray], out_path: str | Path, fps: int = 30) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, list(frames), fps=fps)
