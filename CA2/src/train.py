"""DQN LunarLander-v3 training.

Use --tag to avoid clobbering other runs:
    python src/train.py --config configs/vanilla.yaml --seed 42  --tag vanilla_seed42
    python src/train.py --config configs/d3qn.yaml    --seed 123 --tag d3qn_seed123
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

# Allow running as `python src/train.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np

from agent import DQNAgent
from utils import (
    get_device,
    load_config,
    plot_loss,
    plot_rewards,
    set_seed,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DQN on LunarLander-v3")
    p.add_argument("--config", type=str, default="configs/d3qn.yaml")
    p.add_argument("--seed", type=int, default=None, help="Override config seed")
    p.add_argument("--episodes", type=int, default=None, help="Override n_episodes (smoke testing)")
    p.add_argument("--tag", type=str, default=None, help="Prefix for all output artifact filenames")
    return p.parse_args()


def _tagged(name: str, tag: str | None) -> str:
    return f"{tag}_{name}" if tag else name


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = args.seed if args.seed is not None else cfg["training"]["seed"]
    n_episodes = args.episodes if args.episodes is not None else cfg["training"]["n_episodes"]
    max_t = cfg["training"]["max_t"]
    tag = args.tag

    out = cfg["output"]
    logs_dir = Path(out["logs_dir"])
    models_dir = Path(out["models_dir"])
    plots_dir = Path(out["plots_dir"])
    for d in (logs_dir, models_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / _tagged(out["log_name"], tag)
    logger = setup_logger(log_path, name=f"dqn.{tag or 'default'}")
    device = get_device()
    logger.info(
        f"tag={tag} | config={args.config} | device={device} | seed={seed} | "
        f"episodes={n_episodes} | double={cfg['agent']['double']} | "
        f"dueling={cfg['agent']['dueling']} | loss={cfg['agent']['loss']} | "
        f"grad_clip={cfg['agent']['grad_clip']} | hidden={cfg['agent']['hidden']} | "
        f"eps_min={cfg['epsilon']['min']}"
    )

    set_seed(seed)
    env = gym.make(cfg["env"]["id"])
    env.action_space.seed(seed)

    agent = DQNAgent(
        state_size=cfg["env"]["state_size"],
        action_size=cfg["env"]["action_size"],
        hidden=cfg["agent"]["hidden"],
        buffer_size=cfg["agent"]["buffer_size"],
        batch_size=cfg["agent"]["batch_size"],
        gamma=cfg["agent"]["gamma"],
        tau=cfg["agent"]["tau"],
        lr=cfg["agent"]["lr"],
        update_every=cfg["agent"]["update_every"],
        device=device,
        seed=seed,
        double=cfg["agent"]["double"],
        dueling=cfg["agent"]["dueling"],
        loss=cfg["agent"]["loss"],
        grad_clip=cfg["agent"]["grad_clip"],
    )

    eps = cfg["epsilon"]["start"]
    eps_min = cfg["epsilon"]["min"]
    eps_decay = cfg["epsilon"]["decay"]

    episode_rewards: list[float] = []
    episode_losses: list[float] = []
    recent_rewards: deque[float] = deque(maxlen=100)

    for episode in range(1, n_episodes + 1):
        state, _ = env.reset(seed=seed + episode)
        state = np.asarray(state, dtype=np.float32)
        ep_reward = 0.0
        ep_losses: list[float] = []

        for _ in range(max_t):
            action = agent.act(state, eps)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            next_state = np.asarray(next_state, dtype=np.float32)
            loss = agent.step(state, action, float(reward), next_state, done)
            if loss is not None:
                ep_losses.append(loss)
            state = next_state
            ep_reward += float(reward)
            if done:
                break

        episode_rewards.append(ep_reward)
        recent_rewards.append(ep_reward)
        episode_losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)

        # Per-episode epsilon decay, floored at eps_min.
        eps = max(eps_min, eps_decay * eps)

        if episode % 10 == 0 or episode == 1:
            logger.info(
                f"Episode {episode:4d}/{n_episodes} | "
                f"reward={ep_reward:8.2f} | avg100={np.mean(recent_rewards):8.2f} | "
                f"loss={episode_losses[-1]:.4f} | eps={eps:.3f}"
            )

    env.close()

    model_path = models_dir / _tagged(out["model_name"], tag)
    agent.save(model_path)
    logger.info(f"Saved weights to {model_path}")

    plot_rewards(episode_rewards, plots_dir / _tagged(out["rewards_plot"], tag))
    plot_loss(episode_losses, plots_dir / _tagged(out["loss_plot"], tag))
    logger.info(f"Saved plots to {plots_dir}")

    np.savez(
        logs_dir / _tagged(out["metrics_name"], tag),
        rewards=np.asarray(episode_rewards),
        losses=np.asarray(episode_losses),
        seed=seed,
        tag=tag or "default",
    )
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
