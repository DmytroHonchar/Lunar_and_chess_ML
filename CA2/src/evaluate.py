"""Greedy (epsilon=0) evaluation of a trained DQN agent.

Runs --episodes episodes, prints mean/std/min/max and %-solved/leaderboard bands,
saves per-episode rewards to outputs/logs/{tag}_eval.npz, and (by default)
records a GIF of the first episode.

Example:
    python src/evaluate.py --config configs/d3qn.yaml --tag d3qn_seed42 --episodes 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np

from agent import DQNAgent
from utils import get_device, load_config, save_gif, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Greedy evaluation + GIF for trained DQN")
    p.add_argument("--config", type=str, required=True, help="Config matching the trained weights")
    p.add_argument("--tag", type=str, default=None, help="Artifact prefix (weights + outputs)")
    p.add_argument("--weights", type=str, default=None, help="Override weights path")
    p.add_argument("--episodes", type=int, default=100, help="Number of greedy episodes (benchmark)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-gif", action="store_true", help="Skip GIF recording (benchmark only)")
    return p.parse_args()


def _tagged(name: str, tag: str | None) -> str:
    return f"{tag}_{name}" if tag else name


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out = cfg["output"]

    seed = args.seed if args.seed is not None else cfg["training"]["seed"]
    weights_path = (
        Path(args.weights) if args.weights
        else Path(out["models_dir"]) / _tagged(out["model_name"], args.tag)
    )
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}. Run train.py first.")

    device = get_device()
    set_seed(seed)

    env = gym.make(cfg["env"]["id"], render_mode="rgb_array" if not args.no_gif else None)
    env.action_space.seed(seed)

    agent = DQNAgent(
        state_size=cfg["env"]["state_size"],
        action_size=cfg["env"]["action_size"],
        hidden=cfg["agent"]["hidden"],
        buffer_size=1,
        batch_size=1,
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
    agent.load(weights_path)
    agent.qnetwork_local.eval()

    rewards: list[float] = []
    lengths: list[int] = []
    frames: list[np.ndarray] = []
    record = not args.no_gif

    for ep in range(args.episodes):
        state, _ = env.reset(seed=seed + ep)
        state = np.asarray(state, dtype=np.float32)
        ep_reward = 0.0
        ep_steps = 0
        done = False
        while not done:
            if record and ep == 0:
                frames.append(env.render())
            action = agent.act(state, eps=0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            state = np.asarray(next_state, dtype=np.float32)
            ep_reward += float(reward)
            ep_steps += 1
        rewards.append(ep_reward)
        lengths.append(ep_steps)
        if args.episodes <= 20 or (ep + 1) % 10 == 0:
            print(f"Episode {ep + 1:3d}/{args.episodes}: reward = {ep_reward:8.2f}  len = {ep_steps}")

    env.close()

    arr = np.asarray(rewards, dtype=np.float64)
    mean, std = float(arr.mean()), float(arr.std())
    pct_solved = float((arr >= 200).mean() * 100)
    pct_250 = float((arr >= 250).mean() * 100)
    pct_300 = float((arr >= 300).mean() * 100)
    pct_neg = float((arr < 0).mean() * 100)

    summary = (
        f"\n{'=' * 60}\n"
        f"Greedy evaluation — tag={args.tag or 'default'}  weights={weights_path.name}\n"
        f"{'=' * 60}\n"
        f"Episodes     : {args.episodes}\n"
        f"Mean ± std   : {mean:7.2f} ± {std:.2f}\n"
        f"Min / Max    : {arr.min():7.2f}  /  {arr.max():7.2f}\n"
        f"Median       : {float(np.median(arr)):7.2f}\n"
        f"% >= 200     : {pct_solved:5.1f}%\n"
        f"% >= 250     : {pct_250:5.1f}%\n"
        f"% >= 300     : {pct_300:5.1f}%\n"
        f"% negative   : {pct_neg:5.1f}%\n"
        f"Mean length  : {float(np.mean(lengths)):.1f} steps\n"
        f"{'=' * 60}"
    )
    print(summary)

    eval_path = Path(out["logs_dir"]) / _tagged(out["eval_name"], args.tag)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        eval_path,
        rewards=arr,
        lengths=np.asarray(lengths),
        mean=mean, std=std,
        pct_solved=pct_solved, pct_250=pct_250, pct_300=pct_300,
        tag=args.tag or "default",
        weights=str(weights_path),
        episodes=args.episodes,
    )
    print(f"Saved eval metrics to {eval_path}")

    if record and frames:
        gif_path = Path(out["media_dir"]) / _tagged(out["gif_name"], args.tag)
        save_gif(frames, gif_path, fps=args.fps)
        print(f"Saved GIF ({len(frames)} frames) to {gif_path}")


if __name__ == "__main__":
    main()
