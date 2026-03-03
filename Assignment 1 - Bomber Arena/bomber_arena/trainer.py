from __future__ import annotations

import csv
import os
import random
import tempfile
from typing import Dict, List

# Keep matplotlib cache writable in restricted environments.
_DEFAULT_MPLCONFIGDIR = os.path.join(tempfile.gettempdir(), "bomber-arena-mplconfig")
os.makedirs(_DEFAULT_MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _DEFAULT_MPLCONFIGDIR)
_DEFAULT_XDG_CACHE_HOME = os.path.join(tempfile.gettempdir(), "bomber-arena-xdg-cache")
os.makedirs(_DEFAULT_XDG_CACHE_HOME, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", _DEFAULT_XDG_CACHE_HOME)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from .dqn import DQNAgent
from .environment import BomberArenaEnv


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) == 0:
        return values
    window = max(1, min(window, len(values)))
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(values, kernel, mode="same")


def _save_csv(logs: List[Dict[str, float]], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["episode", "reward", "steps", "win", "epsilon", "avg_loss"],
        )
        writer.writeheader()
        for row in logs:
            writer.writerow(row)


def _plot_metrics(logs: List[Dict[str, float]], output_dir: str, rolling_window: int) -> Dict[str, str]:
    episodes = np.array([item["episode"] for item in logs], dtype=np.int32)
    rewards = np.array([item["reward"] for item in logs], dtype=np.float32)
    steps = np.array([item["steps"] for item in logs], dtype=np.float32)
    wins = np.array([item["win"] for item in logs], dtype=np.float32)
    losses = np.array([item["avg_loss"] for item in logs], dtype=np.float32)

    rewards_s = _rolling_mean(rewards, rolling_window)
    steps_s = _rolling_mean(steps, rolling_window)
    wins_s = _rolling_mean(wins, rolling_window) * 100.0
    losses_s = _rolling_mean(losses, rolling_window)

    reward_path = os.path.join(output_dir, "reward_curve.png")
    win_rate_path = os.path.join(output_dir, "win_rate_curve.png")
    steps_path = os.path.join(output_dir, "steps_curve.png")
    loss_path = os.path.join(output_dir, "loss_curve.png")

    plt.figure(figsize=(9, 4))
    plt.plot(episodes, rewards, alpha=0.20, label="Episode Reward")
    plt.plot(episodes, rewards_s, linewidth=2, label=f"Rolling Mean ({rolling_window})")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Bomber Arena Training Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reward_path, dpi=150)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.plot(episodes, wins_s, linewidth=2, color="#2b8a3e")
    plt.xlabel("Episode")
    plt.ylabel("Win Rate (%)")
    plt.title(f"Rolling Win Rate ({rolling_window})")
    plt.tight_layout()
    plt.savefig(win_rate_path, dpi=150)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.plot(episodes, steps, alpha=0.20, label="Episode Steps")
    plt.plot(episodes, steps_s, linewidth=2, label=f"Rolling Mean ({rolling_window})")
    plt.xlabel("Episode")
    plt.ylabel("Steps")
    plt.title("Episode Length")
    plt.legend()
    plt.tight_layout()
    plt.savefig(steps_path, dpi=150)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.plot(episodes, losses_s, linewidth=2, color="#3b5bdb")
    plt.xlabel("Episode")
    plt.ylabel("Loss")
    plt.title(f"Rolling TD Loss ({rolling_window})")
    plt.tight_layout()
    plt.savefig(loss_path, dpi=150)
    plt.close()

    return {
        "reward_curve": reward_path,
        "win_rate_curve": win_rate_path,
        "steps_curve": steps_path,
        "loss_curve": loss_path,
    }


def create_env(config: Dict[str, object], seed: int) -> BomberArenaEnv:
    env_cfg = config["env"]  # type: ignore[index]
    rewards = config["rewards"]  # type: ignore[arg-type]
    return BomberArenaEnv(
        width=env_cfg["width"],  # type: ignore[index]
        height=env_cfg["height"],  # type: ignore[index]
        max_steps=env_cfg["max_steps"],  # type: ignore[index]
        bomb_timer=env_cfg["bomb_timer"],  # type: ignore[index]
        blast_range=env_cfg["blast_range"],  # type: ignore[index]
        crate_density=env_cfg["crate_density"],  # type: ignore[index]
        coin_drop_prob=env_cfg.get("coin_drop_prob", 0.35),  # type: ignore[arg-type]
        agent_spawn=env_cfg.get("agent_spawn", [1, 1]),  # type: ignore[arg-type]
        enemy_spawn=env_cfg.get("enemy_spawn", [9, 9]),  # type: ignore[arg-type]
        rewards=rewards,
        seed=seed,
    )


def create_agent(config: Dict[str, object], state_size: int, action_size: int, seed: int) -> DQNAgent:
    agent_cfg = config.get("agent") or {}
    return DQNAgent(
        state_size=state_size,
        action_size=action_size,
        hidden_sizes=agent_cfg.get("hidden_sizes", [256, 128]),
        gamma=float(agent_cfg.get("gamma", 0.98)),
        learning_rate=float(agent_cfg.get("learning_rate", 0.00025)),
        batch_size=int(agent_cfg.get("batch_size", 64)),
        replay_size=int(agent_cfg.get("replay_size", 50000)),
        min_replay_size=int(agent_cfg.get("min_replay_size", 1000)),
        target_update_interval=int(agent_cfg.get("target_update_interval", 1000)),
        epsilon_start=float(agent_cfg.get("epsilon_start", 1.0)),
        epsilon_min=float(agent_cfg.get("epsilon_min", 0.05)),
        epsilon_decay=float(agent_cfg.get("epsilon_decay", 0.9992)),
        seed=seed,
    )


def run_training(
    config: Dict[str, object],
    output_dir: str,
    episodes_override: int | None = None,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)

    raw_seed = config.get("seed")
    seed = int(raw_seed) if raw_seed is not None else 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = create_env(config, seed=seed)
    agent = create_agent(config, state_size=env.state_size, action_size=env.action_size, seed=seed)

    train_cfg = config.get("training") or {}
    episodes = int(episodes_override if episodes_override is not None else train_cfg.get("episodes", 1000))
    max_steps_per_episode = int(train_cfg.get("max_steps_per_episode", 220))
    log_interval = int(train_cfg.get("log_interval", 20))
    rolling_window = int(train_cfg.get("rolling_window", 40))

    logs: List[Dict[str, float]] = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        done = False

        total_reward = 0.0
        total_steps = 0
        losses: List[float] = []
        outcome = "ongoing"

        while not done and total_steps < max_steps_per_episode:
            action = agent.act(state, training=True)
            next_state, reward, done, info = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward
            total_steps += 1
            outcome = str(info["outcome"])

        agent.end_episode()

        logs.append(
            {
                "episode": float(episode),
                "reward": float(total_reward),
                "steps": float(total_steps),
                "win": 1.0 if outcome == "win" else 0.0,
                "epsilon": float(agent.epsilon),
                "avg_loss": float(np.mean(losses) if losses else 0.0),
            }
        )

        if episode % log_interval == 0 or episode == episodes:
            recent = logs[max(0, len(logs) - rolling_window) :]
            avg_reward = sum(row["reward"] for row in recent) / float(len(recent))
            avg_win = sum(row["win"] for row in recent) / float(len(recent)) * 100.0
            avg_steps = sum(row["steps"] for row in recent) / float(len(recent))
            print(
                f"[Episode {episode:4d}/{episodes}] "
                f"avg_reward={avg_reward:8.2f} "
                f"avg_win={avg_win:6.2f}% "
                f"avg_steps={avg_steps:6.2f} "
                f"epsilon={agent.epsilon:5.3f}"
            )

    model_path = os.path.join(output_dir, "dqn_agent.pt")
    csv_path = os.path.join(output_dir, "training_log.csv")
    config_path = os.path.join(output_dir, "config_snapshot.yaml")

    agent.save(model_path)
    _save_csv(logs, csv_path)
    plot_paths = _plot_metrics(logs, output_dir, rolling_window=rolling_window)

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    recent = logs[max(0, len(logs) - rolling_window) :]
    final_avg_reward = sum(row["reward"] for row in recent) / float(len(recent)) if recent else 0.0
    final_avg_win = (
        sum(row["win"] for row in recent) / float(len(recent)) * 100.0 if recent else 0.0
    )
    print(
        f"Training finished. Final rolling average reward={final_avg_reward:.2f}, "
        f"win rate={final_avg_win:.2f}%."
    )

    return {
        "model": model_path,
        "training_log": csv_path,
        "config_snapshot": config_path,
        **plot_paths,
    }
