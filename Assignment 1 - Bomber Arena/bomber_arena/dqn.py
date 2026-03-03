from __future__ import annotations

import random
from typing import List

import numpy as np
import torch
from torch import nn

from .replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: List[int], output_dim: int) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one value, e.g. [256, 128] or [512, 256, 128]")

        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.ReLU())
            prev = int(h)
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: List[int],
        gamma: float,
        learning_rate: float,
        batch_size: int,
        replay_size: int,
        min_replay_size: int,
        target_update_interval: int,
        epsilon_start: float,
        epsilon_min: float,
        epsilon_decay: float,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.state_size = int(state_size)
        self.action_size = int(action_size)

        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.min_replay_size = int(min_replay_size)
        self.target_update_interval = int(target_update_interval)

        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)

        self.rng = random.Random(seed)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.policy_net = QNetwork(self.state_size, hidden_sizes, self.action_size).to(self.device)
        self.target_net = QNetwork(self.state_size, hidden_sizes, self.action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=float(learning_rate))
        self.loss_fn = nn.SmoothL1Loss()

        self.replay = ReplayBuffer(capacity=int(replay_size), seed=seed)
        self.learn_steps = 0

    def act(self, state: np.ndarray, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.action_size)

        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay.push(state, action, reward, next_state, done)

    def learn(self) -> float | None:
        if len(self.replay) < self.min_replay_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)

        states_t = torch.from_numpy(states).float().to(self.device)
        actions_t = torch.from_numpy(actions).long().to(self.device)
        rewards_t = torch.from_numpy(rewards).float().to(self.device)
        next_states_t = torch.from_numpy(next_states).float().to(self.device)
        dones_t = torch.from_numpy(dones).float().to(self.device)

        q_pred = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.target_net(next_states_t).max(dim=1).values
            q_target = rewards_t + self.gamma * (1.0 - dones_t) * q_next

        loss = self.loss_fn(q_pred, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_interval == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def end_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        payload = {
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "epsilon": self.epsilon,
            "state_size": self.state_size,
            "action_size": self.action_size,
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        if payload["state_size"] != self.state_size or payload["action_size"] != self.action_size:
            raise ValueError(
                "Model dimensions do not match current environment. "
                f"Expected ({self.state_size}, {self.action_size}), "
                f"got ({payload['state_size']}, {payload['action_size']})."
            )
        self.policy_net.load_state_dict(payload["policy_state"])
        self.target_net.load_state_dict(payload["target_state"])
        self.epsilon = float(payload.get("epsilon", self.epsilon_min))
