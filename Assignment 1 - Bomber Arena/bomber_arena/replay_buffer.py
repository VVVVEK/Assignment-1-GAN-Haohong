from __future__ import annotations

from collections import deque
import random
from typing import Deque, List, Tuple

import numpy as np


Transition = Tuple[np.ndarray, int, float, np.ndarray, float]


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 42) -> None:
        self.capacity = int(capacity)
        self.buffer: Deque[Transition] = deque(maxlen=self.capacity)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.buffer)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append(
            (
                state.astype(np.float32, copy=True),
                int(action),
                float(reward),
                next_state.astype(np.float32, copy=True),
                1.0 if done else 0.0,
            )
        )

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch: List[Transition] = self.rng.sample(list(self.buffer), int(batch_size))

        states = np.stack([item[0] for item in batch], axis=0)
        actions = np.asarray([item[1] for item in batch], dtype=np.int64)
        rewards = np.asarray([item[2] for item in batch], dtype=np.float32)
        next_states = np.stack([item[3] for item in batch], axis=0)
        dones = np.asarray([item[4] for item in batch], dtype=np.float32)

        return states, actions, rewards, next_states, dones
