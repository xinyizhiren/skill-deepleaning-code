"""RL Replay Buffer and Rollout storage.

Standard replay buffer with uniform sampling and prioritized experience replay support.
"""

import random
from collections import deque
from typing import Tuple, List, Optional, Dict, Any
import numpy as np
import torch


class ReplayBuffer:
    """Uniform replay buffer for off-policy RL (DQN, SAC, etc.).

    Args:
        capacity: Maximum number of transitions to store.
        state_dim: Tuple of state dimensions (for numpy array pre-allocation).
        action_dim: Action dimension (for numpy array pre-allocation).
    """

    def __init__(self, capacity: int = 100000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store a transition."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample a random batch of transitions.

        Returns:
            states, actions, rewards, next_states, dones as tensors.
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards).unsqueeze(1),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class RolloutBuffer:
    """On-policy rollout buffer for policy gradient methods (PPO, A2C).

    Stores complete trajectories for advantage estimation.

    Args:
        gamma: Discount factor.
        gae_lambda: GAE lambda parameter.
    """

    def __init__(self, gamma: float = 0.99, gae_lambda: float = 0.95):
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []
        self.advantages: List[float] = []
        self.returns: List[float] = []

    def store(
        self,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def compute_gae(self, last_value: float = 0.0):
        """Compute Generalized Advantage Estimation."""
        gae = 0
        for t in reversed(range(len(self.rewards))):
            next_value = last_value if t == len(self.rewards) - 1 else self.values[t + 1]
            next_non_terminal = 1.0 - float(self.dones[t])

            delta = self.rewards[t] + self.gamma * next_value * next_non_terminal - self.values[t]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            self.advantages.insert(0, gae)
            self.returns.insert(0, gae + self.values[t])

    def get_batch(self) -> Dict[str, torch.Tensor]:
        """Get all stored data as tensors."""
        return {
            "states": torch.FloatTensor(np.array(self.states)),
            "actions": torch.LongTensor(self.actions),
            "log_probs": torch.FloatTensor(self.log_probs),
            "advantages": torch.FloatTensor(self.advantages),
            "returns": torch.FloatTensor(self.returns),
        }

    def clear(self):
        """Reset buffer for next rollout."""
        for attr in ["states", "actions", "log_probs", "rewards",
                      "dones", "values", "advantages", "returns"]:
            getattr(self, attr).clear()
