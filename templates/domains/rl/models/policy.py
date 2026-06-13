"""RL Policy Networks — Actor-Critic for discrete/continuous actions.

Supports:
- Discrete actions (DQN dueling head, PPO categorical)
- Continuous actions (SAC Gaussian policy)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class DQN(nn.Module):
    """Dueling DQN for discrete action spaces.

    Args:
        state_dim: Dimension of state vector or (C, H, W) for images.
        num_actions: Number of discrete actions.
        hidden_dim: Hidden layer dimension.

    Architecture:
        State → FC(hidden) → [Value stream + Advantage stream] → Q-values
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 256):
        super().__init__()
        self.num_actions = num_actions

        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Dueling streams
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            state: (B, state_dim) state tensor.

        Returns:
            Q-values of shape (B, num_actions).
        """
        features = self.feature(state)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        # Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def get_action(self, state: torch.Tensor, epsilon: float = 0.0) -> int:
        """Epsilon-greedy action selection.

        Args:
            state: (state_dim,) tensor.
            epsilon: Probability of random action.

        Returns:
            Selected action index.
        """
        if np.random.random() < epsilon:
            return np.random.randint(self.num_actions)

        with torch.no_grad():
            q_values = self.forward(state.unsqueeze(0))
            return q_values.argmax(dim=1).item()


class ActorCritic(nn.Module):
    """Actor-Critic for discrete action spaces (PPO, A2C).

    Args:
        state_dim: State dimension.
        num_actions: Number of discrete actions.
        hidden_dim: Hidden layer dimension.
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 256):
        super().__init__()
        self.num_actions = num_actions

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Actor: outputs action logits
        self.actor = nn.Linear(hidden_dim, num_actions)

        # Critic: outputs state value
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            state: (B, state_dim) tensor.

        Returns:
            (action_logits, state_value) tuple.
        """
        features = self.shared(state)
        logits = self.actor(features)
        value = self.critic(features)
        return logits, value

    def get_action_and_value(
        self, state: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log_prob, entropy, and value for PPO.

        Args:
            state: (B, state_dim).
            action: Optional pre-sampled action.

        Returns:
            action, log_prob, entropy, value tuple.
        """
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value.squeeze(-1)


class ContinuousActorCritic(nn.Module):
    """Actor-Critic for continuous action spaces (SAC, PPO-continuous).

    Uses Gaussian policy with learned mean and log_std.

    Args:
        state_dim: State dimension.
        action_dim: Action dimension.
        hidden_dim: Hidden dimension.
        log_std_min, log_std_max: Clamp log_std for stable training.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        log_std_min: float = -20,
        log_std_max: float = 2,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            state: (B, state_dim).

        Returns:
            (action_mean, state_value) tuple.
        """
        features = self.shared(state)
        mean = self.mean(features)
        value = self.critic(features)
        return mean, value

    def sample(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action with reparameterization trick.

        Returns:
            (action, log_prob, mean) tuple.
        """
        features = self.shared(state)
        mean = self.mean(features)
        log_std = torch.clamp(
            self.log_std(features), self.log_std_min, self.log_std_max
        )
        std = log_std.exp()

        dist = torch.distributions.Normal(mean, std)
        action = dist.rsample()  # reparameterized
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)

        # Squash to [-1, 1] (tanh) + log_prob correction
        action = torch.tanh(action)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1, keepdim=True)

        return action, log_prob, mean
