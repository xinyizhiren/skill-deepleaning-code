"""RL Trainer — DQN and PPO training loops.

Follows the same callback-based architecture as the core Trainer.
Supports environment interaction, replay buffer sampling, and policy updates.
"""

import time
import logging
from typing import Dict, Optional, List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from ..data.dataset import ReplayBuffer, RolloutBuffer

logger = logging.getLogger(__name__)


class DQNTrainer:
    """DQN Trainer with epsilon-greedy exploration.

    Args:
        model: DQN model.
        env: Gymnasium environment.
        optimizer: Optimizer.
        buffer: ReplayBuffer instance.
        cfg: Training config.
        device: torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        env,
        optimizer: optim.Optimizer,
        buffer: ReplayBuffer,
        cfg,  # TrainConfig
        device: torch.device = torch.device("cpu"),
        tracker=None,
        checkpoint_dir: Optional[Path] = None,
    ):
        self.model = model.to(device)
        self.env = env
        self.optimizer = optimizer
        self.buffer = buffer
        self.cfg = cfg
        self.device = device
        self.tracker = tracker
        self.checkpoint_dir = checkpoint_dir

        # Hyperparams
        self.gamma = getattr(cfg, "gamma", 0.99)
        self.epsilon_start = getattr(cfg, "epsilon_start", 1.0)
        self.epsilon_end = getattr(cfg, "epsilon_min", 0.01)
        self.epsilon_decay = getattr(cfg, "epsilon_decay", 50000)
        self.target_update_freq = getattr(cfg, "target_update_freq", 1000)
        self.batch_size = getattr(cfg, "batch_size", 64)
        self.learning_starts = getattr(cfg, "learning_starts", 1000)

        # Target network
        self.target_model = type(model)(
            **{k: v for k, v in model.__dict__.items() if not k.startswith("_")}
        )
        if hasattr(model, "state_dim") and hasattr(model, "num_actions") and hasattr(model, "hidden_dim"):
            pass  # already initialized
        self.target_model.load_state_dict(model.state_dict())
        self.target_model = self.target_model.to(device)
        self.target_model.eval()

        self.total_steps = 0
        self.episode_rewards: List[float] = []

    def get_epsilon(self) -> float:
        """Linear epsilon decay."""
        decay = max(
            (self.epsilon_start - self.epsilon_end)
            * (1 - self.total_steps / self.epsilon_decay),
            0,
        )
        return self.epsilon_end + decay

    def run_episode(self) -> Dict[str, float]:
        """Run one training episode.

        Returns:
            Dict with episode_reward, episode_length, epsilon.
        """
        state, _ = self.env.reset()
        state = torch.FloatTensor(state).to(self.device)
        episode_reward = 0.0
        episode_length = 0

        done = False
        while not done:
            epsilon = self.get_epsilon()
            action = self.model.get_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            next_state_tensor = torch.FloatTensor(next_state).to(self.device)
            self.buffer.push(
                state.cpu().numpy(), action, reward,
                next_state_tensor.cpu().numpy(), done,
            )

            state = next_state_tensor
            episode_reward += reward
            episode_length += 1
            self.total_steps += 1

            # Learn
            if len(self.buffer) >= self.learning_starts:
                self._learn_step()

            # Update target network
            if self.total_steps % self.target_update_freq == 0:
                self.target_model.load_state_dict(self.model.state_dict())

        self.episode_rewards.append(episode_reward)
        return {
            "episode_reward": episode_reward,
            "episode_length": episode_length,
            "epsilon": epsilon,
            "avg_reward_100": np.mean(self.episode_rewards[-100:]),
        }

    def _learn_step(self):
        """Single gradient step from replay buffer."""
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q
        q_values = self.model(states).gather(1, actions.unsqueeze(1))

        # Target Q
        with torch.no_grad():
            next_q = self.target_model(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.functional.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()

    def fit(self, num_episodes: int = 1000):
        """Train for num_episodes."""
        logger.info(f"Starting DQN training: {num_episodes} episodes")
        start_time = time.time()

        for ep in range(num_episodes):
            metrics = self.run_episode()

            if self.tracker:
                self.tracker.log_metrics(metrics, step=ep, phase="train")

            if (ep + 1) % 10 == 0:
                logger.info(
                    f"Ep {ep + 1}/{num_episodes} | "
                    f"Reward: {metrics['episode_reward']:.1f} | "
                    f"Avg100: {metrics['avg_reward_100']:.1f} | "
                    f"Eps: {metrics['epsilon']:.3f}"
                )

            # Save checkpoint
            if self.checkpoint_dir and (ep + 1) % 100 == 0:
                self._save(ep)

        elapsed = time.time() - start_time
        logger.info(f"Training complete in {elapsed:.1f}s. "
                     f"Final avg reward: {np.mean(self.episode_rewards[-100:]):.1f}")

    def _save(self, episode: int):
        torch.save({
            "episode": episode,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "target_model_state_dict": self.target_model.state_dict(),
        }, self.checkpoint_dir / f"dqn_episode_{episode:05d}.pt")


class PPOTrainer:
    """Proximal Policy Optimization (PPO) Trainer.

    Args:
        model: ActorCritic model.
        env: Gymnasium environment.
        optimizer: Optimizer.
        cfg: Training config.
        device: torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        env,
        optimizer: optim.Optimizer,
        cfg,
        device: torch.device = torch.device("cpu"),
        tracker=None,
        checkpoint_dir: Optional[Path] = None,
    ):
        self.model = model.to(device)
        self.env = env
        self.optimizer = optimizer
        self.cfg = cfg
        self.device = device
        self.tracker = tracker
        self.checkpoint_dir = checkpoint_dir

        self.gamma = getattr(cfg, "gamma", 0.99)
        self.gae_lambda = getattr(cfg, "gae_lambda", 0.95)
        self.clip_epsilon = getattr(cfg, "clip_epsilon", 0.2)
        self.ppo_epochs = getattr(cfg, "ppo_epochs", 10)
        self.num_steps = getattr(cfg, "num_steps_per_rollout", 2048)

        self.buffer = RolloutBuffer(self.gamma, self.gae_lambda)
        self.episode_rewards: List[float] = []

    def collect_rollout(self) -> int:
        """Collect rollout data. Returns total steps collected."""
        self.buffer.clear()
        state, _ = self.env.reset()
        state = torch.FloatTensor(state).to(self.device)
        episode_reward = 0.0
        steps = 0

        for _ in range(self.num_steps):
            with torch.no_grad():
                action, log_prob, _, value = self.model.get_action_and_value(
                    state.unsqueeze(0)
                )

            next_state, reward, terminated, truncated, _ = self.env.step(action.item())
            done = terminated or truncated

            self.buffer.store(
                state.cpu().numpy(), action.item(), log_prob.item(),
                reward, done, value.item(),
            )

            episode_reward += reward
            steps += 1

            if done:
                self.episode_rewards.append(episode_reward)
                episode_reward = 0
                state, _ = self.env.reset()
                state = torch.FloatTensor(state).to(self.device)
            else:
                state = torch.FloatTensor(next_state).to(self.device)

        # Compute GAE for last state
        with torch.no_grad():
            _, _, _, last_value = self.model.get_action_and_value(state.unsqueeze(0))
        self.buffer.compute_gae(last_value.item())

        return steps

    def update(self):
        """PPO policy update."""
        batch = self.buffer.get_batch()
        states = batch["states"].to(self.device)
        actions = batch["actions"].to(self.device)
        old_log_probs = batch["log_probs"].to(self.device)
        advantages = batch["advantages"].to(self.device)
        returns = batch["returns"].to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0

        for _ in range(self.ppo_epochs):
            _, new_log_probs, entropy, values = self.model.get_action_and_value(
                states, actions
            )

            # Policy loss (clipped)
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = nn.functional.mse_loss(values, returns)

            # Combined loss
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()

        return {
            "policy_loss": total_policy_loss / self.ppo_epochs,
            "value_loss": total_value_loss / self.ppo_epochs,
            "avg_reward": np.mean(self.episode_rewards[-10:]) if self.episode_rewards else 0,
        }

    def fit(self, num_iterations: int = 100):
        """Train for num_iterations rollouts."""
        logger.info(f"Starting PPO training: {num_iterations} iterations × {self.num_steps} steps")

        for it in range(num_iterations):
            steps = self.collect_rollout()
            metrics = self.update()

            if self.tracker:
                self.tracker.log_metrics(metrics, step=it, phase="train")

            logger.info(
                f"It {it + 1}/{num_iterations} | "
                f"Policy Loss: {metrics['policy_loss']:.4f} | "
                f"Value Loss: {metrics['value_loss']:.4f} | "
                f"Avg Reward: {metrics['avg_reward']:.1f}"
            )

            if self.checkpoint_dir and (it + 1) % 50 == 0:
                torch.save({
                    "iteration": it,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                }, self.checkpoint_dir / f"ppo_iter_{it:05d}.pt")

        logger.info("PPO training complete.")
