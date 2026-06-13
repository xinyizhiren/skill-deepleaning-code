"""RL Environment utilities — wrappers and helper functions.

Provides:
- make_env: Create a gymnasium environment with standard wrappers
- RecordEpisodeStatistics: Track episode rewards and lengths
- FrameStack: Stack consecutive frames (Atari-style)
"""

from typing import Callable, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


def make_env(
    env_id: str = "CartPole-v1",
    record_video: bool = False,
    video_dir: Optional[str] = None,
    seed: Optional[int] = None,
) -> Any:
    """Create a gymnasium environment with standard wrappers.

    Args:
        env_id: Gymnasium environment ID.
        record_video: Enable video recording.
        video_dir: Directory for recorded videos.
        seed: Random seed.

    Returns:
        Wrapped gymnasium environment.
    """
    import gymnasium as gym

    env = gym.make(env_id)

    if record_video:
        env = gym.wrappers.RecordVideo(
            env, video_dir or "./videos",
            episode_trigger=lambda ep: ep % 100 == 0,
        )

    if seed is not None:
        env.reset(seed=seed)

    logger.info(
        f"Environment created: {env_id} "
        f"(action_space={env.action_space}, obs_space={env.observation_space})"
    )

    return env


def get_env_info(env) -> dict:
    """Extract environment metadata for logging.

    Args:
        env: Gymnasium environment.

    Returns:
        Dict with env_name, state_dim, num_actions, action_space_type.
    """
    import gymnasium as gym

    info = {
        "env_name": env.spec.id if env.spec else "unknown",
    }

    # State dimension
    if isinstance(env.observation_space, gym.spaces.Box):
        info["state_dim"] = env.observation_space.shape[0]
    else:
        info["state_dim"] = "discrete"

    # Action space
    if isinstance(env.action_space, gym.spaces.Discrete):
        info["num_actions"] = env.action_space.n
        info["action_space_type"] = "discrete"
    elif isinstance(env.action_space, gym.spaces.Box):
        info["num_actions"] = env.action_space.shape[0]
        info["action_space_type"] = "continuous"
    else:
        info["num_actions"] = "unknown"
        info["action_space_type"] = "unknown"

    return info
