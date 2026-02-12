import importlib
import sys
import os
import time
from pathlib import Path


class EnvWrapper:
    """Wraps a gym environment to track episode metrics without modifying original code."""

    def __init__(self, env):
        self._env = env
        self.episode_rewards = []
        self.episode_lengths = []
        self._current_reward = 0.0
        self._current_length = 0

    def step(self, action):
        result = self._env.step(action)
        # result is (obs, reward, done/terminated, truncated, info) for new gym API
        reward = result[1]
        done = result[2]
        truncated = result[3] if len(result) > 3 else False

        self._current_reward += reward
        self._current_length += 1

        if done or truncated:
            self.episode_rewards.append(self._current_reward)
            self.episode_lengths.append(self._current_length)
            self._current_reward = 0.0
            self._current_length = 0

        return result

    def reset(self, **kwargs):
        return self._env.reset(**kwargs)

    def __getattr__(self, name):
        return getattr(self._env, name)


ALGORITHM_FILES = {
    "reinforce": "REINFORCE.py",
    "actor_critic": "actor_critic.py",
    "dqn": "dqn.py",
    "ppo": "ppo.py",
    "ddpg": "ddpg.py",
    "a3c": "a3c.py",
    "a2c": "a2c.py",
    "acer": "acer.py",
    "sac": "sac.py",
    "ppo_continuous": "ppo-continuous.py",
    "ppo_lstm": "ppo-lstm.py",
    "vtrace": "vtrace.py",
}


def list_algorithms() -> list:
    """Return list of available algorithm names."""
    return sorted(ALGORITHM_FILES.keys())


def get_algorithm_file(name: str) -> str:
    """Get the filename for an algorithm."""
    if name not in ALGORITHM_FILES:
        raise KeyError(f"Unknown algorithm: {name}. Available: {list_algorithms()}")
    return ALGORITHM_FILES[name]


class ExperimentResult:
    """Results from running an experiment."""

    def __init__(self, algorithm: str, rewards: list, lengths: list,
                 wall_time: float, config: dict = None):
        self.algorithm = algorithm
        self.rewards = rewards
        self.lengths = lengths
        self.wall_time = wall_time
        self.config = config or {}

    @property
    def mean_reward(self) -> float:
        if not self.rewards:
            return 0.0
        return sum(self.rewards) / len(self.rewards)

    @property
    def best_reward(self) -> float:
        if not self.rewards:
            return 0.0
        return max(self.rewards)

    @property
    def total_episodes(self) -> int:
        return len(self.rewards)

    @property
    def mean_reward_last_100(self) -> float:
        if not self.rewards:
            return 0.0
        last = self.rewards[-100:]
        return sum(last) / len(last)

    def summary(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "total_episodes": self.total_episodes,
            "mean_reward": round(self.mean_reward, 2),
            "best_reward": round(self.best_reward, 2),
            "mean_reward_last_100": round(self.mean_reward_last_100, 2),
            "wall_time": round(self.wall_time, 2),
        }

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "rewards": self.rewards,
            "lengths": self.lengths,
            "wall_time": self.wall_time,
            "config": self.config,
        }


def format_results_table(results: list) -> str:
    """Format a list of ExperimentResult as a comparison table."""
    if not results:
        return "No results to display."

    header = f"{'Algorithm':<20} | {'Episodes':>8} | {'Mean Reward':>11} | {'Best':>8} | {'Last 100':>9} | {'Time':>8}"
    sep = "─" * len(header)

    lines = [sep, header, sep]
    for r in sorted(results, key=lambda x: x.mean_reward_last_100, reverse=True):
        s = r.summary()
        lines.append(
            f"{s['algorithm']:<20} | {s['total_episodes']:>8} | {s['mean_reward']:>11.1f} | {s['best_reward']:>8.1f} | {s['mean_reward_last_100']:>9.1f} | {s['wall_time']:>7.1f}s"
        )
    lines.append(sep)
    return "\n".join(lines)
