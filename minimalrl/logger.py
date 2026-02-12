"""Training metrics logger for reinforcement learning experiments.

This module provides lightweight, zero-dependency logging utilities for tracking
RL training progress. Features include per-episode metrics, rolling averages,
CSV/JSON export, and multi-run experiment tracking.
"""

import csv
import json
import time
from collections import deque
from statistics import mean, stdev
from typing import Dict, List, Optional, Any
import sys


class EpisodeLogger:
    """Tracks per-episode metrics during RL training.

    Thread-safe logger that maintains rolling statistics and supports
    arbitrary custom metrics. All episode data is stored for later export.

    Attributes:
        window_size: Number of recent episodes to use for rolling averages
    """

    def __init__(self, window_size: int = 100):
        """Initialize the episode logger.

        Args:
            window_size: Number of recent episodes for rolling statistics
        """
        if window_size <= 0:
            raise ValueError("window_size must be positive")

        self.window_size = window_size

        # Episode data storage
        self._episodes: List[Dict[str, Any]] = []
        self._episode_rewards = deque(maxlen=window_size)
        self._episode_lengths = deque(maxlen=window_size)

        # Step data storage (for losses during training)
        self._step_data: List[Dict[str, Any]] = []

        # Timing
        self._start_time = time.time()
        self._best_reward = float('-inf')

        # Track all metric names we've seen
        self._metric_names = set(['episode', 'reward', 'length', 'time_elapsed'])

    def log_episode(self, reward: float, length: Optional[int] = None, **extra_metrics):
        """Log one episode's results.

        Args:
            reward: Total episode reward
            length: Episode length (number of steps)
            **extra_metrics: Additional metrics to track (e.g., loss, epsilon)
        """
        episode_num = len(self._episodes) + 1
        time_elapsed = time.time() - self._start_time

        # Build episode data
        episode_data = {
            'episode': episode_num,
            'reward': reward,
            'length': length,
            'time_elapsed': time_elapsed,
            **extra_metrics
        }

        # Update tracking
        self._episodes.append(episode_data)
        self._episode_rewards.append(reward)
        if length is not None:
            self._episode_lengths.append(length)

        # Track best reward
        if reward > self._best_reward:
            self._best_reward = reward

        # Track metric names
        self._metric_names.update(extra_metrics.keys())

    def log_step(self, loss: Optional[float] = None, **metrics):
        """Log a training step (for tracking losses and other step-level metrics).

        Args:
            loss: Training loss value
            **metrics: Additional step-level metrics
        """
        step_data = {
            'step': len(self._step_data) + 1,
            'time': time.time() - self._start_time,
            'loss': loss,
            **metrics
        }
        self._step_data.append(step_data)

    @property
    def mean_reward(self) -> float:
        """Rolling average reward over last window_size episodes."""
        if not self._episode_rewards:
            return 0.0
        return mean(self._episode_rewards)

    @property
    def best_reward(self) -> float:
        """Best single-episode reward seen."""
        if not self._episodes:
            return 0.0
        return self._best_reward

    @property
    def total_episodes(self) -> int:
        """Total episodes logged."""
        return len(self._episodes)

    def summary(self) -> Dict[str, Any]:
        """Return summary statistics dict.

        Returns:
            Dictionary containing summary statistics:
            - total_episodes: Total number of episodes
            - mean_reward: Rolling average reward
            - best_reward: Best episode reward
            - std_reward: Standard deviation of recent rewards
            - mean_length: Rolling average episode length
            - total_time: Total training time in seconds
        """
        summary = {
            'total_episodes': self.total_episodes,
            'mean_reward': self.mean_reward,
            'best_reward': self.best_reward,
            'total_time': time.time() - self._start_time,
        }

        # Add std dev if we have enough data
        if len(self._episode_rewards) > 1:
            summary['std_reward'] = stdev(self._episode_rewards)
        else:
            summary['std_reward'] = 0.0

        # Add mean length if tracked
        if self._episode_lengths:
            summary['mean_length'] = mean(self._episode_lengths)

        return summary

    def to_csv(self, filepath: str):
        """Export all logged episode data to CSV.

        Args:
            filepath: Path to CSV file to write
        """
        if not self._episodes:
            # Write empty file with header
            with open(filepath, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(self._metric_names))
                writer.writeheader()
            return

        # Determine all fieldnames
        fieldnames = ['episode', 'reward', 'length', 'time_elapsed']
        extra_fields = sorted(self._metric_names - set(fieldnames))
        fieldnames.extend(extra_fields)

        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._episodes)

    @classmethod
    def from_csv(cls, filepath: str) -> 'EpisodeLogger':
        """Load logger state from CSV.

        Args:
            filepath: Path to CSV file to read

        Returns:
            New EpisodeLogger instance with loaded data
        """
        logger = cls()

        with open(filepath, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert numeric fields
                reward = float(row['reward'])
                length = int(row['length']) if row.get('length') and row['length'] != '' else None
                time_elapsed = float(row['time_elapsed']) if row.get('time_elapsed') else 0.0

                # Extract extra metrics
                extra_metrics = {}
                for key, value in row.items():
                    if key not in ['episode', 'reward', 'length', 'time_elapsed']:
                        if value != '':
                            try:
                                extra_metrics[key] = float(value)
                            except ValueError:
                                extra_metrics[key] = value

                # Manually construct episode data to maintain correct episode numbers
                episode_num = int(row['episode'])
                episode_data = {
                    'episode': episode_num,
                    'reward': reward,
                    'length': length,
                    'time_elapsed': time_elapsed,
                    **extra_metrics
                }

                logger._episodes.append(episode_data)
                logger._episode_rewards.append(reward)
                if length is not None:
                    logger._episode_lengths.append(length)

                # Update best reward
                if reward > logger._best_reward:
                    logger._best_reward = reward

                # Track metric names
                logger._metric_names.update(extra_metrics.keys())

        return logger

    def to_dict(self) -> Dict[str, Any]:
        """Export as serializable dict (for JSON).

        Returns:
            Dictionary containing all logger data
        """
        return {
            'window_size': self.window_size,
            'episodes': self._episodes,
            'step_data': self._step_data,
            'summary': self.summary(),
        }

    def print_report(self, interval: Optional[int] = None):
        """Print a formatted training progress report to stderr.

        Args:
            interval: If provided, only print every N episodes. If None, always print.
        """
        if interval is not None and self.total_episodes % interval != 0:
            return

        summary = self.summary()

        report = (
            f"Episode {summary['total_episodes']:5d} | "
            f"Mean Reward: {summary['mean_reward']:8.2f} | "
            f"Best: {summary['best_reward']:8.2f} | "
            f"Std: {summary['std_reward']:7.2f}"
        )

        if 'mean_length' in summary:
            report += f" | Mean Length: {summary['mean_length']:6.1f}"

        print(report, file=sys.stderr)


class ExperimentTracker:
    """Track multiple runs for comparison.

    Allows comparing results across different hyperparameter settings,
    algorithms, or random seeds.
    """

    def __init__(self):
        """Initialize the experiment tracker."""
        self.runs: Dict[str, Dict[str, Any]] = {}

    def add_run(self, name: str, logger: EpisodeLogger):
        """Register a completed run.

        Args:
            name: Unique identifier for this run
            logger: EpisodeLogger instance from the completed run
        """
        if name in self.runs:
            raise ValueError(f"Run '{name}' already exists")

        self.runs[name] = logger.to_dict()

    def compare(self) -> str:
        """Return formatted comparison table.

        Returns:
            Formatted string table comparing all runs
        """
        if not self.runs:
            return "No runs to compare"

        # Build table
        lines = []
        lines.append("=" * 80)
        lines.append(f"{'Run Name':<30} {'Episodes':>10} {'Mean Reward':>15} {'Best Reward':>15}")
        lines.append("=" * 80)

        for name, data in self.runs.items():
            summary = data['summary']
            lines.append(
                f"{name:<30} "
                f"{summary['total_episodes']:>10} "
                f"{summary['mean_reward']:>15.2f} "
                f"{summary['best_reward']:>15.2f}"
            )

        lines.append("=" * 80)
        return "\n".join(lines)

    def to_json(self, filepath: str):
        """Export all runs to JSON.

        Args:
            filepath: Path to JSON file to write
        """
        with open(filepath, 'w') as f:
            json.dump(self.runs, f, indent=2)

    @classmethod
    def from_json(cls, filepath: str) -> 'ExperimentTracker':
        """Load from JSON.

        Args:
            filepath: Path to JSON file to read

        Returns:
            New ExperimentTracker instance with loaded data
        """
        tracker = cls()
        with open(filepath, 'r') as f:
            tracker.runs = json.load(f)
        return tracker
