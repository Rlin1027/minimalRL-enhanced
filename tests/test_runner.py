"""Comprehensive tests for runner module (no gym/torch needed)."""
import pytest
from minimalrl.runner import (
    list_algorithms,
    get_algorithm_file,
    ALGORITHM_FILES,
    ExperimentResult,
    format_results_table,
    EnvWrapper,
)


# Mock environment for testing EnvWrapper
class MockEnv:
    """Mimics gym environment interface for testing."""

    def __init__(self, episode_length=5, reward_per_step=1.0):
        self.step_count = 0
        self.episode_length = episode_length
        self.reward_per_step = reward_per_step
        self.observation_space = type('Space', (), {'shape': (4,)})()
        self.action_space = type('Space', (), {'n': 2})()

    def reset(self, **kwargs):
        self.step_count = 0
        return [0.0, 0.0, 0.0, 0.0], {}

    def step(self, action):
        self.step_count += 1
        done = self.step_count >= self.episode_length
        return [0.0]*4, self.reward_per_step, done, False, {}

    def close(self):
        pass


# Test list_algorithms
def test_list_algorithms_returns_all_12():
    """list_algorithms should return all 12 algorithm names."""
    algos = list_algorithms()
    assert len(algos) == 12


def test_list_algorithms_sorted():
    """list_algorithms should return sorted names."""
    algos = list_algorithms()
    assert algos == sorted(algos)


# Test get_algorithm_file
def test_get_algorithm_file_valid():
    """get_algorithm_file should return correct filename for valid algorithm."""
    assert get_algorithm_file("reinforce") == "REINFORCE.py"
    assert get_algorithm_file("dqn") == "dqn.py"
    assert get_algorithm_file("ppo") == "ppo.py"


def test_get_algorithm_file_invalid_raises():
    """get_algorithm_file should raise KeyError for invalid algorithm."""
    with pytest.raises(KeyError) as exc_info:
        get_algorithm_file("invalid_algo")
    assert "Unknown algorithm" in str(exc_info.value)


# Test ALGORITHM_FILES mapping
def test_algorithm_files_mapping_complete():
    """ALGORITHM_FILES should have exactly 12 entries."""
    assert len(ALGORITHM_FILES) == 12
    expected_algos = {
        "reinforce", "actor_critic", "dqn", "ppo", "ddpg",
        "a3c", "a2c", "acer", "sac", "ppo_continuous", "ppo_lstm", "vtrace"
    }
    assert set(ALGORITHM_FILES.keys()) == expected_algos


# Test ExperimentResult basic functionality
def test_experiment_result_basic():
    """ExperimentResult should initialize with basic attributes."""
    result = ExperimentResult(
        algorithm="dqn",
        rewards=[10, 20, 30],
        lengths=[5, 5, 5],
        wall_time=10.5
    )
    assert result.algorithm == "dqn"
    assert result.rewards == [10, 20, 30]
    assert result.lengths == [5, 5, 5]
    assert result.wall_time == 10.5
    assert result.config == {}


def test_experiment_result_mean_reward():
    """mean_reward should calculate correct average."""
    result = ExperimentResult("test", [10, 20, 30], [], 0)
    assert result.mean_reward == 20.0


def test_experiment_result_best_reward():
    """best_reward should return maximum reward."""
    result = ExperimentResult("test", [10, 50, 30], [], 0)
    assert result.best_reward == 50.0


def test_experiment_result_empty_rewards():
    """Empty rewards should return 0.0 for all metrics."""
    result = ExperimentResult("test", [], [], 0)
    assert result.mean_reward == 0.0
    assert result.best_reward == 0.0
    assert result.mean_reward_last_100 == 0.0


def test_experiment_result_total_episodes():
    """total_episodes should return count of rewards."""
    result = ExperimentResult("test", [1, 2, 3, 4, 5], [], 0)
    assert result.total_episodes == 5


def test_experiment_result_mean_reward_last_100():
    """mean_reward_last_100 should average last 100 episodes."""
    rewards = list(range(1, 151))  # 1 to 150
    result = ExperimentResult("test", rewards, [], 0)
    # Last 100 are 51-150, mean = 100.5
    assert result.mean_reward_last_100 == 100.5


def test_experiment_result_mean_reward_last_100_fewer_than_100():
    """mean_reward_last_100 should work with fewer than 100 episodes."""
    result = ExperimentResult("test", [10, 20, 30], [], 0)
    assert result.mean_reward_last_100 == 20.0


def test_experiment_result_summary_dict():
    """summary() should return correctly formatted dict."""
    result = ExperimentResult("dqn", [10.5, 20.7, 30.3], [5]*3, 15.8)
    summary = result.summary()
    assert summary["algorithm"] == "dqn"
    assert summary["total_episodes"] == 3
    assert summary["mean_reward"] == 20.5
    assert summary["best_reward"] == 30.3
    assert summary["wall_time"] == 15.8


def test_experiment_result_to_dict():
    """to_dict() should include all attributes."""
    config = {"lr": 0.001}
    result = ExperimentResult("ppo", [1, 2], [3, 4], 5.0, config)
    data = result.to_dict()
    assert data["algorithm"] == "ppo"
    assert data["rewards"] == [1, 2]
    assert data["lengths"] == [3, 4]
    assert data["wall_time"] == 5.0
    assert data["config"] == config


def test_experiment_result_with_config():
    """ExperimentResult should store config dict."""
    config = {"learning_rate": 0.001, "batch_size": 64}
    result = ExperimentResult("sac", [1], [1], 1.0, config)
    assert result.config == config


# Test format_results_table
def test_format_results_table_basic():
    """format_results_table should produce table with header and rows."""
    results = [
        ExperimentResult("dqn", [10, 20], [5, 5], 10.0),
        ExperimentResult("ppo", [15, 25], [5, 5], 12.0),
    ]
    table = format_results_table(results)
    assert "Algorithm" in table
    assert "Episodes" in table
    assert "dqn" in table
    assert "ppo" in table


def test_format_results_table_sorted_by_last_100():
    """format_results_table should sort by mean_reward_last_100 descending."""
    r1 = ExperimentResult("low", [10]*10, [5]*10, 10.0)
    r2 = ExperimentResult("high", [50]*10, [5]*10, 10.0)
    r3 = ExperimentResult("medium", [30]*10, [5]*10, 10.0)

    table = format_results_table([r1, r2, r3])
    lines = table.split('\n')
    # Find data lines (skip header and separator lines)
    data_lines = [l for l in lines if l and not l.startswith('─') and 'Algorithm' not in l]

    # First data line should have "high" (highest reward)
    assert "high" in data_lines[0]
    assert "medium" in data_lines[1]
    assert "low" in data_lines[2]


def test_format_results_table_empty():
    """format_results_table should handle empty list."""
    table = format_results_table([])
    assert table == "No results to display."


def test_format_results_table_alignment():
    """format_results_table should have consistent column alignment."""
    results = [ExperimentResult("test", [100]*50, [5]*50, 123.456)]
    table = format_results_table(results)
    lines = table.split('\n')
    # All lines should have same length (aligned)
    non_empty_lines = [l for l in lines if l]
    assert len(set(len(l) for l in non_empty_lines)) == 1


# Test EnvWrapper
def test_env_wrapper_tracks_rewards():
    """EnvWrapper should accumulate episode rewards correctly."""
    env = MockEnv(episode_length=3, reward_per_step=5.0)
    wrapped = EnvWrapper(env)

    wrapped.reset()
    for _ in range(3):
        wrapped.step(0)

    assert len(wrapped.episode_rewards) == 1
    assert wrapped.episode_rewards[0] == 15.0  # 3 steps * 5.0 reward


def test_env_wrapper_tracks_lengths():
    """EnvWrapper should track episode lengths correctly."""
    env = MockEnv(episode_length=7, reward_per_step=1.0)
    wrapped = EnvWrapper(env)

    wrapped.reset()
    for _ in range(7):
        wrapped.step(0)

    assert len(wrapped.episode_lengths) == 1
    assert wrapped.episode_lengths[0] == 7


def test_env_wrapper_delegates_attributes():
    """EnvWrapper should delegate attribute access to underlying env."""
    env = MockEnv()
    wrapped = EnvWrapper(env)

    # Should access MockEnv attributes
    assert wrapped.observation_space.shape == (4,)
    assert wrapped.action_space.n == 2
    assert hasattr(wrapped, 'close')


def test_env_wrapper_multiple_episodes():
    """EnvWrapper should track multiple episodes correctly."""
    env = MockEnv(episode_length=2, reward_per_step=3.0)
    wrapped = EnvWrapper(env)

    # Episode 1
    wrapped.reset()
    wrapped.step(0)
    wrapped.step(0)

    # Episode 2
    wrapped.reset()
    wrapped.step(0)
    wrapped.step(0)

    assert len(wrapped.episode_rewards) == 2
    assert wrapped.episode_rewards == [6.0, 6.0]
    assert wrapped.episode_lengths == [2, 2]


def test_env_wrapper_resets_on_episode_end():
    """EnvWrapper should reset counters after episode ends."""
    env = MockEnv(episode_length=1, reward_per_step=10.0)
    wrapped = EnvWrapper(env)

    wrapped.reset()
    wrapped.step(0)  # Episode ends

    # Counters should be reset
    assert wrapped._current_reward == 0.0
    assert wrapped._current_length == 0

    # Start new episode
    wrapped.reset()
    wrapped.step(0)

    assert len(wrapped.episode_rewards) == 2
    assert wrapped.episode_rewards == [10.0, 10.0]
