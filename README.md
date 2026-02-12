# minimalRL-enhanced

**Training utilities for minimalRL** — logging, visualization, experiment tracking, and hyperparameter configs for 12 RL algorithms.

Enhanced version of [minimalRL](https://github.com/seungeunrho/minimalRL) (3.1k stars).

## Features

| Feature | Original | minimalRL-enhanced |
|---------|----------|-------------------|
| 12 RL algorithms | ✅ | ✅ |
| Training metrics logger | ❌ | ✅ |
| CSV/JSON export | ❌ | ✅ |
| Training curve plots | ❌ | ✅ |
| ASCII chart fallback | ❌ | ✅ |
| Algorithm comparison | ❌ | ✅ |
| Experiment tracking | ❌ | ✅ |
| Hyperparameter configs | ❌ | ✅ |
| Config validation | ❌ | ✅ |
| Unified runner | ❌ | ✅ |

## Algorithms

All 12 original implementations preserved untouched:

| # | Algorithm | File | Lines |
|---|-----------|------|-------|
| 1 | REINFORCE | `REINFORCE.py` | 67 |
| 2 | Vanilla Actor-Critic | `actor_critic.py` | 98 |
| 3 | DQN | `dqn.py` | 115 |
| 4 | PPO | `ppo.py` | 118 |
| 5 | DDPG | `ddpg.py` | 146 |
| 6 | A3C | `a3c.py` | 128 |
| 7 | A2C | `a2c.py` | 186 |
| 8 | ACER | `acer.py` | 148 |
| 9 | SAC | `sac.py` | 172 |
| 10 | PPO-Continuous | `ppo-continuous.py` | 159 |
| 11 | PPO-LSTM | `ppo-lstm.py` | 136 |
| 12 | V-trace | `vtrace.py` | 135 |

## Installation

```bash
pip install -e .

# With plotting support
pip install -e ".[plotting]"

# With RL dependencies
pip install -e ".[rl]"
```

## Quick Start

### Run an algorithm

```bash
python3 REINFORCE.py
python3 dqn.py
python3 ppo.py
```

### Track training metrics

```python
from minimalrl import EpisodeLogger

logger = EpisodeLogger(window_size=100)

for episode in range(10000):
    reward = train_one_episode()
    logger.log_episode(reward, length=steps)

    if episode % 100 == 0:
        print(f"Episode {episode} | Mean: {logger.mean_reward:.1f} | Best: {logger.best_reward:.1f}")

# Export
logger.to_csv("training_log.csv")
print(logger.summary())
```

### Visualize training curves

```python
from minimalrl import ascii_chart, plot_training_curve

# ASCII (zero dependencies)
print(ascii_chart(rewards, width=60, height=15, title="PPO Training"))

# Matplotlib (if installed)
plot_training_curve(rewards, title="PPO on CartPole-v1", save_path="curve.png")
```

### Compare algorithms

```python
from minimalrl import ExperimentTracker, plot_comparison, format_comparison_table

tracker = ExperimentTracker()
tracker.add_run("PPO", ppo_logger)
tracker.add_run("DQN", dqn_logger)

print(tracker.compare())
tracker.to_json("experiment_results.json")

# Visual comparison
plot_comparison({"PPO": ppo_rewards, "DQN": dqn_rewards})
```

### Use hyperparameter configs

```python
from minimalrl.configs import get_config, override_config, list_algorithms

# See all available algorithms
print(list_algorithms())

# Get default config
config = get_config("ppo")
# {'learning_rate': 0.0005, 'gamma': 0.98, 'lmbda': 0.95, ...}

# Override specific params
config = override_config("dqn", learning_rate=0.001, batch_size=64)
```

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Architecture

```
REINFORCE.py, dqn.py, ...   # 12 original algorithm scripts (UNTOUCHED)
minimalrl/
  __init__.py                 # Package exports
  logger.py                   # EpisodeLogger, ExperimentTracker
  visualization.py            # Training curves, ASCII charts, comparison plots
  runner.py                   # ExperimentResult, EnvWrapper, unified runner
  configs.py                  # Hyperparameter configs for all 12 algorithms
  __main__.py                 # python -m minimalrl support
setup.py                      # Package setup
tests/
  test_logger.py              # 25 tests
  test_visualization.py       # 20 tests
  test_runner.py              # 22 tests
  test_configs.py             # 8 tests
```

## Credits

- Original [minimalRL](https://github.com/seungeunrho/minimalRL) by [seungeunrho](https://github.com/seungeunrho) (MIT License)
- Enhanced by [Rlin1027](https://github.com/Rlin1027)

## License

MIT — Same as the original.
