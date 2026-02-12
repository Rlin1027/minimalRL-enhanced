"""Hyperparameter configurations for all RL algorithms.

This module provides default configurations for each algorithm in minimalRL.
Each config is a plain dictionary that can be easily modified or overridden.
"""

from typing import Dict, List

# REINFORCE Configuration
REINFORCE_CONFIG = {
    "learning_rate": 0.0002,
    "gamma": 0.98,
    "env": "CartPole-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 128,
}

# DQN Configuration
DQN_CONFIG = {
    "learning_rate": 0.0005,
    "gamma": 0.98,
    "buffer_limit": 50000,
    "batch_size": 32,
    "env": "CartPole-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 128,
    "epsilon_start": 0.08,
    "epsilon_end": 0.01,
    "epsilon_decay": 200,
    "train_start": 2000,
    "train_freq": 10,
}

# PPO Configuration
PPO_CONFIG = {
    "learning_rate": 0.0005,
    "gamma": 0.98,
    "lmbda": 0.95,
    "eps_clip": 0.1,
    "K_epoch": 3,
    "T_horizon": 20,
    "env": "CartPole-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 256,
}

# Actor-Critic Configuration
ACTOR_CRITIC_CONFIG = {
    "learning_rate": 0.0002,
    "gamma": 0.98,
    "n_rollout": 10,
    "env": "CartPole-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 256,
}

# DDPG Configuration
DDPG_CONFIG = {
    "lr_mu": 0.0005,
    "lr_q": 0.001,
    "gamma": 0.99,
    "batch_size": 32,
    "buffer_limit": 50000,
    "tau": 0.005,
    "env": "Pendulum-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size_mu": 128,
    "hidden_size_q": 64,
    "train_start": 2000,
    "train_freq": 10,
    "max_episode_steps": 200,
}

# A3C Configuration
A3C_CONFIG = {
    "n_train_processes": 3,
    "learning_rate": 0.0002,
    "update_interval": 5,
    "gamma": 0.98,
    "max_train_ep": 300,
    "max_test_ep": 400,
    "env": "CartPole-v1",
    "print_interval": 20,
    "hidden_size": 256,
}

# A2C Configuration
A2C_CONFIG = {
    "n_train_processes": 3,
    "learning_rate": 0.0002,
    "update_interval": 5,
    "gamma": 0.98,
    "max_train_steps": 60000,
    "env": "CartPole-v1",
    "print_interval": 500,
    "hidden_size": 256,
}

# ACER Configuration
ACER_CONFIG = {
    "learning_rate": 0.0002,
    "gamma": 0.98,
    "buffer_limit": 6000,
    "rollout_len": 10,
    "batch_size": 4,
    "c": 1.0,
    "env": "CartPole-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 256,
    "train_start": 500,
}

# SAC Configuration
SAC_CONFIG = {
    "lr_pi": 0.0005,
    "lr_q": 0.001,
    "init_alpha": 0.01,
    "gamma": 0.98,
    "batch_size": 32,
    "buffer_limit": 50000,
    "tau": 0.01,
    "target_entropy": -1.0,
    "lr_alpha": 0.001,
    "env": "Pendulum-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 128,
    "train_start": 1000,
    "train_freq": 20,
}

# PPO-Continuous Configuration
PPO_CONTINUOUS_CONFIG = {
    "learning_rate": 0.0003,
    "gamma": 0.9,
    "lmbda": 0.9,
    "eps_clip": 0.2,
    "K_epoch": 10,
    "rollout_len": 3,
    "buffer_size": 10,
    "minibatch_size": 32,
    "env": "Pendulum-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 128,
    "max_episode_steps": 200,
}

# V-trace Configuration
VTRACE_CONFIG = {
    "learning_rate": 0.0005,
    "gamma": 0.98,
    "T_horizon": 20,
    "clip_rho_threshold": 1.0,
    "clip_c_threshold": 1.0,
    "env": "CartPole-v1",
    "max_episodes": 10000,
    "print_interval": 20,
    "hidden_size": 256,
}

# Master dictionary mapping algorithm names to configs
ALGORITHM_CONFIGS = {
    "reinforce": REINFORCE_CONFIG,
    "dqn": DQN_CONFIG,
    "ppo": PPO_CONFIG,
    "actor_critic": ACTOR_CRITIC_CONFIG,
    "ddpg": DDPG_CONFIG,
    "a3c": A3C_CONFIG,
    "a2c": A2C_CONFIG,
    "acer": ACER_CONFIG,
    "sac": SAC_CONFIG,
    "ppo_continuous": PPO_CONTINUOUS_CONFIG,
    "vtrace": VTRACE_CONFIG,
}


def get_config(algorithm: str) -> Dict:
    """Get default config for algorithm.

    Args:
        algorithm: Name of the algorithm (e.g., 'reinforce', 'dqn', 'ppo')

    Returns:
        Dictionary containing the algorithm's default configuration

    Raises:
        KeyError: If algorithm name is not recognized
    """
    if algorithm not in ALGORITHM_CONFIGS:
        raise KeyError(
            f"Unknown algorithm '{algorithm}'. "
            f"Available algorithms: {list_algorithms()}"
        )
    # Return a copy to prevent accidental modification of the original
    return ALGORITHM_CONFIGS[algorithm].copy()


def list_algorithms() -> List[str]:
    """Return list of available algorithm names.

    Returns:
        Sorted list of algorithm names
    """
    return sorted(ALGORITHM_CONFIGS.keys())


def override_config(algorithm: str, **overrides) -> Dict:
    """Get config with overrides applied.

    Args:
        algorithm: Name of the algorithm
        **overrides: Keyword arguments to override default values

    Returns:
        Dictionary with overrides applied to the default config

    Raises:
        KeyError: If algorithm name is not recognized
    """
    config = get_config(algorithm)
    config.update(overrides)
    return config


def validate_config(config: Dict) -> List[str]:
    """Return list of warnings/issues with config.

    Args:
        config: Configuration dictionary to validate

    Returns:
        List of warning/issue strings. Empty list if config is valid.
    """
    warnings = []

    # Check for common required fields
    required_fields = ["gamma", "env"]
    for field in required_fields:
        if field not in config:
            warnings.append(f"Missing required field: {field}")

    # learning_rate can appear as lr_mu/lr_q/lr_pi etc. in some algorithms
    lr_fields = [k for k in config if k.startswith("lr") or k == "learning_rate"]
    if not lr_fields:
        warnings.append("Missing required field: learning_rate")

    # Validate value ranges
    if "learning_rate" in config:
        lr = config["learning_rate"]
        if not isinstance(lr, (int, float)) or lr <= 0:
            warnings.append(f"learning_rate must be positive, got {lr}")

    if "gamma" in config:
        gamma = config["gamma"]
        if not isinstance(gamma, (int, float)) or not (0 <= gamma <= 1):
            warnings.append(f"gamma must be in [0, 1], got {gamma}")

    if "batch_size" in config:
        batch_size = config["batch_size"]
        if not isinstance(batch_size, int) or batch_size <= 0:
            warnings.append(f"batch_size must be a positive integer, got {batch_size}")

    if "buffer_limit" in config:
        buffer_limit = config["buffer_limit"]
        if not isinstance(buffer_limit, int) or buffer_limit <= 0:
            warnings.append(f"buffer_limit must be a positive integer, got {buffer_limit}")

    # Check for buffer_limit > batch_size if both present
    if "buffer_limit" in config and "batch_size" in config:
        if config["buffer_limit"] < config["batch_size"]:
            warnings.append(
                f"buffer_limit ({config['buffer_limit']}) should be >= "
                f"batch_size ({config['batch_size']})"
            )

    return warnings
