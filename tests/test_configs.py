"""Tests for the hyperparameter configuration system."""

import pytest
from minimalrl.configs import (
    get_config,
    list_algorithms,
    override_config,
    validate_config,
    ALGORITHM_CONFIGS,
    REINFORCE_CONFIG,
    DQN_CONFIG,
    PPO_CONFIG,
    SAC_CONFIG,
)


class TestConfigSystem:
    """Test suite for configuration system."""

    def test_all_algorithms_have_configs(self):
        """Test that all algorithms are registered in ALGORITHM_CONFIGS."""
        expected_algorithms = [
            "reinforce", "dqn", "ppo", "actor_critic", "ddpg",
            "a3c", "a2c", "acer", "sac", "ppo_continuous", "vtrace"
        ]

        for algo in expected_algorithms:
            assert algo in ALGORITHM_CONFIGS

    def test_get_config_returns_copy(self):
        """Test that get_config returns a copy, not a reference."""
        config1 = get_config("reinforce")
        config2 = get_config("reinforce")

        # Modify config1
        config1["learning_rate"] = 999.0

        # config2 should be unchanged
        assert config2["learning_rate"] == REINFORCE_CONFIG["learning_rate"]
        assert config2["learning_rate"] != 999.0

    def test_get_config_unknown_raises(self):
        """Test that get_config raises KeyError for unknown algorithm."""
        with pytest.raises(KeyError) as exc_info:
            get_config("unknown_algorithm")

        assert "Unknown algorithm" in str(exc_info.value)
        assert "Available algorithms" in str(exc_info.value)

    def test_list_algorithms_returns_all(self):
        """Test that list_algorithms returns all registered algorithms."""
        algorithms = list_algorithms()

        assert len(algorithms) == 11
        assert "reinforce" in algorithms
        assert "dqn" in algorithms
        assert "ppo" in algorithms
        assert "sac" in algorithms
        assert "vtrace" in algorithms

        # Should be sorted
        assert algorithms == sorted(algorithms)

    def test_override_config_applies_overrides(self):
        """Test that override_config correctly applies overrides."""
        config = override_config("reinforce", learning_rate=0.001, gamma=0.99)

        assert config["learning_rate"] == 0.001
        assert config["gamma"] == 0.99

        # Original should be unchanged
        assert REINFORCE_CONFIG["learning_rate"] == 0.0002
        assert REINFORCE_CONFIG["gamma"] == 0.98

    def test_override_config_preserves_defaults(self):
        """Test that override_config preserves non-overridden defaults."""
        config = override_config("dqn", learning_rate=0.001)

        # Overridden value
        assert config["learning_rate"] == 0.001

        # Preserved defaults
        assert config["gamma"] == DQN_CONFIG["gamma"]
        assert config["batch_size"] == DQN_CONFIG["batch_size"]
        assert config["buffer_limit"] == DQN_CONFIG["buffer_limit"]

    def test_validate_config_missing_required_fields(self):
        """Test that validate_config catches missing required fields."""
        # Config missing required fields
        incomplete_config = {"max_episodes": 1000}

        warnings = validate_config(incomplete_config)

        assert len(warnings) > 0
        assert any("learning_rate" in w for w in warnings)
        assert any("gamma" in w for w in warnings)
        assert any("env" in w for w in warnings)

    def test_each_config_has_learning_rate(self):
        """Test that each algorithm config has learning_rate field."""
        for algo in list_algorithms():
            config = get_config(algo)

            # All configs should have learning_rate or lr_* variants
            has_lr = (
                "learning_rate" in config or
                "lr_pi" in config or
                "lr_mu" in config
            )
            assert has_lr, f"{algo} config missing learning rate"

    def test_each_config_has_gamma(self):
        """Test that each algorithm config has gamma field."""
        for algo in list_algorithms():
            config = get_config(algo)
            assert "gamma" in config, f"{algo} config missing gamma"

    def test_each_config_has_env(self):
        """Test that each algorithm config has env field."""
        for algo in list_algorithms():
            config = get_config(algo)
            assert "env" in config, f"{algo} config missing env"

    def test_reinforce_config_matches_original(self):
        """Test that REINFORCE config matches original file values."""
        config = get_config("reinforce")

        assert config["learning_rate"] == 0.0002
        assert config["gamma"] == 0.98
        assert config["env"] == "CartPole-v1"
        assert config["max_episodes"] == 10000
        assert config["print_interval"] == 20
        assert config["hidden_size"] == 128

    def test_dqn_config_matches_original(self):
        """Test that DQN config matches original file values."""
        config = get_config("dqn")

        assert config["learning_rate"] == 0.0005
        assert config["gamma"] == 0.98
        assert config["buffer_limit"] == 50000
        assert config["batch_size"] == 32
        assert config["env"] == "CartPole-v1"
        assert config["max_episodes"] == 10000
        assert config["print_interval"] == 20

    def test_ppo_config_matches_original(self):
        """Test that PPO config matches original file values."""
        config = get_config("ppo")

        assert config["learning_rate"] == 0.0005
        assert config["gamma"] == 0.98
        assert config["lmbda"] == 0.95
        assert config["eps_clip"] == 0.1
        assert config["K_epoch"] == 3
        assert config["T_horizon"] == 20
        assert config["env"] == "CartPole-v1"

    def test_sac_config_matches_original(self):
        """Test that SAC config matches original file values."""
        config = get_config("sac")

        assert config["lr_pi"] == 0.0005
        assert config["lr_q"] == 0.001
        assert config["init_alpha"] == 0.01
        assert config["gamma"] == 0.98
        assert config["batch_size"] == 32
        assert config["buffer_limit"] == 50000
        assert config["tau"] == 0.01
        assert config["target_entropy"] == -1.0
        assert config["env"] == "Pendulum-v1"


class TestConfigValidation:
    """Test suite for config validation."""

    def test_validate_config_invalid_learning_rate(self):
        """Test that negative learning rate is caught."""
        config = {
            "learning_rate": -0.001,
            "gamma": 0.99,
            "env": "CartPole-v1",
        }

        warnings = validate_config(config)
        assert any("learning_rate must be positive" in w for w in warnings)

    def test_validate_config_invalid_gamma(self):
        """Test that gamma outside [0,1] is caught."""
        config = {
            "learning_rate": 0.001,
            "gamma": 1.5,
            "env": "CartPole-v1",
        }

        warnings = validate_config(config)
        assert any("gamma must be in [0, 1]" in w for w in warnings)

    def test_validate_config_invalid_batch_size(self):
        """Test that invalid batch_size is caught."""
        config = {
            "learning_rate": 0.001,
            "gamma": 0.99,
            "env": "CartPole-v1",
            "batch_size": -10,
        }

        warnings = validate_config(config)
        assert any("batch_size must be a positive integer" in w for w in warnings)

    def test_validate_config_buffer_smaller_than_batch(self):
        """Test that buffer_limit < batch_size is caught."""
        config = {
            "learning_rate": 0.001,
            "gamma": 0.99,
            "env": "CartPole-v1",
            "buffer_limit": 10,
            "batch_size": 32,
        }

        warnings = validate_config(config)
        assert any("buffer_limit" in w and "batch_size" in w for w in warnings)

    def test_validate_config_valid_returns_empty(self):
        """Test that valid config returns no warnings."""
        config = get_config("reinforce")

        warnings = validate_config(config)
        assert len(warnings) == 0

    def test_validate_all_default_configs(self):
        """Test that all default configs are valid."""
        for algo in list_algorithms():
            config = get_config(algo)
            warnings = validate_config(config)

            # All default configs should be valid
            assert len(warnings) == 0, f"{algo} config has warnings: {warnings}"


class TestSpecificConfigs:
    """Test specific algorithm configurations."""

    def test_actor_critic_config(self):
        """Test Actor-Critic config values."""
        config = get_config("actor_critic")

        assert config["learning_rate"] == 0.0002
        assert config["gamma"] == 0.98
        assert config["n_rollout"] == 10
        assert config["hidden_size"] == 256

    def test_ddpg_config(self):
        """Test DDPG config values."""
        config = get_config("ddpg")

        assert config["lr_mu"] == 0.0005
        assert config["lr_q"] == 0.001
        assert config["tau"] == 0.005
        assert config["env"] == "Pendulum-v1"

    def test_a3c_config(self):
        """Test A3C config values."""
        config = get_config("a3c")

        assert config["n_train_processes"] == 3
        assert config["learning_rate"] == 0.0002
        assert config["update_interval"] == 5
        assert config["max_train_ep"] == 300

    def test_a2c_config(self):
        """Test A2C config values."""
        config = get_config("a2c")

        assert config["n_train_processes"] == 3
        assert config["learning_rate"] == 0.0002
        assert config["max_train_steps"] == 60000

    def test_acer_config(self):
        """Test ACER config values."""
        config = get_config("acer")

        assert config["learning_rate"] == 0.0002
        assert config["rollout_len"] == 10
        assert config["batch_size"] == 4
        assert config["c"] == 1.0

    def test_ppo_continuous_config(self):
        """Test PPO-Continuous config values."""
        config = get_config("ppo_continuous")

        assert config["learning_rate"] == 0.0003
        assert config["gamma"] == 0.9
        assert config["lmbda"] == 0.9
        assert config["eps_clip"] == 0.2
        assert config["K_epoch"] == 10

    def test_vtrace_config(self):
        """Test V-trace config values."""
        config = get_config("vtrace")

        assert config["learning_rate"] == 0.0005
        assert config["T_horizon"] == 20
        assert config["clip_rho_threshold"] == 1.0
        assert config["clip_c_threshold"] == 1.0
