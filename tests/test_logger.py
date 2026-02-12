"""Tests for the training metrics logger."""

import pytest
import tempfile
import os
import sys
from io import StringIO

from minimalrl.logger import EpisodeLogger, ExperimentTracker


class TestEpisodeLogger:
    """Test suite for EpisodeLogger class."""

    def test_log_episode_basic(self):
        """Test basic episode logging."""
        logger = EpisodeLogger()
        logger.log_episode(reward=10.5, length=100)

        assert logger.total_episodes == 1
        assert logger.mean_reward == 10.5
        assert logger.best_reward == 10.5

    def test_log_multiple_episodes(self):
        """Test logging multiple episodes."""
        logger = EpisodeLogger()
        rewards = [10.0, 20.0, 30.0, 40.0, 50.0]

        for i, reward in enumerate(rewards):
            logger.log_episode(reward=reward, length=100 + i)

        assert logger.total_episodes == 5
        assert logger.mean_reward == 30.0
        assert logger.best_reward == 50.0

    def test_mean_reward_rolling_window(self):
        """Test that mean_reward uses rolling window correctly."""
        logger = EpisodeLogger(window_size=3)

        # Log 5 episodes
        for reward in [10.0, 20.0, 30.0, 40.0, 50.0]:
            logger.log_episode(reward=reward)

        # Mean should only be over last 3 episodes: (30 + 40 + 50) / 3 = 40
        assert logger.mean_reward == 40.0
        assert logger.total_episodes == 5

    def test_best_reward(self):
        """Test that best_reward tracks the maximum."""
        logger = EpisodeLogger()

        logger.log_episode(reward=10.0)
        assert logger.best_reward == 10.0

        logger.log_episode(reward=100.0)
        assert logger.best_reward == 100.0

        logger.log_episode(reward=50.0)
        assert logger.best_reward == 100.0

    def test_log_step_loss_tracking(self):
        """Test logging training step losses."""
        logger = EpisodeLogger()

        logger.log_step(loss=0.5)
        logger.log_step(loss=0.3)
        logger.log_step(loss=0.1)

        # Check that steps are stored
        assert len(logger._step_data) == 3
        assert logger._step_data[0]['loss'] == 0.5
        assert logger._step_data[1]['loss'] == 0.3
        assert logger._step_data[2]['loss'] == 0.1

    def test_extra_metrics_kwargs(self):
        """Test logging extra metrics via kwargs."""
        logger = EpisodeLogger()

        logger.log_episode(reward=10.0, length=100, epsilon=0.5, loss=0.2)
        logger.log_episode(reward=20.0, length=150, epsilon=0.3, loss=0.1)

        # Check that extra metrics are tracked
        assert 'epsilon' in logger._metric_names
        assert 'loss' in logger._metric_names

        # Check episode data contains extra metrics
        assert logger._episodes[0]['epsilon'] == 0.5
        assert logger._episodes[0]['loss'] == 0.2

    def test_summary_statistics(self):
        """Test summary() returns correct statistics."""
        logger = EpisodeLogger(window_size=3)

        logger.log_episode(reward=10.0, length=100)
        logger.log_episode(reward=20.0, length=150)
        logger.log_episode(reward=30.0, length=200)

        summary = logger.summary()

        assert summary['total_episodes'] == 3
        assert summary['mean_reward'] == 20.0
        assert summary['best_reward'] == 30.0
        assert 'std_reward' in summary
        assert 'mean_length' in summary
        assert 'total_time' in summary

    def test_to_csv_and_from_csv_roundtrip(self):
        """Test CSV export and import roundtrip."""
        logger = EpisodeLogger()

        # Log some episodes
        logger.log_episode(reward=10.0, length=100)
        logger.log_episode(reward=20.0, length=150)
        logger.log_episode(reward=30.0, length=200)

        # Export to CSV
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            csv_path = f.name

        try:
            logger.to_csv(csv_path)

            # Import from CSV
            loaded_logger = EpisodeLogger.from_csv(csv_path)

            # Verify data matches
            assert loaded_logger.total_episodes == 3
            assert loaded_logger.mean_reward == logger.mean_reward
            assert loaded_logger.best_reward == logger.best_reward
            assert len(loaded_logger._episodes) == 3
        finally:
            os.unlink(csv_path)

    def test_csv_with_extra_metrics(self):
        """Test CSV export/import with extra metrics."""
        logger = EpisodeLogger()

        logger.log_episode(reward=10.0, length=100, epsilon=0.9, loss=0.5)
        logger.log_episode(reward=20.0, length=150, epsilon=0.5, loss=0.3)

        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            csv_path = f.name

        try:
            logger.to_csv(csv_path)
            loaded_logger = EpisodeLogger.from_csv(csv_path)

            # Check extra metrics are preserved
            assert loaded_logger._episodes[0]['epsilon'] == 0.9
            assert loaded_logger._episodes[0]['loss'] == 0.5
            assert loaded_logger._episodes[1]['epsilon'] == 0.5
            assert loaded_logger._episodes[1]['loss'] == 0.3
        finally:
            os.unlink(csv_path)

    def test_to_dict_serializable(self):
        """Test to_dict() returns serializable data."""
        logger = EpisodeLogger()

        logger.log_episode(reward=10.0, length=100)
        logger.log_step(loss=0.5)

        data = logger.to_dict()

        assert 'window_size' in data
        assert 'episodes' in data
        assert 'step_data' in data
        assert 'summary' in data

        # Should be JSON-serializable
        import json
        json_str = json.dumps(data)
        assert json_str is not None

    def test_print_report(self):
        """Test print_report outputs to stderr."""
        logger = EpisodeLogger()

        logger.log_episode(reward=10.0, length=100)

        # Capture stderr
        old_stderr = sys.stderr
        sys.stderr = StringIO()

        try:
            logger.print_report()
            output = sys.stderr.getvalue()

            # Check that output contains expected information
            assert 'Episode' in output
            assert 'Mean Reward' in output
            assert '10.00' in output
        finally:
            sys.stderr = old_stderr

    def test_total_episodes_count(self):
        """Test total_episodes accurately counts episodes."""
        logger = EpisodeLogger()

        assert logger.total_episodes == 0

        for i in range(10):
            logger.log_episode(reward=float(i))

        assert logger.total_episodes == 10

    def test_empty_logger_defaults(self):
        """Test that empty logger returns sensible defaults."""
        logger = EpisodeLogger()

        assert logger.total_episodes == 0
        assert logger.mean_reward == 0.0
        assert logger.best_reward == 0.0

        summary = logger.summary()
        assert summary['total_episodes'] == 0
        assert summary['mean_reward'] == 0.0
        assert summary['best_reward'] == 0.0

    def test_time_tracking(self):
        """Test that time tracking works."""
        import time

        logger = EpisodeLogger()

        logger.log_episode(reward=10.0)
        time.sleep(0.1)
        logger.log_episode(reward=20.0)

        # Check that time_elapsed increases
        assert logger._episodes[0]['time_elapsed'] >= 0
        assert logger._episodes[1]['time_elapsed'] > logger._episodes[0]['time_elapsed']

    def test_large_number_of_episodes(self):
        """Test performance with large number of episodes."""
        logger = EpisodeLogger(window_size=100)

        # Log 1000 episodes
        for i in range(1000):
            logger.log_episode(reward=float(i))

        assert logger.total_episodes == 1000
        # Mean should be over last 100 episodes: avg(900-999) = 949.5
        assert logger.mean_reward == 949.5

    def test_window_size_customization(self):
        """Test custom window size works correctly."""
        logger = EpisodeLogger(window_size=5)

        for i in range(10):
            logger.log_episode(reward=float(i))

        # Mean should be over last 5: (5+6+7+8+9)/5 = 7.0
        assert logger.mean_reward == 7.0

    def test_print_report_with_interval(self):
        """Test print_report respects interval parameter."""
        logger = EpisodeLogger()

        # Capture stderr
        old_stderr = sys.stderr

        try:
            # Log 5 episodes with interval=3
            for i in range(5):
                logger.log_episode(reward=float(i))

                sys.stderr = StringIO()
                logger.print_report(interval=3)
                output = sys.stderr.getvalue()

                # Should only print on episodes 3 and 6
                if i + 1 == 3:
                    assert len(output) > 0
                else:
                    assert len(output) == 0
        finally:
            sys.stderr = old_stderr

    def test_csv_empty_logger(self):
        """Test CSV export of empty logger."""
        logger = EpisodeLogger()

        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            csv_path = f.name

        try:
            logger.to_csv(csv_path)

            # File should exist and have header
            with open(csv_path, 'r') as f:
                content = f.read()
                assert 'episode' in content
                assert 'reward' in content
        finally:
            os.unlink(csv_path)

    def test_invalid_window_size(self):
        """Test that invalid window size raises error."""
        with pytest.raises(ValueError):
            EpisodeLogger(window_size=0)

        with pytest.raises(ValueError):
            EpisodeLogger(window_size=-1)


class TestExperimentTracker:
    """Test suite for ExperimentTracker class."""

    def test_experiment_tracker_add_run(self):
        """Test adding runs to experiment tracker."""
        tracker = ExperimentTracker()

        logger1 = EpisodeLogger()
        logger1.log_episode(reward=10.0)
        logger1.log_episode(reward=20.0)

        tracker.add_run("run1", logger1)

        assert "run1" in tracker.runs
        assert tracker.runs["run1"]['summary']['total_episodes'] == 2

    def test_experiment_tracker_compare(self):
        """Test comparison of multiple runs."""
        tracker = ExperimentTracker()

        # Create two runs
        logger1 = EpisodeLogger()
        for i in range(5):
            logger1.log_episode(reward=10.0 + i)

        logger2 = EpisodeLogger()
        for i in range(5):
            logger2.log_episode(reward=20.0 + i)

        tracker.add_run("run1", logger1)
        tracker.add_run("run2", logger2)

        comparison = tracker.compare()

        # Check that comparison contains both runs
        assert "run1" in comparison
        assert "run2" in comparison
        assert "Episodes" in comparison
        assert "Mean Reward" in comparison

    def test_experiment_tracker_to_json_roundtrip(self):
        """Test JSON export and import roundtrip."""
        tracker = ExperimentTracker()

        logger1 = EpisodeLogger()
        logger1.log_episode(reward=10.0, length=100)
        logger1.log_episode(reward=20.0, length=150)

        tracker.add_run("test_run", logger1)

        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            json_path = f.name

        try:
            tracker.to_json(json_path)

            # Load from JSON
            loaded_tracker = ExperimentTracker.from_json(json_path)

            # Verify data matches
            assert "test_run" in loaded_tracker.runs
            assert loaded_tracker.runs["test_run"]['summary']['total_episodes'] == 2
        finally:
            os.unlink(json_path)

    def test_duplicate_run_name_raises(self):
        """Test that adding duplicate run name raises error."""
        tracker = ExperimentTracker()

        logger1 = EpisodeLogger()
        logger1.log_episode(reward=10.0)

        tracker.add_run("run1", logger1)

        logger2 = EpisodeLogger()
        logger2.log_episode(reward=20.0)

        with pytest.raises(ValueError):
            tracker.add_run("run1", logger2)

    def test_empty_tracker_compare(self):
        """Test compare() on empty tracker."""
        tracker = ExperimentTracker()

        comparison = tracker.compare()
        assert "No runs to compare" in comparison
