"""Training visualization module for RL algorithms.

This module provides visualization tools for reinforcement learning training curves.
It supports both matplotlib-based plotting and pure ASCII fallback (no dependencies).
"""

from typing import List, Dict, Optional, Tuple
import math


def rolling_average(values: List[float], window: int) -> List[float]:
    """Compute rolling average with padding at the start.

    Args:
        values: List of values to average
        window: Window size for rolling average

    Returns:
        List of averaged values, same length as input

    Examples:
        >>> rolling_average([1, 2, 3, 4, 5], 3)
        [1.0, 1.5, 2.0, 3.0, 4.0]
    """
    if not values:
        return []

    if window <= 0:
        raise ValueError("Window size must be positive")

    if window == 1:
        return list(values)

    result = []
    for i in range(len(values)):
        start_idx = max(0, i - window + 1)
        window_values = values[start_idx:i + 1]
        result.append(sum(window_values) / len(window_values))

    return result


def ascii_chart(
    values: List[float],
    width: int = 60,
    height: int = 20,
    title: str = "",
    use_color: bool = True,
) -> str:
    """Create a pure ASCII line chart with Unicode box-drawing characters.

    Args:
        values: Data points to plot
        width: Chart width in characters
        height: Chart height in lines
        title: Optional chart title
        use_color: Whether to use ANSI color codes

    Returns:
        ASCII art chart as a string

    Examples:
        >>> print(ascii_chart([1, 2, 3, 4, 5]))
        Chart (5 points)
        5.0 ┤    ╭──
        4.5 ┤   ╭╯
        ...
    """
    if not values:
        return "No data to plot"

    if width < 10 or height < 5:
        raise ValueError("Chart dimensions too small (min: 10x5)")

    # Colors
    BLUE = "\033[34m" if use_color else ""
    GRAY = "\033[90m" if use_color else ""
    RESET = "\033[0m" if use_color else ""

    # Calculate value range
    min_val = min(values)
    max_val = max(values)

    # Handle constant values
    if min_val == max_val:
        min_val = max_val - 1
        max_val = max_val + 1

    value_range = max_val - min_val

    # Create title
    title_text = f"{title} ({len(values)} points)" if title else f"Chart ({len(values)} points)"
    lines = [title_text]

    # Box drawing characters
    LINE_CHARS = ["╭", "─", "╮", "│", "╯", "╰", "┤", "┼"]

    # Create grid
    grid = [[' ' for _ in range(width)] for _ in range(height)]

    # Plot points
    for i, value in enumerate(values):
        x = int((i / (len(values) - 1 if len(values) > 1 else 1)) * (width - 1))
        y = height - 1 - int(((value - min_val) / value_range) * (height - 1))

        if 0 <= x < width and 0 <= y < height:
            grid[y][x] = '●'

    # Connect points with lines
    for i in range(len(values) - 1):
        x1 = int((i / (len(values) - 1)) * (width - 1))
        y1 = height - 1 - int(((values[i] - min_val) / value_range) * (height - 1))
        x2 = int(((i + 1) / (len(values) - 1)) * (width - 1))
        y2 = height - 1 - int(((values[i + 1] - min_val) / value_range) * (height - 1))

        # Draw line segments
        if x1 == x2:
            # Vertical line
            for y in range(min(y1, y2), max(y1, y2) + 1):
                if 0 <= y < height and grid[y][x1] == ' ':
                    grid[y][x1] = '│'
        else:
            # Diagonal/horizontal line
            dx = x2 - x1
            dy = y2 - y1
            steps = abs(dx)

            for step in range(steps + 1):
                x = x1 + (step * dx // steps if steps > 0 else 0)
                y = y1 + (step * dy // steps if steps > 0 else 0)

                if 0 <= x < width and 0 <= y < height and grid[y][x] == ' ':
                    # Choose appropriate character based on direction
                    if step == 0 and dy < 0:
                        grid[y][x] = '╭'
                    elif step == 0 and dy > 0:
                        grid[y][x] = '╰'
                    elif step == steps and dy < 0:
                        grid[y][x] = '╮'
                    elif step == steps and dy > 0:
                        grid[y][x] = '╯'
                    else:
                        grid[y][x] = '─'

    # Add Y-axis labels and render grid
    for i, row in enumerate(grid):
        y_value = max_val - (i / (height - 1)) * value_range
        label = f"{y_value:6.1f} "
        line = label + GRAY + "┤" + RESET + BLUE + ''.join(row) + RESET
        lines.append(line)

    return '\n'.join(lines)


def format_comparison_table(
    results: Dict[str, Dict[str, float]]
) -> str:
    """Format algorithm comparison results as an aligned table.

    Args:
        results: Dictionary mapping algorithm names to their metrics
                 Each metric dict should have: mean_reward, best_reward, episodes, time

    Returns:
        Formatted ASCII table

    Examples:
        >>> results = {
        ...     "PPO": {"mean_reward": 487.3, "best_reward": 500.0, "episodes": 10000, "time": 25.3},
        ...     "DQN": {"mean_reward": 456.2, "best_reward": 500.0, "episodes": 10000, "time": 18.7}
        ... }
        >>> print(format_comparison_table(results))
    """
    if not results:
        return "No results to display"

    # Table headers
    headers = ["Algorithm", "Mean Reward", "Best Reward", "Episodes", "Time"]

    # Calculate column widths
    col_widths = [len(h) for h in headers]

    rows = []
    for name, metrics in results.items():
        row = [
            name,
            f"{metrics.get('mean_reward', 0):.1f}",
            f"{metrics.get('best_reward', 0):.1f}",
            f"{metrics.get('episodes', 0)}",
            f"{metrics.get('time', 0):.1f}s",
        ]
        rows.append(row)

        # Update column widths
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    # Build table
    lines = []

    # Header row
    header_line = " | ".join(
        headers[i].ljust(col_widths[i]) for i in range(len(headers))
    )
    lines.append(header_line)

    # Separator
    separator = "─" * len(header_line.replace("|", "┼"))
    lines.append(separator)

    # Data rows
    for row in rows:
        data_line = " | ".join(
            row[i].ljust(col_widths[i]) for i in range(len(row))
        )
        lines.append(data_line)

    return '\n'.join(lines)


def plot_training_curve(
    rewards: List[float],
    title: str = "Training Curve",
    window_size: int = 100,
    save_path: Optional[str] = None,
    show: bool = True,
) -> str:
    """Plot reward vs episode with rolling average.

    If matplotlib is available: creates a plot with raw rewards (light) and smoothed curve (bold).
    If not available: returns ASCII art chart.

    Args:
        rewards: List of per-episode rewards
        title: Plot title
        window_size: Rolling average window size
        save_path: If provided, save figure to this path (PNG)
        show: If True, display the plot (matplotlib only)

    Returns:
        ASCII chart (always returned, even when matplotlib is used)
    """
    if not rewards:
        return "No rewards to plot"

    # Generate ASCII chart (always available)
    ascii_output = ascii_chart(
        rewards,
        width=60,
        height=15,
        title=title,
        use_color=True,
    )

    # Try to use matplotlib if available
    try:
        import matplotlib.pyplot as plt

        # Calculate rolling average
        smoothed = rolling_average(rewards, window_size)

        # Create figure
        plt.figure(figsize=(10, 6))

        # Plot raw rewards with transparency
        plt.plot(rewards, alpha=0.3, color='lightblue', linewidth=1, label='Raw rewards')

        # Plot smoothed curve
        plt.plot(smoothed, color='darkblue', linewidth=2, label=f'Smoothed (window={window_size})')

        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        # Show if requested
        if show:
            plt.show()
        else:
            plt.close()

    except ImportError:
        # Matplotlib not available, ASCII output is already generated
        pass
    except Exception as e:
        # Any other error with matplotlib, fall back to ASCII
        print(f"Warning: matplotlib plotting failed: {e}")

    return ascii_output


def plot_comparison(
    results: Dict[str, List[float]],
    title: str = "Algorithm Comparison",
    window_size: int = 100,
    save_path: Optional[str] = None,
    show: bool = True,
) -> str:
    """Plot multiple algorithms' training curves on the same chart.

    Args:
        results: Dictionary mapping algorithm names to their reward lists
        title: Plot title
        window_size: Rolling average window size
        save_path: If provided, save figure to this path (PNG)
        show: If True, display the plot (matplotlib only)

    Returns:
        ASCII comparison table with statistics
    """
    if not results:
        return "No results to compare"

    # Calculate statistics for ASCII table
    stats = {}
    for name, rewards in results.items():
        if rewards:
            stats[name] = {
                'mean_reward': sum(rewards) / len(rewards),
                'best_reward': max(rewards),
                'episodes': len(rewards),
                'time': 0.0,  # Not tracked here
            }

    ascii_output = format_comparison_table(stats)

    # Try to use matplotlib if available
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        plt.figure(figsize=(12, 6))

        # Color palette
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

        for i, (name, rewards) in enumerate(results.items()):
            if not rewards:
                continue

            color = colors[i % len(colors)]

            # Plot raw rewards with transparency
            plt.plot(rewards, alpha=0.2, color=color, linewidth=1)

            # Plot smoothed curve
            smoothed = rolling_average(rewards, window_size)
            plt.plot(smoothed, color=color, linewidth=2, label=name)

        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        # Show if requested
        if show:
            plt.show()
        else:
            plt.close()

    except ImportError:
        # Matplotlib not available, ASCII output is already generated
        pass
    except Exception as e:
        # Any other error with matplotlib, fall back to ASCII
        print(f"Warning: matplotlib plotting failed: {e}")

    return ascii_output
