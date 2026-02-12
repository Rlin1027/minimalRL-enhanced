"""Allow running as: python -m minimalrl"""
import sys


def main():
    from . import __version__
    from .runner import list_algorithms
    from .configs import ALGORITHM_CONFIGS

    print(f"minimalRL-enhanced v{__version__}")
    print(f"\nAvailable algorithms ({len(list_algorithms())}):")
    for algo in list_algorithms():
        print(f"  - {algo}")
    print(f"\nUsage: Run individual algorithms directly:")
    print(f"  python REINFORCE.py")
    print(f"  python dqn.py")
    print(f"\nOr use the Python API:")
    print(f"  from minimalrl import EpisodeLogger, ascii_chart")
    return 0


if __name__ == "__main__":
    sys.exit(main())
