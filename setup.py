from setuptools import setup, find_packages

setup(
    name="minimalrl-enhanced",
    version="1.0.0",
    description="Training utilities for minimalRL: logging, visualization, and experiment tracking",
    packages=find_packages(),
    python_requires=">=3.7",
    extras_require={
        "plotting": ["matplotlib>=3.0"],
        "rl": ["torch>=1.0", "gymnasium>=0.26"],
    },
)
