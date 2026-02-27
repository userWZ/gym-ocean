from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="gym-ocean",
    version="0.1.0",
    author="Wang Zihao",
    author_email="your.email@example.com",
    description="A Gymnasium environment for underwater vehicle navigation and control",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/gym-ocean",
    packages=find_packages(exclude=["test*", "examples*", "documents*", "build*"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "gymnasium>=0.29.0",
        "numpy>=1.21.0",
        "matplotlib>=3.5.0",
        "scipy>=1.7.0",
        "scikit-image>=0.19.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=3.0",
            "black>=22.0",
            "flake8>=4.0",
        ],
        "training": [
            "stable-baselines3>=2.0.0",
            "torch>=1.12.0",
            "tensorboard>=2.10.0",
        ],
    },
    # Note: Gymnasium environment registration is done in gym_ocean/__init__.py
    # via direct calls to gymnasium.envs.registration.register()
    # No entry_points needed for Gymnasium >= 0.26
)
