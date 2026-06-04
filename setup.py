from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="adaptrl",
    version="1.0.0",
    description="Sample-Efficient Meta-RL with MAML and Policy Distillation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Your Name",
    author_email="your@email.com",
    url="https://github.com/yourusername/AdaptRL",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(exclude=["tests*", "scripts*"]),
    install_requires=[
        "torch>=2.0.0",
        "gymnasium>=0.29.0",
        "mujoco>=3.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "higher>=0.2.1",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tensorboard>=2.13.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "black>=23.0", "isort>=5.12", "flake8>=6.0"],
        "wandb": ["wandb>=0.15.0"],
    },
    entry_points={
        "console_scripts": [
            "adaptrl-train=scripts.train_maml:main",
            "adaptrl-eval=scripts.evaluate:main",
            "adaptrl-distill=scripts.distill_policy:main",
        ]
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
