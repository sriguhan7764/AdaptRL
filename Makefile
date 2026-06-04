.PHONY: install install-dev test lint format train-maml train-ppo evaluate clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev,wandb]"

test:
	pytest tests/ -v --cov=adaptrl --cov-report=term-missing

lint:
	flake8 adaptrl/ scripts/ tests/ --max-line-length=100

format:
	black adaptrl/ scripts/ tests/ --line-length=100
	isort adaptrl/ scripts/ tests/

train-maml:
	python scripts/train_maml.py \
		--env halfcheetah \
		--config configs/maml.yaml \
		--output-dir outputs/maml_halfcheetah \
		--seed 42

train-ppo:
	python scripts/train_ppo_baseline.py \
		--env-task halfcheetah:velocity:1.0 \
		--config configs/ppo_baseline.yaml \
		--output-dir outputs/ppo_halfcheetah

evaluate:
	python scripts/evaluate.py \
		--checkpoint outputs/maml_halfcheetah/best_meta_policy.pt \
		--algorithm maml \
		--env halfcheetah \
		--num-adapt-steps 5

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	find . -name "*.pyc" -delete; \
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ .coverage
