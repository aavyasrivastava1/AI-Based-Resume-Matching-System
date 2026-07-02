.PHONY: setup run test clean

setup:
	bash scripts/setup_env.sh

run:
	bash run.sh

test:
	@bash -c 'source .venv/bin/activate 2>/dev/null || bash scripts/setup_env.sh; PYTHONPATH=. pytest -q'

clean:
	rm -rf .venv data/index __pycache__ app/__pycache__ app/**/__pycache__ .pytest_cache
