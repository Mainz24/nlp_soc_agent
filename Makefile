.PHONY: data preflight preflight-static preflight-unit preflight-data preflight-train clean

data:
	uv run python -m soc_agent.cli build-dataset --output-dir data/staging/soc-dsl-parquet --download-public --n-splits 3

preflight:
	uv run python -m soc_agent.cli preflight --stage all

preflight-static:
	uv run python -m soc_agent.cli preflight --stage static

preflight-unit:
	uv run python -m soc_agent.cli preflight --stage unit

preflight-data:
	uv run python -m soc_agent.cli preflight --stage data

preflight-train:
	uv run python -m soc_agent.cli preflight --stage train

clean:
	rm -f .preflight_passed
	rm -rf outputs/preflight_dry_run outputs/trainer_default outputs/train_transformer .pytest_cache .ruff_cache .mypy_cache
	find . -maxdepth 3 -name "*.parquet" -not -path "./tests/fixtures/*" -not -path "./.venv/*" -delete
