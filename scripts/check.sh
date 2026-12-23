#!/usr/bin/env bash
# Run the complete validation suite: type check, lint, format check, tests.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> pyright (strict)"
uv run pyright
echo "==> ruff check"
uv run ruff check .
echo "==> ruff format --check"
uv run ruff format --check .
echo "==> pytest"
uv run pytest
echo "All checks passed."
