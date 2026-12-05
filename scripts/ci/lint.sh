#!/usr/bin/env bash
# Lint and type-check the Python, exactly as the `lint-and-types` job runs them.
#
# The commands live here and the workflow calls this file, so a local run and the job cannot
# drift apart: there is one copy of the invocation, and it is this one.
#
# `uv run` wants a writable cache; `env-wright.sh` sets UV_CACHE_DIR for local development.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "+ uv run --no-sync ruff check ."
uv run --no-sync ruff check .

echo "+ uv run --no-sync ty check"
uv run --no-sync ty check
