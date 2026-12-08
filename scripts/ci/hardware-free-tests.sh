#!/usr/bin/env bash
# The hardware-free Python tests, exactly as the `hardware-free-tests` job runs them.
#
# The commands live here and the workflow calls this file, so a local run and the job cannot
# drift apart: there is one copy of the invocation, and it is this one. That matters here more
# than anywhere else, because the list of files and the list of ignores are the whole content of
# the job -- an import that only resolves under one of them fails CI and passes locally.
#
# `uv run` wants a writable cache; `env-wright.sh` sets UV_CACHE_DIR for local development.
#
# Bounded at twice the time it takes: 96 s on a green CI run, so four minutes here, and eight for
# the job. It is worth having in the script as well as in the workflow, because a silent stall is
# exactly what this suite did once: it sat at 26% for eighteen minutes with no output at all
# until the job's own timeout killed it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "+ timeout 240 uv run --no-sync python -m pytest -q tests models/gaudi/tests/... (see below)"
timeout 240 uv run --no-sync python -m pytest -q tests \
  models/gaudi/tests/test_ds41_draft_tables.py \
  models/gaudi/tests/test_moe_id_bounds.py \
  models/gaudi/tests/test_gguf.py \
  models/gaudi/tests/test_ml4_cache.py \
  models/gaudi/tests/test_qwen_checkpoint.py \
  models/gaudi/tests/test_qwen_mrope.py \
  models/gaudi/tests/test_qwen_vision.py \
  models/gaudi/tests/test_qwen_vision_preprocess.py \
  models/gaudi/tests/test_qwen_vision_rope_binding.py \
  models/gaudi/tests/test_sampling_plan.py \
  models/gaudi/tests/test_scratch_recipe_compile.py \
  models/gaudi/tests/test_synapse_wait.py \
  models/gaudi/tests/test_trace.py \
  --ignore=tests/recipe_fuzz \
  --ignore=tests/test_backend_plans.py \
  --ignore=tests/test_bench_cli.py \
  --ignore=tests/test_bench_plots.py \
  --ignore=tests/test_deepseek_v41_codec.py \
  --ignore=tests/test_deepseek_v41_media.py \
  --ignore=tests/test_demo_ui.py \
  --ignore=tests/test_distributed_http.py \
  --ignore=tests/test_glm_media.py \
  --ignore=tests/test_glm_recipe.py \
  --ignore=tests/test_http_logprobs.py \
  --ignore=tests/test_recipe_http.py \
  --ignore=tests/test_recipe_media.py \
  --ignore=tests/test_recipe_media_cache.py \
  --ignore=tests/test_recipe_media_preparation.py \
  --ignore=tests/test_server_media.py
