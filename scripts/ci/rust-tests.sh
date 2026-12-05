#!/usr/bin/env bash
# The Rust test suite, exactly as the `clippy` job runs it.
#
# The commands live here and the workflow calls this file, so a local run and the job cannot
# drift apart: there is one copy of the invocation, and it is this one.
#
# Bounded at twice the time it takes: 64 s on a green CI run, so four minutes here, and the job's
# `timeout-minutes` of five covers the whole job. A run that reaches either bound is hung.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "+ timeout 240 cargo test --locked --workspace"
timeout 240 cargo test --locked --workspace
