#!/usr/bin/env bash
# Clippy, exactly as the `clippy` job runs it.
#
# The commands live here and the workflow calls this file, so a local run and the job cannot
# drift apart: there is one copy of the invocation, and it is this one.
#
# Bounded at twice the time it takes: 37 s on a green CI run, so four minutes here, and the job's
# own `timeout-minutes` is five. A run that reaches either bound is hung, and a hang should cost
# minutes, not the twenty the job used to allow.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "+ timeout 240 cargo clippy --locked --workspace --all-targets -- -D warnings"
timeout 240 cargo clippy --locked --workspace --all-targets -- -D warnings
