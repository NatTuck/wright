#!/usr/bin/env bash
# Clippy, exactly as the `clippy` job runs it.
#
# The commands live here and the workflow calls this file, so a local run and the job cannot
# drift apart: there is one copy of the invocation, and it is this one.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "+ cargo clippy --locked --workspace --all-targets -- -D warnings"
cargo clippy --locked --workspace --all-targets -- -D warnings
