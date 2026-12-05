#!/usr/bin/env bash
# Everything CI checks, in one run, stopping at the first failure.
#
# This is the local stand-in for a push: if it passes here, the checks job has nothing to say.
# `macos-cfg.sh` is the one part CI does not run -- see that file.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

for name in clippy rust-tests hardware-free-tests lint macos-cfg; do
  echo
  echo "=== $name ==="
  "scripts/ci/$name.sh"
done
