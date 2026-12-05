#!/usr/bin/env bash
# Check what would break the macOS build before it reaches CI.
#
# The `lint-and-types` job runs on macOS, and resin-py gates several modules on
# `target_os = "linux"`. A reference to one of those from an ungated module compiles on Linux and
# fails on macOS -- which is exactly how the tree broke. Cross-compiling would be the real check,
# but the Apple targets cannot be installed here (the toolchain is read-only), so this checks the
# structural property instead: every reference to a Linux-gated module is itself gated.
#
# When a macOS target *is* installed, this cross-checks for real instead.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

target=aarch64-apple-darwin
if rustup target list --installed 2>/dev/null | grep -qx "$target"; then
  echo "+ cargo check -p resin-py --lib --target $target"
  exec cargo check -p resin-py --lib --target "$target"
fi

echo "note: $target is not installed here, so the macOS build cannot be cross-checked;"
echo "      checking the structure that breaks it instead."
echo "+ python3 scripts/ci/linux_only_refs.py"
exec python3 scripts/ci/linux_only_refs.py
