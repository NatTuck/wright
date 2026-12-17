#!/usr/bin/env bash
# Compile every TPC kernel host-side, with the build's OWN invocation, without a card.
#
# WHY THIS EXISTS. The kernels under `models/gaudi/resin_models_gaudi/kernels/` are the one file class in this
# tree with no host-side check. They are TPC-C: `float64`, `int5` and the `v_f32_*` builtins are Synapse types,
# so `g++ -fsyntax-only` cannot read them ("'float64' does not name a type") and the only gate was a recipe
# compile -- a boot and a claimed card. Four boots this session went on defects a host-side check would have
# caught, and a kernel typo was the one kind still with no such check.
#
# IT USES `-c -o`, NOT `-fsyntax-only`, AND THAT MATTERS. `-fsyntax-only` is NOT equivalent to the build: it
# skips the folding that resolves a non-constant narrowing, so `ix_cgather_f4_local.c` FAILS under
# `-fsyntax-only` and COMPILES under the real invocation. A gate that rejects a kernel the build accepts is a
# false positive that would block everyone -- so this runs the identical command `synapse/build.py` runs
# (`tpc-clang <src> -c -x c++ -march=gaudi2 -O2 -I<kernels> -o <out>`) into a scratch dir it throws away.
# That is the one form that cannot drift from the build.
#
# It REFUSES (non-zero) rather than reporting, and a deliberate typo was used to confirm it fails.
#
# Cost: ~317 kernels, parallel. Run before any kernel edit reaches a card.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
K=models/gaudi/resin_models_gaudi/kernels
command -v tpc-clang > /dev/null || { echo "ABORT: tpc-clang is not on PATH; the kernel gate cannot run"; exit 3; }
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
fail=0
n=0
for f in "$K"/*.c; do
  n=$((n + 1))
  name=$(basename "$f" .c)
  if ! out=$(tpc-clang "$f" -c -x c++ -march=gaudi2 -O2 -I"$K" -o "$scratch/$name.o" 2>&1); then
    echo "FAIL $f"
    echo "$out" | head -6
    fail=$((fail + 1))
  fi
done
echo "=== kernel compile: $((n - fail))/$n passed"
[ "$fail" -eq 0 ] || { echo "=== ABORT: $fail kernel(s) do not compile"; exit 1; }
