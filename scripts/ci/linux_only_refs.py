#!/usr/bin/env python3
"""Every reference to a Linux-only module must itself be Linux-gated.

`crates/resin-py/src/lib.rs` gates `step_channel`, `http_replicas`, `slab_table` and the
`gaudi_*` modules on `target_os = "linux"`. A reference to one of them from an ungated module
compiles on this box and fails on macOS -- which is how `inference` and `inference_link` broke a
macOS build that cannot be reproduced here: the Apple targets cannot even be installed (the
toolchain is read-only), so `cargo check --target aarch64-apple-darwin` is not available.

This checks the structure instead. A reference is acceptable when the referencing module is
Linux-gated, or when the item around it carries the gate: a `#[cfg(target_os = "linux")]` above
it, with no item header in between.

Usage: linux_only_refs.py [SOURCE_ROOT]   (default: crates/resin-py/src)
Exit 0 when every reference is gated, 1 with a report otherwise.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

GATED = re.compile(r'#\[cfg\([^]]*target_os\s*=\s*"linux"')
MODULE = re.compile(r"^mod ([A-Za-z_][A-Za-z0-9_]*);")
REFERENCE = re.compile(r"crate::([A-Za-z_][A-Za-z0-9_]*)")


def indentation(line: str) -> int:
    return len(line) - len(line.lstrip())


def linux_gated_modules(lib: Path) -> set[str]:
    """The modules `lib.rs` declares under `target_os = "linux"`, from their attribute blocks."""
    gated: set[str] = set()
    attributes: list[str] = []
    for line in lib.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#["):
            attributes.append(stripped)
            continue
        match = MODULE.match(stripped)
        if match and any(GATED.search(attribute) for attribute in attributes):
            gated.add(match.group(1))
        if stripped and not stripped.startswith("//"):
            attributes = []
    return gated


def gated_above(lines: list[str], index: int) -> bool:
    """Whether the item around `lines[index]` carries the Linux gate.

    Walks up over the enclosing blocks; a gate attribute anywhere above, before the item header
    at the outermost indentation, counts.
    """
    position = index - 1
    while position >= 0:
        line = lines[position]
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            position -= 1
            continue
        if stripped.startswith("#["):
            if GATED.search(stripped):
                return True
            position -= 1
            continue
        if indentation(line) == 0:
            # The item header: its own attribute block is directly above it.
            position -= 1
            while position >= 0 and lines[position].strip().startswith("#["):
                if GATED.search(lines[position].strip()):
                    return True
                position -= 1
            return False
        position -= 1
    return False


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "crates/resin-py/src")
    gated = linux_gated_modules(root / "lib.rs")
    ungated: list[str] = []
    for source in sorted(root.rglob("*.rs")):
        relative = source.relative_to(root)
        # A file is gated when its own module is, or a directory above it is.
        modules = [relative.stem, *relative.parts[:-1]]
        if any(module in gated for module in modules):
            continue
        lines = source.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.strip().startswith("//"):
                continue  # a doc link is not a reference
            for match in REFERENCE.finditer(line):
                if match.group(1) in gated and not gated_above(lines, index):
                    ungated.append(f"{source}:{index + 1}: {line.strip()}")
    if ungated:
        print("references to a Linux-only module that are not Linux-gated:")
        for report in ungated:
            print(f"  {report}")
        print(
            '\nEach needs #[cfg(target_os = "linux")] on its item, or on the module in lib.rs.'
        )
        return 1
    print(f"ok: every reference to {', '.join(sorted(gated))} is Linux-gated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
