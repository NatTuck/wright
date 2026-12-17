"""Real-text workloads for the benchmark tests.

The sweep measures real text only (``resin.bench.run_sweep`` takes ``TextWorkload``s and no
prompt tokens). A test's workload is a passage of the token IDs it asks for, repeated to the
case's context length -- the same prompt every row, which is what a test runner's deterministic
output makes easy to reason about.
"""

from __future__ import annotations

from collections.abc import Sequence

from resin.bench import TextWorkload


def text_workload(
    *,
    steps: int,
    output_tokens: int,
    prompt: Sequence[int] = (1,),
    name: str = "test",
) -> TextWorkload:
    """A ``TextWorkload`` whose passage is ``prompt`` repeated to the case's context length."""
    tokens = list(prompt)

    def prompts(index: int, length: int) -> list[int]:
        return (tokens * ((length + len(tokens) - 1) // len(tokens)))[:length]

    return TextWorkload(
        name=name,
        prompts=prompts,
        stop_token_ids=(),
        output_tokens=output_tokens,
        steps=steps,
    )
