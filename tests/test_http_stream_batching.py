"""Stream batching changes delivery cadence, preserving parsing and score identity.

The batching policy is the frontend's: `stream_interval` coalesces later output until N model
tokens have accumulated, sends the first semantic output immediately, and flushes the remainder
when the stream ends. This drives the real server over HTTP, so it is the only guard on that
policy end to end.
"""

from __future__ import annotations

import io
import json
from functools import partial

import numpy as np
import pytest
import test_http_lifecycle as lifecycle
from test_http_logprobs import collect_scores, events, request
from test_recipe import _byte_tokenizer

import resin
from resin import ForwardOutput
from resin.server import HttpServer


class Recipe:
    tokenizer = None
    stop_token_ids = []

    def __init__(self, pieces, *, eos=None, silent=()):
        backend = _byte_tokenizer()
        backend.add_tokens(pieces)
        self.tokenizer = resin.recipe.Tokenizer(backend)
        self.ids = [self.tokenizer.token_to_id(piece) for piece in pieces]
        self.pieces = dict(zip(self.ids, pieces, strict=True))
        self.eos = self.tokenizer.token_to_id(eos) if eos else None
        self.stop_token_ids = [] if self.eos is None else [self.eos]
        self.silent = silent

    def render(self, messages, *, tools=(), options=None):
        return resin.recipe.RenderedPrompt([0])

    def create_parser(self, prompt):
        pieces, eos, silent = self.pieces, self.eos, self.silent

        class Parser:
            position = 0

            def feed(self, ids):
                output = []
                for token in ids:
                    position, self.position = self.position, self.position + 1
                    if token != eos and pieces[token] not in silent:
                        text = pieces[token]
                        length = len(text.encode())
                        output.append(
                            resin.recipe.TextDelta(
                                text, token_spans=[(position, 0, length, 0, length)]
                            )
                        )
                return output

        return Parser()


class Runner:
    def __init__(self, script):
        self.script = script
        self.steps, self.positions = {}, {}
        self.released = []

    def forward(self, plan):
        rows, values = [], []
        for row, request_id in enumerate(plan.sequence_ids):
            request_id = int(request_id)
            step = self.steps.get(request_id, 0)
            position = self.positions.get(request_id, 0)
            tokens = self.script[step]
            rows.append(tokens)
            if plan.sampling_params[row].logprobs:
                values.extend(
                    -(index + 1) / 10
                    for index in range(position, position + len(tokens))
                )
            self.steps[request_id], self.positions[request_id] = (
                step + 1,
                position + len(tokens),
            )
        offsets = np.asarray([0, *np.cumsum([len(row) for row in rows])], np.uint32)
        return ForwardOutput(
            token_ids=np.asarray([token for row in rows for token in row], np.uint32),
            token_indptr=offsets,
            logprobs=np.asarray(values, np.float32) if values else None,
        )

    def release(self, ids):
        self.released.extend(ids)


@pytest.mark.parametrize("api", ["chat/completions", "responses", "messages"])
def test_actual_sse_delivery_batches_text_and_preserves_full_response(api, monkeypatch):
    recipe = Recipe(list("abcdef"))
    body = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "input": "hi",
        "max_tokens": 6,
        "max_output_tokens": 6,
        "logprobs": True,
    }
    if api == "responses":
        body["include"] = ["message.output_text.logprobs"]
    results = []
    for interval in (1, 3):
        monkeypatch.setattr(
            lifecycle, "HttpServer", partial(HttpServer, stream_interval=interval)
        )
        for stream in (False, True):
            runner = Runner([[token] for token in recipe.ids])
            with lifecycle.running_server(runner, recipe) as (
                _,
                engine,
                _,
                errors,
                base,
                _,
            ):
                with request(
                    base, "/v1/" + api, {**body, "stream": stream}
                ) as response:
                    payload = response.read()
                if stream:
                    chunks = events(io.BytesIO(payload))
                    if api == "chat/completions":
                        deltas = [
                            choice["delta"].get("content")
                            for chunk in chunks
                            for choice in chunk["choices"]
                            if choice["delta"].get("content")
                        ]
                    elif api == "responses":
                        deltas = [
                            chunk["delta"]
                            for chunk in chunks
                            if chunk["type"] == "response.output_text.delta"
                        ]
                    else:
                        deltas = [
                            chunk["delta"]["text"]
                            for chunk in chunks
                            if chunk["type"] == "content_block_delta"
                            and chunk["delta"]["type"] == "text_delta"
                        ]
                    assert deltas == (
                        list("abcdef") if interval == 1 else ["a", "bcd", "ef"]
                    )
                if api != "messages":
                    result = collect_scores(
                        io.BytesIO(payload),
                        api=api,
                        stream=stream,
                        partial_tokens=False,
                    )
                    assert result["text"] == "abcdef"
                    results.append(result)
                elif not stream:
                    assert (
                        "".join(part["text"] for part in json.loads(payload)["content"])
                        == "abcdef"
                    )
                assert not engine.poisoned and errors == []
    if results:
        assert all(result == results[0] for result in results)
