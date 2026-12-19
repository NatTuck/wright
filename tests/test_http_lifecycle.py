from __future__ import annotations

import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from contextlib import ExitStack, contextmanager

import pytest
from output_helpers import forward_output
from test_recipe import _byte_tokenizer, _FastTokenizer, _token_ids

import resin
from resin import BatchPhase, CacheGroupLayout, CacheLayout, Engine, RunnerConfig
from resin.backend.distributed import DistributedExecutionError
from resin.recipe import InklingResponseParser, RenderedPrompt, Tokenizer
from resin.server import HttpServer, ModelCapabilities


class Recipe:
    tokenizer = None
    stop_token_ids = []

    def render(self, messages, *, tools=(), options=None):
        slow = messages[0].content[0].text == "slow"
        return RenderedPrompt([1 if slow else 2])

    def create_parser(self, prompt):
        delta = "x" * 65_536 if prompt.token_ids.tolist() == [1] else "ok"

        class Parser:
            def feed(self, token_ids):
                return [resin.recipe.TextDelta(delta)]

        return Parser()


class RefusedRowsError(ValueError):
    """A plan error naming the rows it refused: the native runner's contract
    (``_resin_failed_rows``), which the engine contains to those requests."""

    _resin_failed_rows: list[int]


class Runner:
    def __init__(self):
        self.counts = {}
        self.slow_id = None
        self.started = threading.Event()
        self.slow_released = threading.Event()

    def forward(self, plan):
        for row, sequence_id in enumerate(plan.sequence_ids):
            self.counts[int(sequence_id)] = self.counts.get(int(sequence_id), 0) + 1
            if (
                plan.phase == BatchPhase.PREFILL
                and plan.token_ids[plan.token_indptr[row]] == 1
            ):
                self.slow_id = int(sequence_id)
                self.started.set()
        return forward_output([3] * plan.num_sequences)

    def release(self, sequence_ids):
        if self.slow_id in sequence_ids:
            self.slow_released.set()


def request_body(content="fast", *, stream=False, max_tokens=2):
    return json.dumps(
        {
            "model": "test",
            "messages": [{"role": "user", "content": content}],
            "stream": stream,
            "max_tokens": max_tokens,
        }
    ).encode()


@contextmanager
def running_server(runner, recipe=None, *, engine_options=None, **options):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    engine = Engine(runner, **(engine_options or {}))
    server = HttpServer(engine, recipe=recipe or Recipe(), model="test", **options)
    errors = []

    def serve():
        try:
            server.serve(port=port)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 5
    while True:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=0.2) as response:
                assert response.status == 200
                break
        except (OSError, urllib.error.URLError):
            if errors or time.monotonic() >= deadline:
                server.shutdown()
                thread.join(timeout=2)
                raise AssertionError(f"server did not become ready: {errors}")
            time.sleep(0.01)
    try:
        yield server, engine, thread, errors, base, port
    finally:
        server.shutdown()
        thread.join(timeout=7)
        assert not thread.is_alive(), (
            "shutdown left the inference actor or listener running"
        )


def post(base, body):
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=5)


def _wait_until(condition, *, timeout=3.0):
    """Poll `condition` until it holds, so a test never depends on a tick landing on time."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def get_json(base, path):
    with urllib.request.urlopen(f"{base}{path}", timeout=5) as response:
        return json.load(response)


def test_models_lists_engine_limits_without_capabilities():
    with running_server(Runner(), engine_options={"context_length": 2048}) as served:
        models = get_json(served[4], "/v1/models")
    assert models == {
        "object": "list",
        "data": [
            {
                "id": "test",
                "object": "model",
                "created": 0,
                "owned_by": "resin",
                "max_context_tokens": 2048,
                "max_model_len": 2048,
                "max_output_tokens": 2048,
                "supports_prompt_caching": False,
            }
        ],
    }


class CachedRunner(Runner):
    runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=16, groups=[CacheGroupLayout(16)])
    )

    def bind_resources(self, binding):
        pass


def test_models_lists_given_capabilities_and_prefix_cache():
    runner = CachedRunner()
    capabilities = ModelCapabilities(
        function_calling=True,
        reasoning=True,
        thinking_levels=("low", "high"),
        input_modalities=("text",),
        output_modalities=("text",),
        default_temperature=0.6,
        default_top_p=0.95,
        default_top_k=20,
    )
    with running_server(
        runner,
        engine_options={"context_length": 4096, "prefix_cache": True},
        capabilities=capabilities,
    ) as served:
        (model,) = get_json(served[4], "/v1/models")["data"]
    assert model == {
        "id": "test",
        "object": "model",
        "created": 0,
        "owned_by": "resin",
        "max_context_tokens": 4096,
        "max_model_len": 4096,
        "max_output_tokens": 4096,
        "supports_vision": False,
        "supports_function_calling": True,
        "supports_reasoning": True,
        "thinking_levels": ["low", "high"],
        "supports_prompt_caching": True,
        "input_modalities": ["text"],
        "output_modalities": ["text"],
        "default_temperature": 0.6,
        "default_top_p": 0.95,
        "default_top_k": 20,
    }


def test_prompt_logprobs_capability_is_advertised_and_refused_on_the_wire():
    """THE WHOLE BRIDGE, ON THE REAL EXTENSION: `ModelCapabilities.prompt_logprobs=False` must
    reach `GET /v1/models` as `supports_prompt_logprobs: false`, and a `prompt_logprobs` request
    must come back 400 BEFORE the runner sees it -- then the server must still serve.

    Why this exists: the Rust `protocols.rs` tests the router with hand-built metadata and the
    Python test checks `model_capabilities()` returns the flag, but neither crosses the pyo3
    bridge (`to_wire()` -> `Capabilities::from_python` -> `model_metadata`). On the first 4-rank
    confirmation the field was missing from the live `/v1/models` while every unit test was green;
    this is the test that would have caught whatever the gap turns out to be.
    """
    runner = Runner()
    capabilities = ModelCapabilities(function_calling=True, reasoning=True, prompt_logprobs=False)
    with running_server(runner, capabilities=capabilities) as served:
        base = served[4]
        (model,) = get_json(base, "/v1/models")["data"]
        assert model["supports_prompt_logprobs"] is False, model
        body = json.dumps(
            {
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "prompt_logprobs": True,
                "max_tokens": 0,
            }
        ).encode()
        try:
            with post(base, body) as response:
                status, payload = response.status, json.load(response)
        except urllib.error.HTTPError as error:
            status, payload = error.code, json.load(error)
        assert status == 400, (status, payload)
        assert payload["error"]["type"] == "invalid_request_error", payload
        assert "does not support prompt_logprobs" in payload["error"]["message"], payload
        # the runner never saw the plan, and the server is still serving
        assert runner.counts == {}, runner.counts
        with post(
            base,
            json.dumps({"model": "test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).encode(),
        ) as response:
            assert response.status == 200
    # and the default (undeclared) capability is neither advertised nor refused
    with running_server(Runner()) as served:
        (model,) = get_json(served[4], "/v1/models")["data"]
        assert "supports_prompt_logprobs" not in model


def test_programmatic_shutdown_stops_idle_server_and_closes_engine():
    with running_server(Runner()) as (server, engine, thread, errors, _base, port):
        server.shutdown()
        thread.join(timeout=3)
        assert not thread.is_alive()
        assert not server.running
        assert engine.closed
        assert errors == []
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=0.2)
        server.shutdown()  # Shutdown remains harmless after serving has stopped.


def test_configured_intake_queue_rejects_overflow_then_drains_and_recovers():
    rendering = threading.Event()
    resume = threading.Event()

    class BlockingRecipe(Recipe):
        def render(self, messages, *, tools=(), options=None):
            if not rendering.is_set():
                rendering.set()
                assert resume.wait(timeout=5), "test did not release the first render"
            return super().render(messages, tools=tools, options=options)

    with running_server(Runner(), BlockingRecipe(), request_queue_capacity=2) as (
        _server,
        engine,
        _thread,
        errors,
        base,
        _port,
    ):
        with ExitStack() as responses:
            streams = []
            try:
                streams.append(
                    responses.enter_context(post(base, request_body(stream=True)))
                )
                assert rendering.wait(timeout=2)
                # The first job renders, up to three more wait for the render thread, and two fit in
                # ingress: a request after those is turned away.
                caught = None
                for _ in range(8):
                    try:
                        streams.append(
                            responses.enter_context(
                                post(base, request_body(stream=True))
                            )
                        )
                    except urllib.error.HTTPError as error:
                        caught = error
                        break
                assert caught is not None and 3 <= len(streams) <= 6, len(streams)
                with caught as response:
                    assert response.code == 429
                    assert "queue is full" in json.load(response)["error"]["message"]
            finally:
                resume.set()
            for response in streams:
                payloads = [
                    line.removeprefix("data: ")
                    for line in response.read().decode().splitlines()
                    if line.startswith("data: ")
                ]
                assert response.status == 200
                assert payloads[-1] == "[DONE]"
                choices = [json.loads(value)["choices"][0] for value in payloads[:-1]]
                assert (
                    "".join(
                        (choice["delta"].get("content") or "") for choice in choices
                    )
                    == "okok"
                )
                assert choices[-1]["finish_reason"] == "length"
        with post(base, request_body()) as response:
            assert json.load(response)["choices"][0]["message"]["content"] == "okok"
        assert not engine.poisoned
        assert errors == []


def test_actor_failure_stops_listener_and_propagates_from_serve():
    class FailingRunner(Runner):
        def forward(self, plan):
            raise DistributedExecutionError("runner failed after updating state")

    with running_server(FailingRunner()) as (
        server,
        engine,
        thread,
        errors,
        base,
        port,
    ):
        with pytest.raises(urllib.error.HTTPError) as caught:
            post(base, request_body())
        assert caught.value.code == 500
        thread.join(timeout=3)
        assert not thread.is_alive()
        assert not server.running
        assert engine.poisoned
        assert len(errors) == 1
        assert "runner failed after updating state" in str(errors[0])
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=0.2)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("completion_reason", ["stop", "length"])
def test_parser_finalization_deltas_precede_completion(stream, completion_reason):
    finished = []

    class FinalizingRecipe(Recipe):
        stop_token_ids = [3] if completion_reason == "stop" else []

        def create_parser(self, prompt):
            class Parser:
                def feed(self, token_ids):
                    return [resin.recipe.TextDelta("before")]

                def finish(self, reason):
                    finished.append(reason)
                    return [resin.recipe.TextDelta("-after")]

            return Parser()

    with running_server(Runner(), FinalizingRecipe()) as (
        _server,
        _engine,
        _thread,
        errors,
        base,
        _port,
    ):
        with post(base, request_body(stream=stream, max_tokens=1)) as response:
            if stream:
                payloads = [
                    line.removeprefix("data: ")
                    for line in response.read().decode().splitlines()
                    if line.startswith("data: ")
                ]
                assert payloads[-1] == "[DONE]"
                choices = [
                    json.loads(payload)["choices"][0] for payload in payloads[:-1]
                ]
                deltas = [
                    choice["delta"]["content"]
                    for choice in choices
                    if choice["delta"].get("content")
                ]
                assert "".join(deltas) == "before-after"
                assert choices[-1]["finish_reason"] == completion_reason
                assert all(choice["finish_reason"] is None for choice in choices[:-1])
            else:
                choice = json.load(response)["choices"][0]
                assert choice["message"]["content"] == "before-after"
                assert choice["finish_reason"] == completion_reason
        assert finished == [completion_reason]
        assert errors == []


def test_parser_without_finalization_remains_supported():
    with running_server(Runner()) as (_server, engine, _thread, errors, base, _port):
        with post(base, request_body(max_tokens=1)) as response:
            choice = json.load(response)["choices"][0]
            assert choice["message"]["content"] == "ok"
            assert choice["finish_reason"] == "length"
        assert not engine.poisoned
        assert errors == []


@pytest.mark.parametrize("stream", [False, True])
def test_custom_native_tool_events_preserve_arguments_and_identity(stream):
    class ToolRecipe(Recipe):
        def create_parser(self, prompt):
            class Parser:
                def feed(self, token_ids):
                    return [
                        resin.recipe.ReasoningDelta("Looking it up."),
                        resin.recipe.ToolCallStart(0, "call-1", "lookup"),
                        resin.recipe.ToolCallArgumentsDelta(0, '{"city":"Paris"}'),
                    ]

            return Parser()

    with running_server(Runner(), ToolRecipe()) as (_, engine, _, errors, base, _):
        with post(base, request_body(stream=stream, max_tokens=1)) as response:
            if stream:
                chunks = [
                    json.loads(line[6:])
                    for line in response.read().decode().splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                deltas = [
                    choice["delta"] for chunk in chunks for choice in chunk["choices"]
                ]
                assert (
                    "".join(delta.get("reasoning_content", "") for delta in deltas)
                    == "Looking it up."
                )
                calls = [
                    call for delta in deltas for call in delta.get("tool_calls", [])
                ]
                assert calls[0]["id"] == "call-1"
                assert calls[0]["function"]["name"] == "lookup"
                assert all(call["index"] == 0 for call in calls)
                assert (
                    "".join(call["function"].get("arguments", "") for call in calls)
                    == '{"city":"Paris"}'
                )
            else:
                message = json.load(response)["choices"][0]["message"]
                assert message["reasoning_content"] == "Looking it up."
                assert message["tool_calls"] == [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"city":"Paris"}'},
                    },
                ]
        assert not engine.poisoned and errors == []


def test_dictionary_parser_events_are_rejected_without_poisoning_engine():
    class InvalidRecipe(Recipe):
        invalid = True

        def create_parser(self, prompt):
            owner = self

            class Parser:
                def feed(self, token_ids):
                    if owner.invalid:
                        return [{"type": "text_delta", "delta": "legacy"}]
                    return [resin.recipe.TextDelta("healthy")]

            return Parser()

    recipe = InvalidRecipe()
    with running_server(Runner(), recipe) as (_, engine, _, errors, base, _):
        with pytest.raises(urllib.error.HTTPError) as caught:
            post(base, request_body(max_tokens=1))
        assert caught.value.code == 500
        assert "parser" in caught.value.read().decode()
        recipe.invalid = False
        with post(base, request_body(max_tokens=1)) as response:
            assert json.load(response)["choices"][0]["message"]["content"] == "healthy"
        assert not engine.poisoned and not engine.has_work() and errors == []


@pytest.mark.parametrize("stream", [False, True])
def test_native_parser_flushes_partial_utf8_in_http_actor(stream):
    backend = _byte_tokenizer()
    markers = _token_ids(backend)
    # The final two UTF-8 bytes never arrive because generation reaches its
    # token limit. Only parser finalization can emit the replacement character.
    output = backend.encode("A🦀", add_special_tokens=False).ids[:3]
    tokenizer = Tokenizer(_FastTokenizer(backend))
    assert tokenizer.is_native

    class NativeRecipe:
        tokenizer = None
        stop_token_ids = []

        def render(self, messages, *, tools=(), options=None):
            return RenderedPrompt(
                [
                    markers["<|message_model|>"],
                    markers["<|content_text|>"],
                ],
            )

        def create_parser(self, prompt):
            return InklingResponseParser(
                tokenizer, markers, prompt_ids=prompt.token_ids
            )

    class ByteRunner:
        def __init__(self):
            self.step = 0

        def forward(self, plan):
            assert plan.num_sequences == 1
            token = output[self.step]
            self.step += 1
            return forward_output([token])

    with running_server(ByteRunner(), NativeRecipe()) as (
        _server,
        engine,
        _thread,
        errors,
        base,
        _port,
    ):
        with post(
            base, request_body(stream=stream, max_tokens=len(output))
        ) as response:
            if stream:
                payloads = [
                    line.removeprefix("data: ")
                    for line in response.read().decode().splitlines()
                    if line.startswith("data: ")
                ]
                assert payloads[-1] == "[DONE]"
                choices = [
                    json.loads(payload)["choices"][0] for payload in payloads[:-1]
                ]
                assert [
                    choice["delta"]["content"]
                    for choice in choices
                    if choice["delta"].get("content")
                ] == ["A", "\ufffd"]
                assert choices[-1]["finish_reason"] == "length"
                assert all(choice["finish_reason"] is None for choice in choices[:-1])
            else:
                choice = json.load(response)["choices"][0]
                assert choice["message"]["content"] == "A\ufffd"
                assert choice["finish_reason"] == "length"
        assert not engine.poisoned
        assert errors == []


@pytest.mark.parametrize("stream", [False, True])
def test_parser_finalization_failure_does_not_poison_other_requests(stream):
    class FinalizingRecipe(Recipe):
        def render(self, messages, *, tools=(), options=None):
            return RenderedPrompt([99 if messages[0].content[0].text == "fail" else 2])

        def create_parser(self, prompt):
            fail = prompt.token_ids.tolist() == [99]

            class Parser:
                def feed(self, token_ids):
                    return []

                def finish(self, reason):
                    if fail:
                        raise ValueError("intentional finalization failure")
                    return [resin.recipe.TextDelta("success")]

            return Parser()

    with running_server(Runner(), FinalizingRecipe()) as (
        server,
        engine,
        thread,
        errors,
        base,
        _port,
    ):
        body = request_body("fail", stream=stream, max_tokens=1)
        if stream:
            with post(base, body) as response:
                payload = response.read().decode()
            assert "intentional finalization failure" in payload
            assert '"finish_reason":"length"' not in payload
        else:
            with pytest.raises(urllib.error.HTTPError) as caught:
                post(base, body)
            assert caught.value.code == 500
            assert "intentional finalization failure" in caught.value.read().decode()

        with post(base, request_body(max_tokens=1)) as response:
            choice = json.load(response)["choices"][0]
            assert choice["message"]["content"] == "success"
            assert choice["finish_reason"] == "length"
        assert server.running
        assert thread.is_alive()
        assert not engine.poisoned
        assert errors == []


def test_slow_client_pauses_then_resumes_without_losing_a_token():
    """A client that stops reading pauses its stream; it is not destroyed.

    The engine has one running slot, so this also proves the paused stream gave that slot up:
    the healthy request below cannot run while a paused stream still holds it. The stalled
    client is not cancelled -- its lease is still held, and it is still generating when it
    starts reading again -- and the resumed stream carries every token, in order.
    """
    # 65_536 bytes a token. The socket's send buffer and the client's channel absorb about
    # 5 MB before anything is held back, so the stream has to be longer than that for the stall
    # to persist -- and the client's deliberately tiny receive buffer makes the tail slow to
    # read, so it should not be much longer.
    tokens = 96
    runner = Runner()
    with running_server(runner, engine_options={"max_running_requests": 1}) as (
        _server,
        _engine,
        _thread,
        errors,
        base,
        port,
    ):
        with socket.socket() as slow:
            slow.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
            slow.settimeout(5)
            slow.connect(("127.0.0.1", port))
            body = request_body("slow", stream=True, max_tokens=tokens)
            slow.sendall(
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                f"Connection: close\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            assert runner.started.wait(timeout=3)
            # The slow socket is deliberately never read. The stream keeps advancing until the
            # socket's send buffer and the client's channel are full; then the pause holds and
            # the stream stops being scheduled.
            assert _wait_until(lambda: runner.counts.get(runner.slow_id, 0) > 1)

            def settled():
                before = runner.counts[runner.slow_id]
                time.sleep(0.15)
                return runner.counts[runner.slow_id] == before

            assert _wait_until(settled, timeout=5), "a stalled stream must stop being scheduled"
            stalled = runner.counts[runner.slow_id]
            # The slot the paused stream gave up lets a healthy request finish.
            with post(base, request_body()) as response:
                assert json.load(response)["choices"][0]["message"]["content"] == "okok"
            assert not runner.slow_released.is_set(), "a paused stream is not cancelled"
            assert runner.counts[runner.slow_id] <= stalled + 1, (
                "a paused stream stops being scheduled"
            )
            # Now read: the stream resumes and completes, with every token.
            payload = b""
            while b"[DONE]" not in payload:
                chunk = slow.recv(65536)
                if not chunk:
                    break
                payload += chunk
            assert runner.slow_released.wait(timeout=5)
        assert errors == []
    chunks = [
        json.loads(line[len("data: ") :])
        for line in payload.decode().splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    text = "".join(
        choice["delta"]["content"]
        for chunk in chunks
        for choice in chunk["choices"]
        if choice["delta"].get("content")
    )
    assert text == "x" * (tokens * 65_536), "every token arrived, in order, and none repeated"
    assert [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk["choices"]
        if choice["finish_reason"]
    ] == ["length"]


def test_admission_burst_yields_to_inference_before_draining_queue():
    class GatedRecipe(Recipe):
        def __init__(self):
            self.rendering = threading.Event()
            self.resume = threading.Event()
            self.admitted = 0

        def render(self, messages, *, tools=(), options=None):
            if not self.admitted:
                self.rendering.set()
                assert self.resume.wait(timeout=3)
            self.admitted += 1
            return super().render(messages, tools=tools, options=options)

    recipe = GatedRecipe()
    first_step = threading.Event()
    counts_at_step = []

    class ObservingRunner(Runner):
        def forward(self, plan):
            counts_at_step.append(recipe.admitted)
            first_step.set()
            return super().forward(plan)

    connections = []
    with running_server(ObservingRunner(), recipe) as (
        _server,
        _engine,
        _thread,
        errors,
        _base,
        port,
    ):
        try:
            body = request_body(stream=True, max_tokens=1)
            wire = (
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            for index in range(13):
                connection = socket.create_connection(("127.0.0.1", port), timeout=2)
                connections.append(connection)
                connection.sendall(wire)
                if index == 0:
                    assert recipe.rendering.wait(timeout=2)
                # A response header acknowledges the request was queued, even
                # while its recipe has not yet been admitted by the actor.
                assert connection.recv(1024).startswith(b"HTTP/1.1 200")
            recipe.resume.set()
            assert first_step.wait(timeout=3)
            # at most four jobs render at a time (beside the loop): the first step comes before the
            # queue drains
            assert 1 <= counts_at_step[0] <= 4
            assert errors == []
        finally:
            recipe.resume.set()
            for connection in connections:
                connection.close()


def test_a_rendering_prompt_does_not_hold_the_steps_of_others():
    """A prompt renders beside the Engine's loop: while one request's render blocks, the running
    request keeps stepping."""
    blocked = threading.Event()
    release = threading.Event()

    class SlowRecipe(Recipe):
        def render(self, messages, *, tools=(), options=None):
            if messages[0].content[0].text == "long":
                blocked.set()
                assert release.wait(timeout=5)
            return super().render(messages, tools=tools, options=options)

    steps = []

    class CountingRunner(Runner):
        def forward(self, plan):
            steps.append(len(plan.sequence_ids))
            return super().forward(plan)

    with running_server(CountingRunner(), SlowRecipe()) as (*_, errors, base, _port):
        with ExitStack() as responses:
            try:
                running = responses.enter_context(
                    post(base, request_body(stream=True, max_tokens=400))
                )
                waiting = []
                threading.Thread(
                    target=lambda: waiting.append(post(base, request_body("long"))),
                    daemon=True,
                ).start()
                assert blocked.wait(timeout=2)
                before = len(steps)
                deadline = time.monotonic() + 2
                while len(steps) < before + 5 and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert len(steps) >= before + 5, "the loop waited for a render"
            finally:
                release.set()
            assert running.read().decode().rstrip().endswith("data: [DONE]")
            deadline = time.monotonic() + 5
            while not waiting and time.monotonic() < deadline:
                time.sleep(0.01)
            with waiting[0] as response:
                assert json.load(response)["choices"][0]["message"]["content"] == "okok"
        assert errors == []


class _Captured(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def lines(self):
        return [record.getMessage() for record in self.records]


@contextmanager
def capturing_wright_logs(level=logging.DEBUG):
    """The ``wright`` logger with its own handler: the server's log setup may have
    stopped propagation to the root logger that caplog listens on."""
    logger = logging.getLogger("wright")
    handler = _Captured()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(level)
    resin.set_log_level(level)
    try:
        yield handler
    finally:
        resin.set_log_level(logging.CRITICAL + 1)
        logger.setLevel(previous)
        logger.removeHandler(handler)


def test_request_lifecycle_is_logged_under_the_client_request_id():
    with (
        capturing_wright_logs() as captured,
        running_server(Runner()) as (
            *_,
            base,
            _port,
        ),
    ):
        request = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=request_body(max_tokens=3),
            headers={"Content-Type": "application/json", "X-Request-Id": "job-7"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.headers["x-request-id"] == "job-7"
            body = json.load(response)
        assert body["id"].startswith("chatcmpl_"), (
            "the client id names the log, not the body"
        )
        assert body["usage"]["completion_tokens"] == 3
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
            "job-7: finished" in line for line in captured.lines()
        ):
            time.sleep(0.01)
    lines = captured.lines()
    text = "\n".join(lines)
    assert "job-7: POST /v1/chat/completions received" in text
    assert (
        "job-7: queued behind 0 requests: 1 messages, 0 tools, max_output_tokens 3"
        in text
    )
    assert "job-7: admitted as client #" in text
    assert "1 prompt tokens, 0 cached" in text
    assert "job-7: prefill done: 1 tokens computed (0 cached)" in text
    assert "first token" in text
    decode_lines = [
        line for line in lines if " decode: 1 rows [job-7]: 1 tokens in" in line
    ]
    assert len(decode_lines) == 2, text
    assert all(line.startswith("step ") for line in decode_lines), text
    assert [
        line for line in lines if " prefill: 1 rows [job-7]: 1 tokens in" in line
    ], text
    finished = [line for line in lines if "job-7: finished (length)" in line]
    assert len(finished) == 1, text
    assert "3 tokens generated in" in finished[0]
    assert "per step min" in finished[0]
    headers = [line for line in lines if line.startswith("job-7: headers {")]
    assert headers and "x-request-id: job-7" in headers[0], text
    bodies = [line for line in lines if line.startswith("job-7: request {")]
    assert bodies and '"client_request_id":"job-7"' in bodies[0], text
    assert all(record.name == "wright.http" for record in captured.records), {
        record.name for record in captured.records
    }


def test_requests_without_a_client_id_log_under_the_response_id():
    with (
        capturing_wright_logs(logging.INFO) as captured,
        running_server(Runner()) as (
            *_,
            base,
            _port,
        ),
    ):
        with post(base, request_body(max_tokens=1)) as response:
            body = json.load(response)
            assert response.headers["x-request-id"] == body["id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
            f"{body['id']}: finished" in line for line in captured.lines()
        ):
            time.sleep(0.01)
    lines = captured.lines()
    assert any(
        line == f"{body['id']}: POST /v1/chat/completions received" for line in lines
    ), lines
    assert not any(line.startswith(f"{body['id']}: headers") for line in lines), (
        "debug only"
    )
    assert all(record.levelno >= logging.INFO for record in captured.records)


def test_invalid_requests_log_their_rejection():
    with (
        capturing_wright_logs() as captured,
        running_server(Runner()) as (
            *_,
            base,
            _port,
        ),
    ):
        request = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {"model": "test", "messages": [], "max_tokens": 1}
            ).encode(),
            headers={"Content-Type": "application/json", "X-Request-Id": "bad-1"},
        )
        with pytest.raises(urllib.error.HTTPError) as failure:
            urllib.request.urlopen(request, timeout=5)
        assert failure.value.code == 400
        assert failure.value.headers["x-request-id"] == "bad-1"
    lines = captured.lines()
    assert "bad-1: POST /v1/chat/completions rejected: HTTP 400 Bad Request" in lines, (
        lines
    )
    assert "invalid request: messages must not be empty" in lines, lines


def test_native_log_level_follows_the_python_level():
    logger = logging.getLogger("wright")
    handler = _Captured()
    logger.addHandler(handler)
    previous = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        resin.set_log_level(logging.WARNING)
        with running_server(Runner()) as (*_, base, _port):
            with post(base, request_body(max_tokens=1)) as response:
                json.load(response)
        assert not [line for line in handler.lines() if "received" in line]
    finally:
        resin.set_log_level(logging.CRITICAL + 1)
        logger.setLevel(previous)
        logger.removeHandler(handler)


def test_a_refused_row_fails_its_request_and_the_server_goes_on():
    """A runner that refuses a plan's rows (the native DSv4.1 runner does this when a row's
    sampled token is outside the vocabulary, instead of taking the serving process down): that
    request gets an error and the server keeps serving the others."""

    class RefusingRunner(Runner):
        """Decode steps refuse the row whose prompt is `slow` (token 1); every other row decodes."""

        def __init__(self):
            super().__init__()
            self.doomed = None

        def forward(self, plan):
            self.counts = getattr(self, "counts", {})
            if plan.phase == BatchPhase.PREFILL:
                for row, sequence_id in enumerate(plan.sequence_ids):
                    if plan.token_ids[plan.token_indptr[row]] == 1:
                        self.doomed = int(sequence_id)
                return forward_output([3] * plan.num_sequences)
            if self.doomed in [int(s) for s in plan.sequence_ids]:
                rows = [
                    r
                    for r, sequence in enumerate(plan.sequence_ids)
                    if int(sequence) == self.doomed
                ]
                error = RefusedRowsError(
                    f"row {rows[0]} at position 122141: token 2147483647 is outside the "
                    "vocabulary of 129280 tokens (from the sampled)"
                )
                error._resin_failed_rows = rows
                raise error
            return forward_output([4] * plan.num_sequences)

    class OneTokenRecipe(Recipe):
        """Every decode token spells `ok` (the base recipe's parser spells a 64 KiB delta)."""

        def create_parser(self, prompt):
            class Parser:
                def feed(self, token_ids):
                    return [resin.recipe.TextDelta("ok")]

            return Parser()

    runner = RefusingRunner()
    with running_server(runner, OneTokenRecipe()) as (
        server,
        engine,
        thread,
        errors,
        base,
        _port,
    ):
        body = json.dumps(
            {
                "model": "test",
                "messages": [{"role": "user", "content": "slow"}],
                "max_tokens": 3,
            }
        ).encode()
        with pytest.raises(urllib.error.HTTPError) as caught:
            post(base, body)
        assert caught.value.code == 500
        assert "outside the vocabulary" in caught.value.read().decode()
        # the server is healthy and serves the next request
        with post(base, request_body(max_tokens=1)) as response:
            choice = json.load(response)["choices"][0]
        assert choice["message"]["content"] == "ok"
        assert server.running
        assert thread.is_alive()
        assert not engine.poisoned
        assert errors == []


def test_a_refused_row_streams_an_error_event_and_the_server_goes_on():
    class RefusingRunner(Runner):
        def forward(self, plan):
            if plan.phase == BatchPhase.DECODE:
                error = RefusedRowsError(
                    "row 0: token 2147483647 is outside the vocabulary"
                )
                error._resin_failed_rows = [0]
                raise error
            return forward_output([3] * plan.num_sequences)

    with running_server(RefusingRunner()) as (server, engine, thread, errors, base, _port):
        with post(base, request_body(max_tokens=3, stream=True)) as response:
            payload = response.read().decode()
        assert '"error"' in payload
        assert "outside the vocabulary" in payload
        assert '"finish_reason":"length"' not in payload
        assert server.running
        assert thread.is_alive()
        assert not engine.poisoned
        assert errors == []
