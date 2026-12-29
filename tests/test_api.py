"""Unit and official OpenAI SDK integration tests for Random Token LLM (Random-V1)."""

from __future__ import annotations

import json
import socket
import statistics
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from anthropic import Anthropic
from anthropic import NotFoundError as AnthropicNotFoundError
from anthropic.types import RawMessageStreamEvent
from fastapi.testclient import TestClient
from google import genai
from google.genai import types as gtypes
from openai import NotFoundError, OpenAI
from openai.types.responses import Response as OpenAIResponse
from openai.types.responses import ResponseStreamEvent
from pydantic import TypeAdapter

from random_llm.app import (
    DEFAULT_MODEL,
    FLASH_MODEL,
    ServerSettings,
    _effective_tps,
    _resolve_thinking,
    create_app,
)
from random_llm.sampler import EventKind, SamplingConfig, generate_stream, step_hazard
from random_llm.vocab import load_vocab


@pytest.fixture(scope="module")
def vocab():
    return load_vocab("o200k_harmony")


@pytest.fixture(scope="module")
def app(vocab):
    settings = ServerSettings(
        vocab_spec="o200k_harmony",
        default_eos_scale=60.0,
        default_think_scale=30.0,
        tps=0.0,
    )
    return create_app(settings=settings, vocab=vocab)


@pytest.fixture(scope="module")
def client(app):
    return TestClient(app)


@pytest.fixture(scope="module")
def live_origin(app):
    """Run the FastAPI app on an ephemeral localhost port for real multi-SDK E2E tests."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, "uvicorn test server failed to start"

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


@pytest.fixture(scope="module")
def sdk_client(live_origin):
    return OpenAI(base_url=f"{live_origin}/v1", api_key="sk-test-chaos")


@pytest.fixture(scope="module")
def anthropic_client(live_origin):
    return Anthropic(base_url=live_origin, api_key="sk-ant-chaos")


@pytest.fixture(scope="module")
def gemini_client(live_origin):
    return genai.Client(
        api_key="ai-chaos-key",
        http_options=gtypes.HttpOptions(base_url=live_origin, api_version="v1beta"),
    )


# --- Vocabulary tests ---


def test_o200k_harmony_excludes_special_tokens(vocab):
    assert vocab.size > 199_000
    forbidden = {
        b"<|endoftext|>",
        b"<|return|>",
        b"<|call|>",
        b"<|constrain|>",
        b"<|start|>",
        b"<|end|>",
        b"<|channel|>",
        b"<|message|>",
        b"<think>",
        b"</think>",
    }
    token_set = set(vocab.tokens)
    assert token_set.isdisjoint(forbidden)


def test_hf_tokenizer_json_loader_filters_special_tokens(tmp_path: Path):
    tokenizer_data = {
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": 0, "content": "<|im_start|>", "special": True},
            {"id": 1, "content": "<tool_call>", "special": True},
            {"id": 2, "content": "<think>", "special": False},
            {"id": 3, "content": "</think>", "special": False},
        ],
        "model": {
            "vocab": {
                "<|im_start|>": 0,
                "<tool_call>": 1,
                "<think>": 2,
                "</think>": 3,
                "Hello": 4,
                "Ġworld": 5,
            }
        },
    }
    p = tmp_path / "tokenizer.json"
    p.write_text(json.dumps(tokenizer_data), encoding="utf-8")
    loaded = load_vocab(str(p))
    assert set(loaded.tokens) == {b"Hello", b" world"}


# --- Core sampler & thinking policy tests ---


def test_eos_probability_grows_monotonically():
    probs = [step_hazard(t, scale=100.0, base_prob=1e-5) for t in range(0, 200, 10)]
    assert probs[0] == pytest.approx(1e-5)
    assert all(b > a for a, b in zip(probs, probs[1:]))


def test_omitted_thinking_flag_flips_fair_coin():
    settings = ServerSettings()
    outcomes = [_resolve_thinking({}, settings, seed=i)[0] for i in range(400)]
    ratio = sum(outcomes) / len(outcomes)
    # Fair 1/2 coin over 400 trials: expect within [0.40, 0.60]
    assert 0.40 <= ratio <= 0.60
    assert True in outcomes and False in outcomes


def test_reasoning_effort_respects_levels_and_lengthens_thinking(vocab):
    # Use scaled-down base think_scale so all 6 tiers (including max=45x) run fast in tests
    settings = ServerSettings(default_eos_scale=40.0, default_think_scale=20.0)

    # effort="none" disables thinking
    enabled, _, _, label = _resolve_thinking({"reasoning_effort": "none"}, settings, seed=0)
    assert enabled is False
    assert label is None

    # Higher effort -> strictly larger think_scale -> lower per-step </think> hazard -> longer mean thinking
    levels = ("minimal", "low", "medium", "high", "xhigh", "max")
    scales = []
    mean_lengths = []
    mean_answers = []
    for level in levels:
        enabled, think_scale, eos_scale, label = _resolve_thinking(
            {"reasoning_effort": level}, settings, seed=0
        )
        assert enabled is True
        assert label == level
        scales.append(think_scale)

        lengths = []
        answers = []
        for seed in range(40):
            events = list(
                generate_stream(
                    vocab,
                    SamplingConfig(
                        enable_thinking=True,
                        max_tokens=10_000,
                        eos_scale=eos_scale,
                        think_scale=think_scale,
                        seed=seed,
                    ),
                )
            )
            lengths.append(events[-1].reasoning_tokens)
            answers.append(events[-1].answer_tokens)
        mean_lengths.append(statistics.mean(lengths))
        mean_answers.append(statistics.mean(answers))

    # Scales strictly increase and gap between low and high is well over 10x
    assert all(b > a for a, b in zip(scales, scales[1:]))
    assert scales[levels.index("high")] / scales[levels.index("low")] >= 20.0
    assert scales[levels.index("max")] / scales[levels.index("low")] >= 100.0
    # Measured mean thinking lengths strictly increase across all 6 effort tiers
    assert all(b > a for a, b in zip(mean_lengths, mean_lengths[1:]))
    assert mean_lengths[levels.index("high")] > mean_lengths[levels.index("low")] * 15
    # Even at max thinking effort, answer length remains bounded by eos_scale (doesn't explode with thinking)
    assert mean_answers[levels.index("max")] < 100


def test_thinking_disabled_never_emits_think_tokens(vocab):
    for seed in range(25):
        events = list(
            generate_stream(
                vocab,
                SamplingConfig(enable_thinking=False, max_tokens=500, eos_scale=30.0, seed=seed),
            )
        )
        kinds = [e.kind for e in events]
        assert EventKind.THINK_START not in kinds
        assert EventKind.THINK_TEXT not in kinds
        assert EventKind.THINK_END not in kinds
        assert kinds[-1] == EventKind.DONE
        assert events[-1].reasoning_tokens == 0
        assert events[-1].finish_reason == "stop"


def test_thinking_enabled_prefills_start_and_limits_end_to_at_most_once(vocab):
    saw_end_and_text = 0
    for seed in range(30):
        events = list(
            generate_stream(
                vocab,
                SamplingConfig(
                    enable_thinking=True,
                    max_tokens=1000,
                    eos_scale=90.0,
                    think_scale=20.0,
                    seed=seed,
                ),
            )
        )
        kinds = [e.kind for e in events]
        assert kinds[0] == EventKind.THINK_START
        end_count = kinds.count(EventKind.THINK_END)
        assert end_count <= 1
        assert kinds[-1] == EventKind.DONE
        assert events[-1].finish_reason == "stop"

        if end_count == 1:
            end_idx = kinds.index(EventKind.THINK_END)
            assert all(k != EventKind.THINK_TEXT for k in kinds[end_idx + 1 :])
            assert all(k != EventKind.TEXT for k in kinds[:end_idx])
            if any(k == EventKind.TEXT for k in kinds[end_idx + 1 :]):
                saw_end_and_text += 1

    assert saw_end_and_text >= 20


def test_max_tokens_hard_cap(vocab):
    events = list(
        generate_stream(
            vocab,
            SamplingConfig(enable_thinking=False, max_tokens=5, eos_scale=10_000.0, seed=7),
        )
    )
    done = events[-1]
    assert done.kind == EventKind.DONE
    assert done.finish_reason == "length"
    assert done.total_tokens == 5


# --- HTTP & Alias route tests ---


def test_models_list_and_404(client: TestClient):
    for path in ("/v1/models", "/models", "/model"):
        r = client.get(path)
        assert r.status_code == 200
        models = r.json()["data"]
        assert [m["id"] for m in models] == [DEFAULT_MODEL, FLASH_MODEL]

    assert client.get(f"/v1/models/{DEFAULT_MODEL}").status_code == 200
    assert client.get(f"/v1/models/{FLASH_MODEL}").status_code == 200
    assert client.get("/v1/models/random-gpt").status_code == 404


def test_flash_model_has_5x_tps_and_identical_thinking(vocab):
    assert _effective_tps(DEFAULT_MODEL, 60.0) == pytest.approx(60.0)
    assert _effective_tps(FLASH_MODEL, 60.0) == pytest.approx(300.0)
    assert _effective_tps("random-v1-flash", 60.0) == pytest.approx(300.0)
    assert _effective_tps(FLASH_MODEL, 0.0) == 0.0

    # Verify streaming pacing is ~5x faster for Random-V1-flash than Random-V1
    paced_app = create_app(
        settings=ServerSettings(default_eos_scale=200.0, tps=60.0),
        vocab=vocab,
    )
    paced_client = TestClient(paced_app)

    def timed_stream(model_name: str) -> tuple[float, str]:
        t0 = time.monotonic()
        chunks = []
        with paced_client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": "speed test"}],
                "reasoning_effort": "none",
                "max_tokens": 30,
                "stream": True,
                "seed": 77,
            },
        ) as res:
            assert res.status_code == 200
            for line in res.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    data = json.loads(line[6:])
                    if data["choices"]:
                        chunks.append(data["choices"][0]["delta"].get("content", ""))
        return time.monotonic() - t0, "".join(chunks)

    t_base, text_base = timed_stream(DEFAULT_MODEL)
    t_flash, text_flash = timed_stream(FLASH_MODEL)
    # Same seed -> identical generated text (same sampling/thinking logic)
    assert text_base == text_flash
    # 30 tokens @ 60 tps (~0.5s) vs 30 tokens @ 300 tps (~0.1s) -> >3x faster even with overhead
    assert t_base > t_flash * 3.0


def test_chat_inline_think_format(client: TestClient):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": True,
            "think_format": "inline",
            "seed": 42,
        },
    )
    assert r.status_code == 200
    msg = r.json()["choices"][0]["message"]
    assert "reasoning_content" not in msg
    assert msg["content"].startswith("<think>")
    assert msg["content"].count("</think>") <= 1

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": True,
            "think_format": "inline",
            "stream": True,
            "seed": 42,
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        pieces = []
        for line in stream_res.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                chunk = json.loads(line[6:])
                if chunk["choices"]:
                    pieces.append(chunk["choices"][0]["delta"].get("content", ""))
        assert "".join(pieces) == msg["content"]


def test_responses_strict_pydantic_validation(client: TestClient):
    event_adapter = TypeAdapter(ResponseStreamEvent)
    with client.stream(
        "POST",
        "/v1/responses",
        json={
            "model": DEFAULT_MODEL,
            "input": "Strict schema check",
            "reasoning": {"effort": "low"},
            "stream": True,
            "seed": 21,
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        validated = []
        for line in stream_res.iter_lines():
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                validated.append(event_adapter.validate_python(payload))
        assert validated[0].type == "response.created"
        assert validated[-1].type == "response.completed"
        OpenAIResponse.model_validate(validated[-1].response.model_dump())


def test_chat_random_thinking_when_flag_omitted(client: TestClient):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": DEFAULT_MODEL,
            "messages": [{"role": "user", "content": "flip a coin"}],
            "n": 20,
            "seed": 100,
        },
    )
    assert r.status_code == 200
    choices = r.json()["choices"]
    has_reasoning = ["reasoning_content" in c["message"] for c in choices]
    # Over 20 independent fair coin flips, both thinking and non-thinking choices should appear
    assert any(has_reasoning) and not all(has_reasoning)


# --- Official OpenAI SDK E2E tests ---


def test_sdk_models_list_and_retrieve(sdk_client: OpenAI):
    models = list(sdk_client.models.list())
    assert [m.id for m in models] == [DEFAULT_MODEL, FLASH_MODEL]
    assert sdk_client.models.retrieve(DEFAULT_MODEL).id == DEFAULT_MODEL
    assert sdk_client.models.retrieve(FLASH_MODEL).id == FLASH_MODEL
    with pytest.raises(NotFoundError) as exc_info:
        sdk_client.models.retrieve("nonexistent-model")
    assert exc_info.value.code == "model_not_found"


def test_sdk_chat_completions_non_stream_and_stream(sdk_client: OpenAI):
    # Non-stream, explicitly disable thinking via reasoning_effort="none"
    res = sdk_client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "user", "content": "Hello world"}],
        reasoning_effort="none",
        seed=1,
    )
    assert res.object == "chat.completion"
    assert res.choices[0].finish_reason == "stop"
    assert isinstance(res.choices[0].message.content, str)
    assert res.usage is not None and res.usage.prompt_tokens > 0
    assert res.usage.prompt_tokens_details is not None
    assert res.usage.prompt_tokens_details.cached_tokens == res.usage.prompt_tokens
    assert res.usage.prompt_tokens_details.cache_write_tokens == 0
    assert res.usage.completion_tokens_details.reasoning_tokens == 0

    # Stream, with explicit reasoning_effort="medium" + include_usage
    stream = sdk_client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "user", "content": "Think randomly"}],
        reasoning_effort="medium",
        stream=True,
        stream_options={"include_usage": True},
        seed=2,
    )
    reasoning_chunks: list[str] = []
    content_chunks: list[str] = []
    final_usage = None
    finish_reason = None
    for chunk in stream:
        if chunk.usage is not None:
            final_usage = chunk.usage
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta.content:
                content_chunks.append(delta.content)
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                reasoning_chunks.append(rc)
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

    assert finish_reason == "stop"
    assert final_usage is not None
    assert final_usage.prompt_tokens > 0
    assert final_usage.prompt_tokens_details is not None
    assert final_usage.prompt_tokens_details.cached_tokens == final_usage.prompt_tokens
    assert final_usage.completion_tokens > 0
    assert "".join(reasoning_chunks) or "".join(content_chunks)


def test_sdk_responses_non_stream_and_stream(sdk_client: OpenAI):
    # Non-stream with reasoning effort="low"
    resp = sdk_client.responses.create(
        model=DEFAULT_MODEL,
        instructions="Be chaotic.",
        input="Tell me a random story",
        reasoning={"effort": "low"},
        extra_body={"seed": 11},
    )
    assert resp.status == "completed"
    assert resp.usage is not None and resp.usage.input_tokens > 0
    assert resp.usage.input_tokens_details.cached_tokens == resp.usage.input_tokens
    assert resp.usage.input_tokens_details.cache_write_tokens == 0
    item_types = [item.type for item in resp.output]
    assert item_types[0] == "reasoning"

    # Stream with reasoning effort="low"
    stream = sdk_client.responses.create(
        model=DEFAULT_MODEL,
        input="Stream thoughts and text",
        reasoning={"effort": "low"},
        stream=True,
        extra_body={"seed": 12},
    )
    event_types: list[str] = []
    completed_resp = None
    for event in stream:
        event_types.append(event.type)
        if event.type == "response.completed":
            completed_resp = event.response

    assert event_types[0] == "response.created"
    assert event_types[-1] == "response.completed"
    assert completed_resp is not None
    assert completed_resp.usage is not None
    assert completed_resp.usage.input_tokens_details.cached_tokens == completed_resp.usage.input_tokens
    assert "response.reasoning_summary_text.done" in event_types

    # Stream with reasoning effort="none" (explicitly no thinking)
    stream_plain = sdk_client.responses.create(
        model=DEFAULT_MODEL,
        input="No thinking please",
        reasoning={"effort": "none"},
        stream=True,
        extra_body={"seed": 13},
    )
    plain_types = [ev.type for ev in stream_plain]
    assert "response.reasoning_summary_text.delta" not in plain_types
    assert plain_types[-1] == "response.completed"

    # Non-stream with reasoning effort="max" (verify SDK accepts "max" cleanly)
    resp_max = sdk_client.responses.create(
        model=DEFAULT_MODEL,
        input="Thunder thinking check",
        reasoning={"effort": "max"},
        extra_body={"seed": 15},
    )
    assert resp_max.status == "completed"
    assert resp_max.reasoning is not None and resp_max.reasoning.effort == "max"
    assert resp_max.output[0].type == "reasoning"

    # Max output tokens truncation -> incomplete
    trunc = sdk_client.responses.create(
        model=DEFAULT_MODEL,
        input="Truncate me",
        reasoning={"effort": "none"},
        max_output_tokens=3,
        extra_body={"seed": 14},
    )
    assert trunc.status == "incomplete"
    assert trunc.incomplete_details is not None
    assert trunc.incomplete_details.reason == "max_output_tokens"


# --- Official Anthropic SDK (Claude Code compatible) E2E tests ---


def test_anthropic_sdk_models_and_count_tokens(anthropic_client: Anthropic):
    models = list(anthropic_client.models.list())
    assert [m.id for m in models] == [DEFAULT_MODEL, FLASH_MODEL]
    retrieved = anthropic_client.models.retrieve(DEFAULT_MODEL)
    assert retrieved.id == DEFAULT_MODEL
    assert retrieved.type == "model"

    with pytest.raises(AnthropicNotFoundError):
        anthropic_client.models.retrieve("nonexistent-claude")

    counted = anthropic_client.messages.count_tokens(
        model=DEFAULT_MODEL,
        system="You are a chaotic assistant.",
        messages=[{"role": "user", "content": "Count my tokens please!"}],
    )
    assert counted.input_tokens > 0


def test_anthropic_sdk_messages_non_stream_and_stream(anthropic_client: Anthropic):
    # Non-stream with thinking enabled + 100% cache hit check
    msg = anthropic_client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=1024,
        system="Be chaotic.",
        messages=[{"role": "user", "content": "Think and reply randomly"}],
        thinking={"type": "enabled", "budget_tokens": 50},
        extra_body={"seed": 101},
    )
    assert msg.type == "message"
    assert msg.role == "assistant"
    assert msg.stop_reason == "end_turn"
    assert msg.content[0].type == "thinking"
    assert msg.content[0].signature.startswith("sig_")
    assert msg.usage.input_tokens == 0
    assert msg.usage.cache_creation_input_tokens == 0
    assert msg.usage.cache_read_input_tokens > 0
    assert msg.usage.output_tokens > 0

    # Non-stream with thinking explicitly disabled
    plain = anthropic_client.messages.create(
        model=FLASH_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": "No thinking"}],
        thinking={"type": "disabled"},
        extra_body={"seed": 102},
    )
    assert all(block.type == "text" for block in plain.content)

    # Stream with output_config effort + Claude Code style multi-block content
    with anthropic_client.messages.stream(
        model=DEFAULT_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": [{"type": "text", "text": "Stream Claude!"}]}],
        extra_body={"output_config": {"effort": "low"}, "seed": 103},
    ) as stream:
        final_msg = stream.get_final_message()
    assert final_msg.stop_reason == "end_turn"
    assert final_msg.content[0].type == "thinking"
    assert final_msg.usage.input_tokens == 0
    assert final_msg.usage.cache_read_input_tokens > 0

    # Max tokens truncation
    trunc = anthropic_client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=3,
        messages=[{"role": "user", "content": "Truncate"}],
        thinking={"type": "disabled"},
        extra_body={"seed": 104},
    )
    assert trunc.stop_reason == "max_tokens"


def test_anthropic_strict_sse_pydantic_validation(client: TestClient):
    event_adapter = TypeAdapter(RawMessageStreamEvent)
    with client.stream(
        "POST",
        "/v1/messages",
        headers={"anthropic-version": "2023-06-01"},
        json={
            "model": DEFAULT_MODEL,
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "Strict Anthropic SSE check"}],
            "thinking": {"type": "enabled", "budget_tokens": 40},
            "stream": True,
            "seed": 105,
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        validated = []
        for line in stream_res.iter_lines():
            if line.startswith("data: "):
                validated.append(event_adapter.validate_python(json.loads(line[6:])))
        assert validated[0].type == "message_start"
        assert validated[-1].type == "message_stop"


def test_gemini_json_array_stream_and_hidden_thoughts(client: TestClient):
    # Non-SSE streamGenerateContent returns a valid JSON array of chunks
    r = client.post(
        f"/v1beta/models/{DEFAULT_MODEL}:streamGenerateContent",
        json={
            "contents": [{"role": "user", "parts": [{"text": "Hide thoughts please"}]}],
            "generationConfig": {
                "seed": 205,
                "thinkingConfig": {"includeThoughts": False, "thinkingLevel": "LOW"},
            },
        },
    )
    assert r.status_code == 200
    chunks = r.json()
    assert isinstance(chunks, list) and len(chunks) >= 1
    # Hidden thoughts: no part has thought=True, yet thoughtsTokenCount > 0 in final usage
    for chunk in chunks:
        for part in chunk["candidates"][0]["content"]["parts"]:
            assert not part.get("thought")
    assert chunks[-1]["usageMetadata"]["thoughtsTokenCount"] > 0
    assert (
        chunks[-1]["usageMetadata"]["cachedContentTokenCount"]
        == chunks[-1]["usageMetadata"]["promptTokenCount"]
    )


# --- Official Google GenAI SDK (Gemini API) E2E tests ---


def test_gemini_sdk_models_and_count_tokens(gemini_client: genai.Client):
    models = list(gemini_client.models.list())
    names = [m.name for m in models]
    assert names == [f"models/{DEFAULT_MODEL}", f"models/{FLASH_MODEL}"]

    got = gemini_client.models.get(model=DEFAULT_MODEL)
    assert got.name == f"models/{DEFAULT_MODEL}"

    counted = gemini_client.models.count_tokens(
        model=DEFAULT_MODEL,
        contents="Count tokens in Gemini protocol!",
    )
    assert counted.total_tokens is not None and counted.total_tokens > 0
    assert counted.cached_content_token_count == counted.total_tokens


def test_gemini_sdk_generate_and_stream(gemini_client: genai.Client):
    # Non-stream with thinking level LOW + 100% cache hit
    resp = gemini_client.models.generate_content(
        model=DEFAULT_MODEL,
        contents="Hello Gemini chaos!",
        config=gtypes.GenerateContentConfig(
            system_instruction="Be wonderfully random.",
            seed=201,
            thinking_config=gtypes.ThinkingConfig(
                include_thoughts=True,
                thinking_level=gtypes.ThinkingLevel.LOW,
            ),
        ),
    )
    assert resp.candidates is not None and len(resp.candidates) == 1
    assert resp.candidates[0].finish_reason == gtypes.FinishReason.STOP
    parts = resp.candidates[0].content.parts
    assert any(p.thought for p in parts)
    assert resp.usage_metadata is not None
    assert resp.usage_metadata.prompt_token_count > 0
    assert resp.usage_metadata.cached_content_token_count == resp.usage_metadata.prompt_token_count
    assert (resp.usage_metadata.thoughts_token_count or 0) > 0

    # Non-stream with thinkingBudget=0 (explicitly disabled)
    plain = gemini_client.models.generate_content(
        model=FLASH_MODEL,
        contents="No thoughts",
        config=gtypes.GenerateContentConfig(
            seed=202,
            thinking_config=gtypes.ThinkingConfig(thinking_budget=0),
        ),
    )
    assert all(not p.thought for p in plain.candidates[0].content.parts)
    assert (plain.usage_metadata.thoughts_token_count or 0) == 0

    # Stream (SSE) with thinking enabled
    stream = gemini_client.models.generate_content_stream(
        model=DEFAULT_MODEL,
        contents="Stream random tokens",
        config=gtypes.GenerateContentConfig(
            seed=203,
            thinking_config=gtypes.ThinkingConfig(
                include_thoughts=True,
                thinking_level=gtypes.ThinkingLevel.LOW,
            ),
        ),
    )
    saw_thought = False
    last_usage = None
    last_finish = None
    for chunk in stream:
        if chunk.candidates:
            cand = chunk.candidates[0]
            if cand.content and cand.content.parts:
                for p in cand.content.parts:
                    if p.thought:
                        saw_thought = True
            if cand.finish_reason:
                last_finish = cand.finish_reason
        if chunk.usage_metadata:
            last_usage = chunk.usage_metadata

    assert saw_thought is True
    assert last_finish == gtypes.FinishReason.STOP
    assert last_usage is not None
    assert last_usage.cached_content_token_count == last_usage.prompt_token_count

    # Max output tokens truncation
    trunc = gemini_client.models.generate_content(
        model=DEFAULT_MODEL,
        contents="Truncate Gemini",
        config=gtypes.GenerateContentConfig(
            max_output_tokens=3,
            seed=204,
            thinking_config=gtypes.ThinkingConfig(thinking_budget=0),
        ),
    )
    assert trunc.candidates[0].finish_reason == gtypes.FinishReason.MAX_TOKENS


def test_cross_protocol_thinking_resolution():
    settings = ServerSettings(default_eos_scale=220.0, default_think_scale=400.0)
    # Anthropic output_config effort="max"
    en, ts, _, eff = _resolve_thinking({"output_config": {"effort": "max"}}, settings, seed=0)
    assert (en, ts, eff) == (True, 18000.0, "max")
    # Anthropic thinking.budget_tokens without effort
    en, ts, _, eff = _resolve_thinking(
        {"thinking": {"type": "enabled", "budget_tokens": 890}}, settings, seed=0
    )
    assert en is True and ts == pytest.approx(1000.0)
    # Gemini thinkingConfig.thinkingLevel HIGH
    en, ts, _, eff = _resolve_thinking(
        {"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}, settings, seed=0
    )
    assert (en, ts, eff) == (True, 2000.0, "high")
    # Gemini thinkingBudget=0 disables thinking
    en, _, _, eff = _resolve_thinking(
        {"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}, settings, seed=0
    )
    assert (en, eff) == (False, None)


# --- Official Google GenAI SDK Decisions API E2E tests ---


def test_gemini_sdk_decisions_all_question_types(gemini_client: genai.Client):
    result = gemini_client.decisions.create(
        model=DEFAULT_MODEL,
        input="The blue mug I ordered on Monday arrived cracked on Wednesday.",
        questions={
            "is_damaged": {
                "type": "noul",
                "instructions": "Did the item arrive damaged?",
            },
            "routing": {
                "type": "choice",
                "instructions": "Route this ticket.",
                "criteria": {
                    "refund": "Issue a full refund",
                    "replace": "Send a replacement",
                    "escalate": "Escalate to human support",
                },
            },
            "severity": {
                "type": "score",
                "instructions": "Rate issue severity from 0 to 3.",
                "criteria": ["None", "Minor", "Moderate", "Critical"],
            },
        },
        extra_body={"seed": 301},
    )

    assert result.answers is not None
    noul_ans = result.answers["is_damaged"]
    assert noul_ans.type == "noul"
    assert 0.0 <= noul_ans.noul <= 1.0
    assert noul_ans.confidence == pytest.approx(max(noul_ans.noul, 1.0 - noul_ans.noul))

    choice_ans = result.answers["routing"]
    assert choice_ans.type == "choice"
    assert choice_ans.choice in {"refund", "replace", "escalate"}
    assert sum(choice_ans.probabilities.values()) == pytest.approx(1.0)
    assert choice_ans.confidence == pytest.approx(choice_ans.probabilities[choice_ans.choice])

    score_ans = result.answers["severity"]
    assert score_ans.type == "score"
    assert 0.0 <= score_ans.score <= 3.0
    assert sum(score_ans.probabilities.values()) == pytest.approx(1.0)
    assert score_ans.legend == {"0": "None", "1": "Minor", "2": "Moderate", "3": "Critical"}
    assert score_ans.confidence == pytest.approx(max(score_ans.probabilities.values()))

    # 100% cache hit & 0 output tokens
    assert result.usage is not None
    assert result.usage.total_input_tokens > 0
    assert result.usage.total_cached_tokens == result.usage.total_input_tokens
    assert result.usage.total_output_tokens == 0


def test_decisions_choice_is_uniform_and_validates_bad_requests(client: TestClient):
    counts = {"a": 0, "b": 0, "c": 0}
    for seed in range(300):
        r = client.post(
            "/v1beta/decisions",
            json={
                "model": DEFAULT_MODEL,
                "input": "pick one",
                "seed": seed,
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Pick fairly",
                        "criteria": {"a": "A", "b": "B", "c": "C"},
                    }
                },
            },
        )
        assert r.status_code == 200
        counts[r.json()["answers"]["q"]["choice"]] += 1

    # Each of 3 options should win roughly 1/3 of 300 trials (~100 each)
    for opt, cnt in counts.items():
        assert 70 <= cnt <= 130, f"Option {opt} count {cnt} looks biased"

    # Bad request: empty questions or <2 choice options -> 400
    assert client.post("/v1beta/decisions", json={"model": DEFAULT_MODEL, "input": "x", "questions": {}}).status_code == 400
    assert (
        client.post(
            "/v1beta/decisions",
            json={
                "model": DEFAULT_MODEL,
                "input": "x",
                "questions": {"q": {"type": "choice", "instructions": "bad", "criteria": {"only_one": "1"}}},
            },
        ).status_code
        == 400
    )
