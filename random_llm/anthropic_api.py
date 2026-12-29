"""Anthropic Messages API router (compatible with Claude Code and official anthropic SDK)."""

from __future__ import annotations

from typing import Any, AsyncIterator, Iterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .common import (
    BUILTIN_MODEL_IDS,
    DEFAULT_MODEL,
    MODEL_CREATED_ISO,
    ServerSettings,
    TokenPacer,
    ToolChoiceSpec,
    ToolDef,
    effective_tps,
    extract_text,
    new_id,
    parse_int,
    parse_optional_int,
    plan_tool_calls,
    resolve_thinking,
    sse_event,
)
from .sampler import EventKind, SamplingConfig, StructuredOutputSpec, generate_stream
from .vocab import Vocab


def is_anthropic_request(request: Request) -> bool:
    return "anthropic-version" in request.headers


def anthropic_model_info(model_id: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "type": "model",
        "display_name": model_id,
        "created_at": MODEL_CREATED_ISO,
        "lifecycle": "active",
    }


def anthropic_model_list() -> dict[str, Any]:
    return {
        "data": [anthropic_model_info(mid) for mid in BUILTIN_MODEL_IDS],
        "first_id": BUILTIN_MODEL_IDS[0],
        "last_id": BUILTIN_MODEL_IDS[-1],
        "has_more": False,
    }


def _anthropic_usage(input_tokens: int, output_tokens: int) -> dict[str, Any]:
    # In Anthropic's accounting, total input = input_tokens + cache_creation + cache_read.
    # Reporting all input under cache_read_input_tokens yields a 100% cache hit rate.
    return {
        "input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _count_anthropic_input(body: dict[str, Any], vocab: Vocab) -> int:
    text = "\n".join(
        part
        for part in (extract_text(body.get("system")), extract_text(body.get("messages")))
        if part
    )
    return vocab.count_tokens(text)


def _parse_anthropic_tools(raw_tools: Any) -> list[ToolDef]:
    if not isinstance(raw_tools, list):
        return []
    result: list[ToolDef] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if isinstance(name, str) and name:
            schema = item.get("input_schema")
            result.append(ToolDef(name=name, schema=schema if isinstance(schema, dict) else None))
    return result


def _parse_anthropic_tool_choice(raw: Any) -> ToolChoiceSpec:
    if not isinstance(raw, dict):
        return ToolChoiceSpec(mode="auto", allow_parallel=True)
    tc_type = str(raw.get("type", "auto")).strip().lower()
    allow_parallel = not bool(raw.get("disable_parallel_tool_use", False))
    if tc_type == "none":
        return ToolChoiceSpec(mode="none", allow_parallel=allow_parallel)
    if tc_type == "any":
        return ToolChoiceSpec(mode="required", allow_parallel=allow_parallel)
    if tc_type == "tool":
        name = raw.get("name")
        if isinstance(name, str) and name:
            return ToolChoiceSpec(mode="required", allowed_names=(name,), allow_parallel=False)
    return ToolChoiceSpec(mode="auto", allow_parallel=allow_parallel)


def _count_anthropic_tool_turns(messages: Any) -> int:
    if not isinstance(messages, list):
        return 0
    turns = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if msg.get("role") == "assistant" and isinstance(content, list):
            if any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content):
                turns += 1
    if turns > 0:
        return turns
    # Fallback: count user messages containing tool_result blocks
    return sum(
        1
        for msg in messages
        if isinstance(msg, dict)
        and isinstance(msg.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in msg["content"])
    )


def _parse_anthropic_structured_output(body: dict[str, Any]) -> StructuredOutputSpec | None:
    out_cfg = body.get("output_config")
    fmt = out_cfg.get("format") if isinstance(out_cfg, dict) else None
    if fmt is None:
        fmt = body.get("output_format")
    if not isinstance(fmt, dict):
        return None
    if str(fmt.get("type", "")).strip().lower() == "json_schema":
        schema = fmt.get("schema")
        return StructuredOutputSpec(
            mode="json_schema",
            schema=schema if isinstance(schema, dict) else None,
        )
    return None


def _iter_anthropic_events(
    *,
    vocab: Vocab,
    config: SamplingConfig,
    model: str,
    input_tokens: int,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Single generator producing Anthropic SSE events and the complete Message payload."""
    msg_id = new_id("msg")
    content_blocks: list[dict[str, Any]] = []

    yield (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": _anthropic_usage(input_tokens, 0),
            },
        },
    )

    think_idx: int | None = None
    think_buf: list[str] = []
    text_idx: int | None = None
    text_buf: list[str] = []
    tool_idx: int | None = None
    emitted_tool_calls = False

    def open_text() -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal text_idx
        text_idx = len(content_blocks)
        yield (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": text_idx,
                "content_block": {"type": "text", "text": ""},
            },
        )

    def close_thinking() -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal think_idx
        assert think_idx is not None
        signature = new_id("sig")
        yield (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": think_idx,
                "delta": {"type": "signature_delta", "signature": signature},
            },
        )
        yield (
            "content_block_stop",
            {"type": "content_block_stop", "index": think_idx},
        )
        content_blocks.append(
            {
                "type": "thinking",
                "thinking": "".join(think_buf),
                "signature": signature,
            }
        )
        think_idx = None

    def close_text() -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal text_idx
        assert text_idx is not None
        yield (
            "content_block_stop",
            {"type": "content_block_stop", "index": text_idx},
        )
        content_blocks.append({"type": "text", "text": "".join(text_buf)})
        text_idx = None

    for ev in generate_stream(vocab, config):
        if ev.kind == EventKind.THINK_START:
            think_idx = len(content_blocks)
            yield (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": think_idx,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            )
        elif ev.kind == EventKind.THINK_TEXT and think_idx is not None:
            think_buf.append(ev.text)
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": think_idx,
                    "delta": {"type": "thinking_delta", "thinking": ev.text},
                },
            )
        elif ev.kind == EventKind.THINK_END and think_idx is not None:
            yield from close_thinking()
        elif ev.kind == EventKind.TOOL_CALL_START:
            emitted_tool_calls = True
            tool_idx = len(content_blocks)
            yield (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": tool_idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": ev.call_id,
                        "name": ev.tool_name,
                        "input": {},
                    },
                },
            )
        elif ev.kind == EventKind.TOOL_CALL_DELTA and tool_idx is not None:
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": tool_idx,
                    "delta": {"type": "input_json_delta", "partial_json": ev.text},
                },
            )
        elif ev.kind == EventKind.TOOL_CALL_END and tool_idx is not None:
            yield (
                "content_block_stop",
                {"type": "content_block_stop", "index": tool_idx},
            )
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": ev.call_id,
                    "name": ev.tool_name,
                    "input": ev.arguments if isinstance(ev.arguments, dict) else {},
                }
            )
            tool_idx = None
        elif ev.kind == EventKind.TEXT:
            if text_idx is None:
                yield from open_text()
            text_buf.append(ev.text)
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": text_idx,
                    "delta": {"type": "text_delta", "text": ev.text},
                },
            )
        elif ev.kind == EventKind.DONE:
            ended_inside_thinking = think_idx is not None
            if think_idx is not None:
                yield from close_thinking()
            if text_idx is None and not ended_inside_thinking and not emitted_tool_calls:
                yield from open_text()
            if text_idx is not None:
                yield from close_text()

            if ev.finish_reason == "tool_calls":
                stop_reason = "tool_use"
            elif ev.finish_reason == "stop":
                stop_reason = "end_turn"
            else:
                stop_reason = "max_tokens"

            usage = _anthropic_usage(input_tokens, ev.total_tokens)
            yield (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": usage,
                },
            )
            yield (
                "message_stop",
                {
                    "type": "message_stop",
                    # Internal key stripped before SSE emission, consumed by non-stream builder
                    "_message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": list(content_blocks),
                        "stop_reason": stop_reason,
                        "stop_sequence": None,
                        "usage": usage,
                    },
                },
            )


def build_anthropic_router(cfg: ServerSettings, vocab: Vocab) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/messages/count_tokens")
    @router.post("/messages/count_tokens")
    async def count_tokens(request: Request) -> dict[str, Any]:
        body: dict[str, Any] = await request.json()
        return {"input_tokens": _count_anthropic_input(body, vocab)}

    @router.post("/v1/messages")
    @router.post("/messages")
    async def create_message(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        model = str(body.get("model") or DEFAULT_MODEL)
        stream = bool(body.get("stream", False))
        max_tokens = parse_int(body.get("max_tokens"), cfg.default_max_tokens)
        seed = parse_optional_int(body.get("seed"))
        enable_thinking, think_scale, eos_scale, _ = resolve_thinking(body, cfg, seed)

        tools = _parse_anthropic_tools(body.get("tools"))
        tool_choice = _parse_anthropic_tool_choice(body.get("tool_choice"))
        prior_tool_turns = _count_anthropic_tool_turns(body.get("messages"))
        structured = _parse_anthropic_structured_output(body)
        planned_tools = plan_tool_calls(
            tools=tools,
            choice=tool_choice,
            prior_tool_turns=prior_tool_turns,
            vocab=vocab,
            settings=cfg,
            id_prefix="toolu",
            seed=seed,
        )

        input_tokens = _count_anthropic_input(body, vocab)
        sampling = SamplingConfig(
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            eos_scale=eos_scale,
            think_scale=think_scale,
            seed=seed,
            planned_tool_calls=planned_tools,
            structured_output=None if planned_tools else structured,
        )

        event_iter = _iter_anthropic_events(
            vocab=vocab,
            config=sampling,
            model=model,
            input_tokens=input_tokens,
        )

        if not stream:
            final_message: dict[str, Any] | None = None
            for event_type, payload in event_iter:
                if event_type == "message_stop":
                    final_message = payload["_message"]
            assert final_message is not None
            return JSONResponse(final_message)

        pacer = TokenPacer(effective_tps(model, cfg.tps))

        async def stream_messages() -> AsyncIterator[str]:
            for event_type, payload in event_iter:
                wire_payload = {"type": "message_stop"} if event_type == "message_stop" else payload
                yield sse_event(event_type, wire_payload)
                if event_type == "content_block_delta" and payload["delta"]["type"] in (
                    "thinking_delta",
                    "text_delta",
                    "input_json_delta",
                ):
                    await pacer.pace()

        return StreamingResponse(
            stream_messages(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
