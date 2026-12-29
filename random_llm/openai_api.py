"""OpenAI-compatible Chat Completions and Responses API router."""

from __future__ import annotations

import time
from typing import Any, AsyncIterator, Iterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .common import (
    DEFAULT_MODEL,
    ServerSettings,
    ThinkFormat,
    TokenPacer,
    effective_tps,
    extract_text,
    new_id,
    parse_int,
    parse_optional_int,
    resolve_thinking,
    sse_data,
    sse_event,
)
from .sampler import EventKind, GenerationEvent, SamplingConfig, generate_stream
from .vocab import Vocab


def _resolve_think_format(body: dict[str, Any], default: ThinkFormat) -> ThinkFormat:
    fmt = body.get("think_format")
    return fmt if fmt in ("separate", "inline") else default


def _chat_event_channel(ev: GenerationEvent, think_format: ThinkFormat) -> tuple[str, str] | None:
    if think_format == "inline":
        if ev.kind in (EventKind.THINK_START, EventKind.THINK_TEXT, EventKind.THINK_END, EventKind.TEXT):
            return ("content", ev.text)
        return None
    if ev.kind == EventKind.THINK_TEXT:
        return ("reasoning_content", ev.text)
    if ev.kind == EventKind.TEXT:
        return ("content", ev.text)
    return None


def _chat_usage(prompt_tokens: int, done: GenerationEvent) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": done.total_tokens,
        "total_tokens": prompt_tokens + done.total_tokens,
        "prompt_tokens_details": {
            "cached_tokens": prompt_tokens,
            "cache_write_tokens": 0,
        },
        "completion_tokens_details": {
            "reasoning_tokens": done.reasoning_tokens,
        },
    }


def _responses_usage(input_tokens: int, done: GenerationEvent) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {
            "cached_tokens": input_tokens,
            "cache_write_tokens": 0,
        },
        "output_tokens": done.total_tokens,
        "output_tokens_details": {
            "reasoning_tokens": done.reasoning_tokens,
        },
        "total_tokens": input_tokens + done.total_tokens,
    }


def _iter_responses_events(
    *,
    vocab: Vocab,
    config: SamplingConfig,
    model: str,
    input_tokens: int,
    instructions: str | None,
    max_output_tokens: int | None,
    reasoning_effort: str | None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Single generator producing the full Responses API SSE lifecycle and final Response object."""
    resp_id = new_id("resp")
    created_at = int(time.time())
    seq = 0

    reasoning_meta = {"effort": reasoning_effort, "summary": "detailed"} if config.enable_thinking else None
    completed_items: list[dict[str, Any]] = []

    def make_event(event_type: str, **payload: Any) -> tuple[str, dict[str, Any]]:
        nonlocal seq
        body = {"type": event_type, "sequence_number": seq, **payload}
        seq += 1
        return event_type, body

    def build_response(
        status: str,
        output: list[dict[str, Any]],
        usage: dict[str, Any] | None = None,
        incomplete_details: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": status,
            "error": None,
            "incomplete_details": incomplete_details,
            "instructions": instructions,
            "max_output_tokens": max_output_tokens,
            "model": model,
            "output": output,
            "parallel_tool_calls": False,
            "reasoning": reasoning_meta,
            "tool_choice": "none",
            "tools": [],
            "usage": usage,
        }

    initial = build_response("in_progress", [])
    yield make_event("response.created", response=initial)
    yield make_event("response.in_progress", response=initial)

    rs_id: str | None = None
    rs_index: int = -1
    rs_buf: list[str] = []

    msg_id: str | None = None
    msg_index: int = -1
    msg_buf: list[str] = []

    def open_message() -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal msg_id, msg_index
        msg_id = new_id("msg")
        msg_index = len(completed_items)
        item = {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        }
        yield make_event("response.output_item.added", output_index=msg_index, item=item)
        yield make_event(
            "response.content_part.added",
            item_id=msg_id,
            output_index=msg_index,
            content_index=0,
            part={"type": "output_text", "text": "", "annotations": []},
        )

    def close_reasoning(item_status: str) -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal rs_id
        assert rs_id is not None
        full_reasoning = "".join(rs_buf)
        summary_part = {"type": "summary_text", "text": full_reasoning}
        yield make_event(
            "response.reasoning_summary_text.done",
            item_id=rs_id,
            output_index=rs_index,
            summary_index=0,
            text=full_reasoning,
        )
        yield make_event(
            "response.reasoning_summary_part.done",
            item_id=rs_id,
            output_index=rs_index,
            summary_index=0,
            part=summary_part,
        )
        done_item = {
            "id": rs_id,
            "type": "reasoning",
            "status": item_status,
            "summary": [summary_part],
            "content": [{"type": "reasoning_text", "text": full_reasoning}],
        }
        completed_items.append(done_item)
        yield make_event("response.output_item.done", output_index=rs_index, item=done_item)
        rs_id = None

    def close_message(item_status: str) -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal msg_id
        assert msg_id is not None
        full_text = "".join(msg_buf)
        part = {"type": "output_text", "text": full_text, "annotations": []}
        yield make_event(
            "response.output_text.done",
            item_id=msg_id,
            output_index=msg_index,
            content_index=0,
            text=full_text,
            logprobs=[],
        )
        yield make_event(
            "response.content_part.done",
            item_id=msg_id,
            output_index=msg_index,
            content_index=0,
            part=part,
        )
        done_item = {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "status": item_status,
            "content": [part],
        }
        completed_items.append(done_item)
        yield make_event("response.output_item.done", output_index=msg_index, item=done_item)
        msg_id = None

    for ev in generate_stream(vocab, config):
        if ev.kind == EventKind.THINK_START:
            rs_id = new_id("rs")
            rs_index = len(completed_items)
            item = {"id": rs_id, "type": "reasoning", "status": "in_progress", "summary": []}
            yield make_event("response.output_item.added", output_index=rs_index, item=item)
            yield make_event(
                "response.reasoning_summary_part.added",
                item_id=rs_id,
                output_index=rs_index,
                summary_index=0,
                part={"type": "summary_text", "text": ""},
            )
        elif ev.kind == EventKind.THINK_TEXT and rs_id is not None:
            rs_buf.append(ev.text)
            yield make_event(
                "response.reasoning_summary_text.delta",
                item_id=rs_id,
                output_index=rs_index,
                summary_index=0,
                delta=ev.text,
            )
        elif ev.kind == EventKind.THINK_END and rs_id is not None:
            yield from close_reasoning("completed")
        elif ev.kind == EventKind.TEXT:
            if msg_id is None:
                yield from open_message()
            msg_buf.append(ev.text)
            yield make_event(
                "response.output_text.delta",
                item_id=msg_id,
                output_index=msg_index,
                content_index=0,
                delta=ev.text,
                logprobs=[],
            )
        elif ev.kind == EventKind.DONE:
            is_complete = ev.finish_reason == "stop"
            item_status = "completed" if is_complete else "incomplete"
            ended_inside_thinking = rs_id is not None

            if rs_id is not None:
                yield from close_reasoning(item_status)

            if msg_id is None and not ended_inside_thinking:
                yield from open_message()
            if msg_id is not None:
                yield from close_message(item_status)

            final_resp = build_response(
                status=item_status,
                output=list(completed_items),
                usage=_responses_usage(input_tokens, ev),
                incomplete_details=None if is_complete else {"reason": "max_output_tokens"},
            )
            yield make_event(
                "response.completed" if is_complete else "response.incomplete",
                response=final_resp,
            )


def build_openai_router(cfg: ServerSettings, vocab: Vocab) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/chat/completions")
    @router.post("/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        model = str(body.get("model") or DEFAULT_MODEL)
        stream = bool(body.get("stream", False))
        n = parse_int(body.get("n"), 1)
        max_tokens = parse_int(
            body.get("max_completion_tokens") or body.get("max_tokens"),
            cfg.default_max_tokens,
        )
        seed = parse_optional_int(body.get("seed"))
        think_format = _resolve_think_format(body, cfg.think_format)

        prompt_tokens = vocab.count_tokens(extract_text(body.get("messages")))
        cmpl_id = new_id("chatcmpl")
        created = int(time.time())

        if not stream:
            choices = []
            total_reasoning = 0
            total_answer = 0
            for idx in range(n):
                choice_seed = (seed + idx) if seed is not None else None
                enable_thinking, think_scale, eos_scale, _ = resolve_thinking(body, cfg, choice_seed)
                sampling = SamplingConfig(
                    enable_thinking=enable_thinking,
                    max_tokens=max_tokens,
                    eos_scale=eos_scale,
                    think_scale=think_scale,
                    seed=choice_seed,
                )
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                done_ev: GenerationEvent | None = None
                for ev in generate_stream(vocab, sampling):
                    if ev.kind == EventKind.DONE:
                        done_ev = ev
                    elif mapped := _chat_event_channel(ev, think_format):
                        field, text = mapped
                        (reasoning_parts if field == "reasoning_content" else content_parts).append(text)

                assert done_ev is not None
                total_reasoning += done_ev.reasoning_tokens
                total_answer += done_ev.answer_tokens
                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(content_parts),
                }
                if enable_thinking and think_format == "separate":
                    message["reasoning_content"] = "".join(reasoning_parts)
                choices.append(
                    {
                        "index": idx,
                        "message": message,
                        "logprobs": None,
                        "finish_reason": done_ev.finish_reason,
                    }
                )

            agg_done = GenerationEvent(
                kind=EventKind.DONE,
                reasoning_tokens=total_reasoning,
                answer_tokens=total_answer,
            )
            return JSONResponse(
                {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": choices,
                    "usage": _chat_usage(prompt_tokens, agg_done),
                }
            )

        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        pacer = TokenPacer(effective_tps(model, cfg.tps))
        enable_thinking, think_scale, eos_scale, _ = resolve_thinking(body, cfg, seed)
        sampling = SamplingConfig(
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            eos_scale=eos_scale,
            think_scale=think_scale,
            seed=seed,
        )

        async def stream_chat() -> AsyncIterator[str]:
            def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
                return sse_data(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "logprobs": None,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                )

            yield chunk({"role": "assistant", "content": ""})
            done_ev: GenerationEvent | None = None
            for ev in generate_stream(vocab, sampling):
                if ev.kind == EventKind.DONE:
                    done_ev = ev
                    yield chunk({}, finish_reason=ev.finish_reason)
                elif mapped := _chat_event_channel(ev, think_format):
                    field, text = mapped
                    yield chunk({field: text})
                    await pacer.pace()

            if include_usage and done_ev is not None:
                yield sse_data(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": _chat_usage(prompt_tokens, done_ev),
                    }
                )
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            stream_chat(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/v1/responses")
    @router.post("/responses")
    async def responses_endpoint(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        model = str(body.get("model") or DEFAULT_MODEL)
        stream = bool(body.get("stream", False))
        instructions = body.get("instructions") if isinstance(body.get("instructions"), str) else None
        raw_max_out = parse_optional_int(body.get("max_output_tokens"))
        max_tokens = max(1, raw_max_out) if raw_max_out is not None else cfg.default_max_tokens
        seed = parse_optional_int(body.get("seed"))
        enable_thinking, think_scale, eos_scale, effort = resolve_thinking(body, cfg, seed)

        input_text = "\n".join(
            part
            for part in (extract_text(instructions), extract_text(body.get("input")))
            if part
        )
        input_tokens = vocab.count_tokens(input_text)
        sampling = SamplingConfig(
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            eos_scale=eos_scale,
            think_scale=think_scale,
            seed=seed,
        )

        event_iter = _iter_responses_events(
            vocab=vocab,
            config=sampling,
            model=model,
            input_tokens=input_tokens,
            instructions=instructions,
            max_output_tokens=raw_max_out,
            reasoning_effort=effort,
        )

        if not stream:
            final_response: dict[str, Any] | None = None
            for event_type, payload in event_iter:
                if event_type in ("response.completed", "response.incomplete"):
                    final_response = payload["response"]
            assert final_response is not None
            return JSONResponse(final_response)

        pacer = TokenPacer(effective_tps(model, cfg.tps))

        async def stream_responses() -> AsyncIterator[str]:
            for event_type, payload in event_iter:
                yield sse_event(event_type, payload)
                if event_type in (
                    "response.reasoning_summary_text.delta",
                    "response.output_text.delta",
                ):
                    await pacer.pace()

        return StreamingResponse(
            stream_responses(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
