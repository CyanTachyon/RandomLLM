"""OpenAI-compatible Chat Completions and Responses API router."""

from __future__ import annotations

import base64
import time
from typing import Any, AsyncIterator, Iterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .common import (
    DEFAULT_MODEL,
    EMBED_MODEL,
    IMAGE_MODEL,
    ServerSettings,
    ThinkFormat,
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
    sse_data,
    sse_event,
)
from .media_gen import (
    DEFAULT_EMBEDDING_DIM,
    encode_embedding_base64,
    generate_embedding,
    generate_noise_png,
    parse_image_size,
)
from .sampler import (
    EventKind,
    GenerationEvent,
    SamplingConfig,
    StructuredOutputSpec,
    generate_stream,
)
from .vocab import Vocab


def _resolve_think_format(body: dict[str, Any], default: ThinkFormat) -> ThinkFormat:
    fmt = body.get("think_format")
    return fmt if fmt in ("separate", "inline") else default


def _parse_openai_tools(raw_tools: Any) -> list[ToolDef]:
    if not isinstance(raw_tools, list):
        return []
    result: list[ToolDef] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function":
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn.get("name")
            if isinstance(name, str) and name:
                params = fn.get("parameters")
                result.append(ToolDef(name=name, schema=params if isinstance(params, dict) else None))
    return result


def _parse_openai_tool_choice(body: dict[str, Any]) -> ToolChoiceSpec:
    raw = body.get("tool_choice")
    allow_parallel = bool(body.get("parallel_tool_calls", True))
    if raw is None or raw == "auto":
        return ToolChoiceSpec(mode="auto", allow_parallel=allow_parallel)
    if raw == "none":
        return ToolChoiceSpec(mode="none", allow_parallel=allow_parallel)
    if raw == "required":
        return ToolChoiceSpec(mode="required", allow_parallel=allow_parallel)
    if isinstance(raw, dict):
        fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
        name = fn.get("name")
        if isinstance(name, str) and name:
            return ToolChoiceSpec(mode="required", allowed_names=(name,), allow_parallel=False)
    return ToolChoiceSpec(mode="auto", allow_parallel=allow_parallel)


def _count_chat_tool_turns(messages: Any) -> int:
    if not isinstance(messages, list):
        return 0
    assistant_turns = sum(
        1
        for m in messages
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls")
    )
    if assistant_turns > 0:
        return assistant_turns
    # Fallback: count contiguous blocks of role=="tool" messages
    turns = 0
    in_tool_block = False
    for m in messages:
        is_tool = isinstance(m, dict) and m.get("role") == "tool"
        if is_tool and not in_tool_block:
            turns += 1
        in_tool_block = is_tool
    return turns


def _count_responses_tool_turns(input_val: Any) -> int:
    if not isinstance(input_val, list):
        return 0
    # Count contiguous groups of function_call_output (or function_call) items
    def count_runs(target_type: str) -> int:
        runs = 0
        in_run = False
        for item in input_val:
            matched = isinstance(item, dict) and item.get("type") == target_type
            if matched and not in_run:
                runs += 1
            in_run = matched
        return runs

    return max(count_runs("function_call_output"), count_runs("function_call"))


def _parse_openai_structured_output(fmt: Any) -> StructuredOutputSpec | None:
    if not isinstance(fmt, dict):
        return None
    f_type = str(fmt.get("type", "")).strip().lower()
    if f_type == "json_object":
        return StructuredOutputSpec(mode="json_object")
    if f_type == "json_schema":
        js = fmt.get("json_schema") if isinstance(fmt.get("json_schema"), dict) else fmt
        schema = js.get("schema")
        return StructuredOutputSpec(
            mode="json_schema",
            schema=schema if isinstance(schema, dict) else None,
        )
    return None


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
    raw_tools: list[dict[str, Any]],
    raw_tool_choice: Any,
    parallel_tool_calls: bool,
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
            "parallel_tool_calls": parallel_tool_calls,
            "reasoning": reasoning_meta,
            "tool_choice": raw_tool_choice if raw_tool_choice is not None else ("auto" if raw_tools else "none"),
            "tools": raw_tools,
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

    fc_id: str | None = None
    fc_call_id: str | None = None
    fc_name: str | None = None
    fc_index: int = -1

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

    emitted_tool_calls = False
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
        elif ev.kind == EventKind.TOOL_CALL_START:
            emitted_tool_calls = True
            fc_id = new_id("fc")
            fc_call_id = ev.call_id or new_id("call")
            fc_name = ev.tool_name or ""
            fc_index = len(completed_items)
            item = {
                "id": fc_id,
                "call_id": fc_call_id,
                "type": "function_call",
                "name": fc_name,
                "arguments": "",
                "status": "in_progress",
            }
            yield make_event("response.output_item.added", output_index=fc_index, item=item)
        elif ev.kind == EventKind.TOOL_CALL_DELTA and fc_id is not None:
            yield make_event(
                "response.function_call_arguments.delta",
                item_id=fc_id,
                output_index=fc_index,
                delta=ev.text,
            )
        elif ev.kind == EventKind.TOOL_CALL_END and fc_id is not None:
            yield make_event(
                "response.function_call_arguments.done",
                item_id=fc_id,
                output_index=fc_index,
                arguments=ev.text,
            )
            done_item = {
                "id": fc_id,
                "call_id": fc_call_id,
                "type": "function_call",
                "name": fc_name,
                "arguments": ev.text,
                "status": "completed",
            }
            completed_items.append(done_item)
            yield make_event("response.output_item.done", output_index=fc_index, item=done_item)
            fc_id = None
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
            is_complete = ev.finish_reason in ("stop", "tool_calls")
            item_status = "completed" if is_complete else "incomplete"
            ended_inside_thinking = rs_id is not None

            if rs_id is not None:
                yield from close_reasoning(item_status)

            if msg_id is None and not ended_inside_thinking and not emitted_tool_calls:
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

        tools = _parse_openai_tools(body.get("tools"))
        tool_choice = _parse_openai_tool_choice(body)
        prior_tool_turns = _count_chat_tool_turns(body.get("messages"))
        structured = _parse_openai_structured_output(body.get("response_format"))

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
                planned_tools = plan_tool_calls(
                    tools=tools,
                    choice=tool_choice,
                    prior_tool_turns=prior_tool_turns,
                    vocab=vocab,
                    settings=cfg,
                    id_prefix="call",
                    seed=choice_seed,
                )
                sampling = SamplingConfig(
                    enable_thinking=enable_thinking,
                    max_tokens=max_tokens,
                    eos_scale=eos_scale,
                    think_scale=think_scale,
                    seed=choice_seed,
                    planned_tool_calls=planned_tools,
                    structured_output=None if planned_tools else structured,
                )
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls_out: list[dict[str, Any]] = []
                done_ev: GenerationEvent | None = None
                for ev in generate_stream(vocab, sampling):
                    if ev.kind == EventKind.DONE:
                        done_ev = ev
                    elif ev.kind == EventKind.TOOL_CALL_END:
                        tool_calls_out.append(
                            {
                                "id": ev.call_id,
                                "type": "function",
                                "function": {"name": ev.tool_name, "arguments": ev.text},
                            }
                        )
                    elif mapped := _chat_event_channel(ev, think_format):
                        field, text = mapped
                        (reasoning_parts if field == "reasoning_content" else content_parts).append(text)

                assert done_ev is not None
                total_reasoning += done_ev.reasoning_tokens
                total_answer += done_ev.answer_tokens
                content_str = "".join(content_parts)
                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": None if (tool_calls_out and not content_str) else content_str,
                }
                if tool_calls_out:
                    message["tool_calls"] = tool_calls_out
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
        planned_tools = plan_tool_calls(
            tools=tools,
            choice=tool_choice,
            prior_tool_turns=prior_tool_turns,
            vocab=vocab,
            settings=cfg,
            id_prefix="call",
            seed=seed,
        )
        sampling = SamplingConfig(
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            eos_scale=eos_scale,
            think_scale=think_scale,
            seed=seed,
            planned_tool_calls=planned_tools,
            structured_output=None if planned_tools else structured,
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
            tool_idx = -1
            for ev in generate_stream(vocab, sampling):
                if ev.kind == EventKind.DONE:
                    done_ev = ev
                    yield chunk({}, finish_reason=ev.finish_reason)
                elif ev.kind == EventKind.TOOL_CALL_START:
                    tool_idx += 1
                    yield chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": tool_idx,
                                    "id": ev.call_id,
                                    "type": "function",
                                    "function": {"name": ev.tool_name, "arguments": ""},
                                }
                            ]
                        }
                    )
                elif ev.kind == EventKind.TOOL_CALL_DELTA:
                    yield chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": tool_idx,
                                    "function": {"arguments": ev.text},
                                }
                            ]
                        }
                    )
                    await pacer.pace()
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

        raw_tools = body.get("tools") if isinstance(body.get("tools"), list) else []
        tools = _parse_openai_tools(raw_tools)
        tool_choice = _parse_openai_tool_choice(body)
        prior_tool_turns = _count_responses_tool_turns(body.get("input"))
        text_cfg = body.get("text") if isinstance(body.get("text"), dict) else {}
        structured = _parse_openai_structured_output(text_cfg.get("format"))

        planned_tools = plan_tool_calls(
            tools=tools,
            choice=tool_choice,
            prior_tool_turns=prior_tool_turns,
            vocab=vocab,
            settings=cfg,
            id_prefix="call",
            seed=seed,
        )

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
            planned_tool_calls=planned_tools,
            structured_output=None if planned_tools else structured,
        )

        event_iter = _iter_responses_events(
            vocab=vocab,
            config=sampling,
            model=model,
            input_tokens=input_tokens,
            instructions=instructions,
            max_output_tokens=raw_max_out,
            reasoning_effort=effort,
            raw_tools=[t for t in raw_tools if isinstance(t, dict)],
            raw_tool_choice=body.get("tool_choice"),
            parallel_tool_calls=tool_choice.allow_parallel,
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
                    "response.function_call_arguments.delta",
                ):
                    await pacer.pace()

        return StreamingResponse(
            stream_responses(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/v1/embeddings")
    @router.post("/embeddings")
    async def create_embeddings(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        model = str(body.get("model") or EMBED_MODEL)
        raw_input = body.get("input")
        dimensions = parse_int(body.get("dimensions"), DEFAULT_EMBEDDING_DIM)
        encoding_format = str(body.get("encoding_format") or "float").strip().lower()
        seed = parse_optional_int(body.get("seed"))

        # Normalize OpenAI embedding input: str | list[str] | list[int] | list[list[int]]
        if isinstance(raw_input, str):
            items = [raw_input]
        elif isinstance(raw_input, list):
            if not raw_input:
                items = [""]
            elif all(isinstance(x, int) for x in raw_input):
                items = [" ".join(str(x) for x in raw_input)]
            else:
                items = [
                    " ".join(str(t) for t in x) if isinstance(x, list) else str(x)
                    for x in raw_input
                ]
        else:
            items = [extract_text(raw_input)]

        data = []
        total_tokens = 0
        for idx, text in enumerate(items):
            total_tokens += vocab.count_tokens(text)
            vec = generate_embedding(text, dimensions=dimensions, seed=seed)
            emb_val: Any = encode_embedding_base64(vec) if encoding_format == "base64" else vec
            data.append({"object": "embedding", "index": idx, "embedding": emb_val})

        return JSONResponse(
            {
                "object": "list",
                "data": data,
                "model": model,
                "usage": {
                    "prompt_tokens": total_tokens,
                    "total_tokens": total_tokens,
                },
            }
        )

    @router.post("/v1/images/generations")
    @router.post("/images/generations")
    async def create_image(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        model = str(body.get("model") or IMAGE_MODEL)
        prompt = str(body.get("prompt") or "")
        n = min(10, parse_int(body.get("n"), 1))
        width, height = parse_image_size(body.get("size"))
        alpha = str(body.get("background") or "").strip().lower() == "transparent"
        response_format = str(body.get("response_format") or "b64_json").strip().lower()
        seed = parse_optional_int(body.get("seed"))

        data = []
        for idx in range(n):
            img_seed = (seed + idx) if seed is not None else None
            png_bytes = generate_noise_png(width, height, alpha=alpha, seed=img_seed)
            b64 = base64.b64encode(png_bytes).decode("ascii")
            if response_format == "url":
                data.append({"url": f"data:image/png;base64,{b64}", "revised_prompt": prompt})
            else:
                data.append({"b64_json": b64, "revised_prompt": prompt})

        input_tokens = vocab.count_tokens(prompt)
        # Approximate image output token accounting (~1k tokens per generated image)
        output_tokens = n * 1024
        return JSONResponse(
            {
                "created": int(time.time()),
                "model": model,
                "size": f"{width}x{height}",
                "output_format": "png",
                "background": "transparent" if alpha else "opaque",
                "data": data,
                "usage": {
                    "input_tokens": input_tokens,
                    "input_tokens_details": {
                        "text_tokens": input_tokens,
                        "image_tokens": 0,
                    },
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
            }
        )

    return router
