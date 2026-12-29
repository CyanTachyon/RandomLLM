"""Google Gemini API router (compatible with official google-genai SDK and Gemini REST)."""

from __future__ import annotations

import base64
import json
import math
import random
from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .common import (
    BUILTIN_MODEL_IDS,
    BUILTIN_MODEL_MAP,
    EMBED_MODEL,
    IMAGE_MODEL,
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
    sse_data,
)
from .media_gen import (
    DEFAULT_EMBEDDING_DIM,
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


def _gemini_model_info(model_id: str, max_output_tokens: int) -> dict[str, Any]:
    if model_id.lower() == EMBED_MODEL.lower():
        methods = ["embedContent", "batchEmbedContents", "countTokens"]
        thinking = False
    elif model_id.lower() == IMAGE_MODEL.lower():
        methods = ["generateContent", "streamGenerateContent", "predict", "countTokens"]
        thinking = False
    else:
        methods = ["generateContent", "streamGenerateContent", "countTokens"]
        thinking = True
    return {
        "name": f"models/{model_id}",
        "displayName": model_id,
        "description": "RandomLLM zero-parameter maximum-entropy model with 100% cache hit rate.",
        "version": "1.0",
        "inputTokenLimit": 1_048_576,
        "outputTokenLimit": max_output_tokens,
        "supportedGenerationMethods": methods,
        "thinking": thinking,
    }


def _gemini_usage(prompt_tokens: int, done: GenerationEvent) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "promptTokenCount": prompt_tokens,
        "cachedContentTokenCount": prompt_tokens,
        "candidatesTokenCount": done.answer_tokens,
        "totalTokenCount": prompt_tokens + done.total_tokens,
    }
    if done.reasoning_tokens > 0:
        usage["thoughtsTokenCount"] = done.reasoning_tokens
    return usage


def _count_gemini_input(body: dict[str, Any], vocab: Vocab) -> int:
    text = "\n".join(
        part
        for part in (
            extract_text(body.get("systemInstruction") or body.get("system_instruction")),
            extract_text(body.get("contents")),
        )
        if part
    )
    return vocab.count_tokens(text)


def _include_thoughts(body: dict[str, Any]) -> bool:
    gen_cfg = body.get("generationConfig") or body.get("generation_config") or {}
    if isinstance(gen_cfg, dict):
        t_cfg = gen_cfg.get("thinkingConfig") or gen_cfg.get("thinking_config")
        if isinstance(t_cfg, dict):
            if "includeThoughts" in t_cfg and isinstance(t_cfg["includeThoughts"], bool):
                return t_cfg["includeThoughts"]
            if "include_thoughts" in t_cfg and isinstance(t_cfg["include_thoughts"], bool):
                return t_cfg["include_thoughts"]
    return True


def _parse_gemini_tools(raw_tools: Any) -> list[ToolDef]:
    if not isinstance(raw_tools, list):
        return []
    result: list[ToolDef] = []
    for entry in raw_tools:
        if not isinstance(entry, dict):
            continue
        decls = entry.get("functionDeclarations") or entry.get("function_declarations") or []
        if not isinstance(decls, list):
            continue
        for decl in decls:
            if not isinstance(decl, dict):
                continue
            name = decl.get("name")
            if isinstance(name, str) and name:
                schema = (
                    decl.get("parametersJsonSchema")
                    or decl.get("parameters_json_schema")
                    or decl.get("parameters")
                )
                result.append(ToolDef(name=name, schema=schema if isinstance(schema, dict) else None))
    return result


def _parse_gemini_tool_choice(body: dict[str, Any]) -> ToolChoiceSpec:
    tool_cfg = body.get("toolConfig") or body.get("tool_config")
    if not isinstance(tool_cfg, dict):
        return ToolChoiceSpec(mode="auto", allow_parallel=True)
    fc_cfg = tool_cfg.get("functionCallingConfig") or tool_cfg.get("function_calling_config")
    if not isinstance(fc_cfg, dict):
        return ToolChoiceSpec(mode="auto", allow_parallel=True)

    raw_mode = str(fc_cfg.get("mode") or "AUTO").strip().upper()
    allowed_raw = fc_cfg.get("allowedFunctionNames") or fc_cfg.get("allowed_function_names") or []
    allowed = tuple(str(n) for n in allowed_raw if isinstance(n, str) and n)

    if raw_mode == "NONE":
        return ToolChoiceSpec(mode="none", allowed_names=allowed, allow_parallel=True)
    if raw_mode in ("ANY", "VALIDATED"):
        return ToolChoiceSpec(mode="required", allowed_names=allowed, allow_parallel=True)
    return ToolChoiceSpec(mode="auto", allowed_names=allowed, allow_parallel=True)


def _count_gemini_tool_turns(contents: Any) -> int:
    if not isinstance(contents, list):
        return 0
    call_turns = 0
    resp_turns = 0
    for content in contents:
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        if any(isinstance(p, dict) and ("functionCall" in p or "function_call" in p) for p in parts):
            call_turns += 1
        if any(isinstance(p, dict) and ("functionResponse" in p or "function_response" in p) for p in parts):
            resp_turns += 1
    return max(call_turns, resp_turns)


def _parse_gemini_structured_output(gen_cfg: dict[str, Any]) -> StructuredOutputSpec | None:
    mime = str(
        gen_cfg.get("responseMimeType") or gen_cfg.get("response_mime_type") or ""
    ).strip().lower()
    schema = (
        gen_cfg.get("responseJsonSchema")
        or gen_cfg.get("response_json_schema")
        or gen_cfg.get("responseSchema")
        or gen_cfg.get("response_schema")
    )
    schema_dict = schema if isinstance(schema, dict) else None
    if mime == "text/x.enum":
        return StructuredOutputSpec(mode="enum", schema=schema_dict)
    if mime == "application/json":
        return StructuredOutputSpec(
            mode="json_schema" if schema_dict else "json_object",
            schema=schema_dict,
        )
    if schema_dict is not None:
        return StructuredOutputSpec(mode="json_schema", schema=schema_dict)
    return None


def _wants_image_output(model_id: str, gen_cfg: dict[str, Any]) -> tuple[bool, bool]:
    """Return (wants_image, wants_text) from Gemini responseModalities or model name."""
    raw_mods = gen_cfg.get("responseModalities") or gen_cfg.get("response_modalities")
    if isinstance(raw_mods, list) and raw_mods:
        mods = {str(m).strip().upper() for m in raw_mods}
        return ("IMAGE" in mods, "TEXT" in mods)
    if model_id.lower() == IMAGE_MODEL.lower():
        return (True, False)
    return (False, True)


def _gemini_image_size(gen_cfg: dict[str, Any]) -> tuple[int, int]:
    img_cfg = gen_cfg.get("imageConfig") or gen_cfg.get("image_config")
    aspect = (
        img_cfg.get("aspectRatio") or img_cfg.get("aspect_ratio")
        if isinstance(img_cfg, dict)
        else None
    )
    return parse_image_size(aspect_ratio=aspect)


def _gemini_function_call_part(ev: GenerationEvent, with_thought_sig: bool) -> dict[str, Any]:
    part: dict[str, Any] = {
        "functionCall": {
            "id": ev.call_id,
            "name": ev.tool_name,
            "args": ev.arguments if isinstance(ev.arguments, dict) else {},
        }
    }
    if with_thought_sig and ev.call_id:
        part["thoughtSignature"] = base64.b64encode(ev.call_id.encode("utf-8")).decode("ascii")
    return part


def _gemini_chunk(
    *,
    response_id: str,
    model_id: str,
    parts: list[dict[str, Any]],
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    candidate: dict[str, Any] = {
        "index": 0,
        "content": {"role": "model", "parts": parts},
    }
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    payload: dict[str, Any] = {
        "responseId": response_id,
        "modelVersion": model_id,
        "candidates": [candidate],
    }
    if usage is not None:
        payload["usageMetadata"] = usage
    return payload


def _normalize_model_id(raw_model: str) -> str:
    return raw_model[len("models/") :] if raw_model.startswith("models/") else raw_model


def _sample_simplex(rng: random.Random, k: int) -> list[float]:
    """Sample a uniform Dirichlet(1, ..., 1) distribution over k outcomes."""
    weights = [-math.log(max(1e-12, 1.0 - rng.random())) for _ in range(k)]
    total = sum(weights)
    return [w / total for w in weights]


def _evaluate_decision_question(question: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    q_type = str(question.get("type", "")).strip().lower()
    if q_type == "noul":
        p_yes = rng.random()
        return {
            "type": "noul",
            "noul": p_yes,
            "confidence": max(p_yes, 1.0 - p_yes),
        }

    if q_type == "choice":
        criteria = question.get("criteria")
        if not isinstance(criteria, dict) or len(criteria) < 2:
            raise ValueError("ChoiceQuestion requires 'criteria' dict with at least 2 options.")
        option_ids = list(criteria.keys())
        probs = _sample_simplex(rng, len(option_ids))
        prob_map = dict(zip(option_ids, probs))
        winner = max(prob_map, key=prob_map.__getitem__)
        return {
            "type": "choice",
            "choice": winner,
            "probabilities": prob_map,
            "confidence": prob_map[winner],
        }

    if q_type == "score":
        criteria = question.get("criteria")
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise ValueError("ScoreQuestion requires 'criteria' list with at least 2 levels.")
        probs = _sample_simplex(rng, len(criteria))
        prob_map = {str(i): p for i, p in enumerate(probs)}
        legend = {str(i): str(desc) for i, desc in enumerate(criteria)}
        expected_score = sum(i * p for i, p in enumerate(probs))
        return {
            "type": "score",
            "score": expected_score,
            "probabilities": prob_map,
            "legend": legend,
            "confidence": max(probs),
        }

    raise ValueError(f"Unsupported question type: {q_type!r}. Expected 'noul', 'choice', or 'score'.")


def build_google_router(cfg: ServerSettings, vocab: Vocab) -> APIRouter:
    router = APIRouter()

    @router.get("/v1beta/models")
    async def list_gemini_models() -> dict[str, Any]:
        return {
            "models": [
                _gemini_model_info(mid, cfg.default_max_tokens) for mid in BUILTIN_MODEL_IDS
            ]
        }

    @router.get("/v1beta/models/{model_id:path}")
    async def get_gemini_model(model_id: str) -> Any:
        clean_id = _normalize_model_id(model_id)
        if clean_id not in BUILTIN_MODEL_MAP:
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "code": 404,
                        "message": f"models/{clean_id} is not found.",
                        "status": "NOT_FOUND",
                    }
                },
            )
        return _gemini_model_info(clean_id, cfg.default_max_tokens)

    @router.post("/v1beta/models/{model_and_action:path}")
    @router.post("/v1/models/{model_and_action:path}")
    async def gemini_model_action(model_and_action: str, request: Request) -> Any:
        if ":" not in model_and_action:
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "code": 404,
                        "message": f"Unsupported endpoint: {model_and_action}",
                        "status": "NOT_FOUND",
                    }
                },
            )

        raw_model, action = model_and_action.rsplit(":", 1)
        model_id = _normalize_model_id(raw_model)
        body: dict[str, Any] = await request.json()
        prompt_tokens = _count_gemini_input(body, vocab)

        if action == "countTokens":
            return JSONResponse(
                {
                    "totalTokens": prompt_tokens,
                    "cachedContentTokenCount": prompt_tokens,
                }
            )

        if action == "embedContent":
            text = extract_text(body.get("content") or body.get("contents"))
            dim = parse_int(
                body.get("outputDimensionality") or body.get("output_dimensionality"),
                DEFAULT_EMBEDDING_DIM,
            )
            seed = parse_optional_int(body.get("seed"))
            return JSONResponse({"embedding": {"values": generate_embedding(text, dimensions=dim, seed=seed)}})

        if action == "batchEmbedContents":
            reqs = body.get("requests")
            if not isinstance(reqs, list):
                reqs = []
            embeddings = []
            for req in reqs:
                if not isinstance(req, dict):
                    continue
                text = extract_text(req.get("content") or req.get("contents"))
                dim = parse_int(
                    req.get("outputDimensionality") or req.get("output_dimensionality"),
                    DEFAULT_EMBEDDING_DIM,
                )
                seed = parse_optional_int(req.get("seed") if "seed" in req else body.get("seed"))
                embeddings.append({"values": generate_embedding(text, dimensions=dim, seed=seed)})
            return JSONResponse({"embeddings": embeddings})

        if action == "predict":
            params = body.get("parameters") if isinstance(body.get("parameters"), dict) else {}
            n = min(10, parse_int(params.get("sampleCount") or params.get("sample_count"), 1))
            width, height = parse_image_size(
                aspect_ratio=params.get("aspectRatio") or params.get("aspect_ratio")
            )
            seed = parse_optional_int(params.get("seed") if "seed" in params else body.get("seed"))
            preds = []
            for idx in range(n):
                img_seed = (seed + idx) if seed is not None else None
                b64 = base64.b64encode(generate_noise_png(width, height, seed=img_seed)).decode("ascii")
                preds.append({"bytesBase64Encoded": b64, "mimeType": "image/png"})
            return JSONResponse({"predictions": preds})

        if action not in ("generateContent", "streamGenerateContent"):
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "code": 404,
                        "message": f"Unsupported action: {action}",
                        "status": "NOT_FOUND",
                    }
                },
            )

        gen_cfg = body.get("generationConfig") or body.get("generation_config") or {}
        if not isinstance(gen_cfg, dict):
            gen_cfg = {}
        max_tokens = parse_int(
            gen_cfg.get("maxOutputTokens") or gen_cfg.get("max_output_tokens"),
            cfg.default_max_tokens,
        )
        seed = parse_optional_int(
            gen_cfg.get("seed") if "seed" in gen_cfg else body.get("seed")
        )
        response_id = new_id("gem")

        wants_image, wants_text = _wants_image_output(model_id, gen_cfg)
        if wants_image:
            width, height = _gemini_image_size(gen_cfg)
            png_bytes = generate_noise_png(width, height, seed=seed)
            img_part = {
                "inlineData": {
                    "mimeType": "image/png",
                    "data": base64.b64encode(png_bytes).decode("ascii"),
                }
            }
            parts: list[dict[str, Any]] = []
            text_tokens = 0
            if wants_text:
                text_sampling = SamplingConfig(
                    enable_thinking=False,
                    max_tokens=min(max_tokens, 256),
                    eos_scale=40.0,
                    seed=seed,
                )
                text_buf: list[str] = []
                for ev in generate_stream(vocab, text_sampling):
                    if ev.kind == EventKind.TEXT:
                        text_buf.append(ev.text)
                    elif ev.kind == EventKind.DONE:
                        text_tokens = ev.answer_tokens
                if text_buf:
                    parts.append({"text": "".join(text_buf)})
            parts.append(img_part)

            done_ev = GenerationEvent(kind=EventKind.DONE, finish_reason="stop", answer_tokens=text_tokens + 1024)
            chunk = _gemini_chunk(
                response_id=response_id,
                model_id=model_id,
                parts=parts,
                finish_reason="STOP",
                usage=_gemini_usage(prompt_tokens, done_ev),
            )
            if action == "generateContent":
                return JSONResponse(chunk)
            if request.query_params.get("alt") == "sse":
                return StreamingResponse(
                    iter([sse_data(chunk)]),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            return StreamingResponse(
                iter([json.dumps([chunk], ensure_ascii=False)]),
                media_type="application/json",
            )

        include_thoughts = _include_thoughts(body)
        enable_thinking, think_scale, eos_scale, _ = resolve_thinking(body, cfg, seed)

        tools = _parse_gemini_tools(body.get("tools"))
        tool_choice = _parse_gemini_tool_choice(body)
        prior_tool_turns = _count_gemini_tool_turns(body.get("contents"))
        structured = _parse_gemini_structured_output(gen_cfg)
        planned_tools = plan_tool_calls(
            tools=tools,
            choice=tool_choice,
            prior_tool_turns=prior_tool_turns,
            vocab=vocab,
            settings=cfg,
            id_prefix="fc",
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

        if action == "generateContent":
            think_parts: list[str] = []
            text_parts: list[str] = []
            fc_parts: list[dict[str, Any]] = []
            done_ev: GenerationEvent | None = None
            for ev in generate_stream(vocab, sampling):
                if ev.kind == EventKind.THINK_TEXT:
                    think_parts.append(ev.text)
                elif ev.kind == EventKind.TEXT:
                    text_parts.append(ev.text)
                elif ev.kind == EventKind.TOOL_CALL_END:
                    fc_parts.append(_gemini_function_call_part(ev, enable_thinking))
                elif ev.kind == EventKind.DONE:
                    done_ev = ev

            assert done_ev is not None
            parts: list[dict[str, Any]] = []
            if include_thoughts and think_parts:
                parts.append({"text": "".join(think_parts), "thought": True})
            parts.extend(fc_parts)
            if text_parts or not parts:
                parts.append({"text": "".join(text_parts)})

            finish_reason = "STOP" if done_ev.finish_reason in ("stop", "tool_calls") else "MAX_TOKENS"
            return JSONResponse(
                _gemini_chunk(
                    response_id=response_id,
                    model_id=model_id,
                    parts=parts,
                    finish_reason=finish_reason,
                    usage=_gemini_usage(prompt_tokens, done_ev),
                )
            )

        # streamGenerateContent
        use_sse = request.query_params.get("alt") == "sse"
        pacer = TokenPacer(effective_tps(model_id, cfg.tps))

        async def iter_chunks() -> AsyncIterator[dict[str, Any]]:
            for ev in generate_stream(vocab, sampling):
                if ev.kind == EventKind.THINK_TEXT:
                    if include_thoughts:
                        yield _gemini_chunk(
                            response_id=response_id,
                            model_id=model_id,
                            parts=[{"text": ev.text, "thought": True}],
                        )
                    await pacer.pace()
                elif ev.kind == EventKind.TEXT:
                    yield _gemini_chunk(
                        response_id=response_id,
                        model_id=model_id,
                        parts=[{"text": ev.text}],
                    )
                    await pacer.pace()
                elif ev.kind == EventKind.TOOL_CALL_END:
                    yield _gemini_chunk(
                        response_id=response_id,
                        model_id=model_id,
                        parts=[_gemini_function_call_part(ev, enable_thinking)],
                    )
                    await pacer.pace()
                elif ev.kind == EventKind.DONE:
                    finish_reason = "STOP" if ev.finish_reason in ("stop", "tool_calls") else "MAX_TOKENS"
                    yield _gemini_chunk(
                        response_id=response_id,
                        model_id=model_id,
                        parts=[],
                        finish_reason=finish_reason,
                        usage=_gemini_usage(prompt_tokens, ev),
                    )

        if use_sse:

            async def sse_stream() -> AsyncIterator[str]:
                async for chunk in iter_chunks():
                    yield sse_data(chunk)

            return StreamingResponse(
                sse_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        async def json_array_stream() -> AsyncIterator[str]:
            yield "["
            first = True
            async for chunk in iter_chunks():
                if not first:
                    yield ","
                first = False
                yield json.dumps(chunk, ensure_ascii=False)
            yield "]"

        return StreamingResponse(json_array_stream(), media_type="application/json")

    @router.post("/v1beta/decisions")
    @router.post("/v1/decisions")
    @router.post("/decisions")
    async def create_decision(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        questions = body.get("questions")
        if not isinstance(questions, dict) or not questions:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": 400,
                        "message": "'questions' must be a non-empty object mapping question IDs to questions.",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )

        seed = parse_optional_int(body.get("seed"))
        rng = random.Random(seed)
        answers: dict[str, Any] = {}
        try:
            for qid, question in questions.items():
                if not isinstance(question, dict):
                    raise ValueError(f"Question {qid!r} must be an object.")
                answers[str(qid)] = _evaluate_decision_question(question, rng)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": 400,
                        "message": str(exc),
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )

        criteria_parts = [
            f"{k}: {v}"
            for q in questions.values()
            if isinstance(q.get("criteria"), dict)
            for k, v in q["criteria"].items()
        ]
        input_tokens = vocab.count_tokens(
            "\n".join(
                part
                for part in (
                    extract_text(body.get("input")),
                    extract_text(questions),
                    *criteria_parts,
                )
                if part
            )
        )
        return JSONResponse(
            {
                "answers": answers,
                "usage": {
                    "total_input_tokens": input_tokens,
                    "total_cached_tokens": input_tokens,
                    "total_output_tokens": 0,
                    "total_thought_tokens": 0,
                    "total_tokens": input_tokens,
                },
            }
        )

    return router
