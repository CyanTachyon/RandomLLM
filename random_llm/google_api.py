"""Google Gemini API router (compatible with official google-genai SDK and Gemini REST)."""

from __future__ import annotations

import json
import math
import random
from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .common import (
    BUILTIN_MODEL_IDS,
    BUILTIN_MODEL_MAP,
    ServerSettings,
    TokenPacer,
    effective_tps,
    extract_text,
    new_id,
    parse_int,
    parse_optional_int,
    resolve_thinking,
    sse_data,
)
from .sampler import EventKind, GenerationEvent, SamplingConfig, generate_stream
from .vocab import Vocab


def _gemini_model_info(model_id: str, max_output_tokens: int) -> dict[str, Any]:
    return {
        "name": f"models/{model_id}",
        "displayName": model_id,
        "description": "Random Token LLM with uniform BPE sampling and 100% cache hit rate.",
        "version": "1.0",
        "inputTokenLimit": 1_048_576,
        "outputTokenLimit": max_output_tokens,
        "supportedGenerationMethods": [
            "generateContent",
            "streamGenerateContent",
            "countTokens",
        ],
        "thinking": True,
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
        include_thoughts = _include_thoughts(body)
        enable_thinking, think_scale, eos_scale, _ = resolve_thinking(body, cfg, seed)

        sampling = SamplingConfig(
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            eos_scale=eos_scale,
            think_scale=think_scale,
            seed=seed,
        )
        response_id = new_id("gem")

        if action == "generateContent":
            think_parts: list[str] = []
            text_parts: list[str] = []
            done_ev: GenerationEvent | None = None
            for ev in generate_stream(vocab, sampling):
                if ev.kind == EventKind.THINK_TEXT:
                    think_parts.append(ev.text)
                elif ev.kind == EventKind.TEXT:
                    text_parts.append(ev.text)
                elif ev.kind == EventKind.DONE:
                    done_ev = ev

            assert done_ev is not None
            parts: list[dict[str, Any]] = []
            if include_thoughts and think_parts:
                parts.append({"text": "".join(think_parts), "thought": True})
            if text_parts or not parts:
                parts.append({"text": "".join(text_parts)})

            finish_reason = "STOP" if done_ev.finish_reason == "stop" else "MAX_TOKENS"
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
                elif ev.kind == EventKind.DONE:
                    finish_reason = "STOP" if ev.finish_reason == "stop" else "MAX_TOKENS"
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
