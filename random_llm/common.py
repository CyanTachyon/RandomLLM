"""Shared protocol-agnostic primitives across OpenAI, Anthropic, and Google Gemini APIs."""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from .sampler import EFFORT_THINK_MULTIPLIER, PlannedToolCall, StructuredOutputSpec
from .schema_gen import generate_tool_arguments
from .vocab import Vocab

ThinkFormat = Literal["separate", "inline"]

DEFAULT_MODEL = "Random-V1"
FLASH_MODEL = "Random-V1-flash"
EMBED_MODEL = "Random-Embed-V1"
IMAGE_MODEL = "Random-Image-V1"
FLASH_TPS_MULTIPLIER = 5.0
MODEL_CREATED_UNIX = 1735689600
MODEL_CREATED_ISO = "2025-01-01T00:00:00Z"

BUILTIN_MODEL_IDS: tuple[str, ...] = (DEFAULT_MODEL, FLASH_MODEL, EMBED_MODEL, IMAGE_MODEL)
BUILTIN_MODELS: tuple[dict[str, Any], ...] = tuple(
    {
        "id": model_id,
        "object": "model",
        "created": MODEL_CREATED_UNIX,
        "owned_by": "random-token-llm",
    }
    for model_id in BUILTIN_MODEL_IDS
)
BUILTIN_MODEL_MAP: dict[str, dict[str, Any]] = {m["id"]: m for m in BUILTIN_MODELS}

_OFF_EFFORTS = frozenset({"none", "off", "disabled", "false"})
_UNSPECIFIED_EFFORTS = frozenset({"", "unspecified", "thinking_level_unspecified", "auto"})
_TEXT_CONTAINER_KEYS = (
    "text",
    "content",
    "input",
    "instructions",
    "system",
    "systemInstruction",
    "system_instruction",
    "messages",
    "contents",
    "parts",
    "summary",
    "thinking",
    "criteria",
    "questions",
    "output",
    "arguments",
)


@dataclass(frozen=True)
class ServerSettings:
    vocab_spec: str = "o200k_harmony"
    default_eos_scale: float = 220.0
    default_think_scale: float = 400.0
    default_max_tokens: int = 65536
    tps: float = 60.0
    think_format: ThinkFormat = "separate"
    tool_call_base_prob: float = 0.85
    tool_call_decay: float = 0.55


@dataclass(frozen=True)
class ToolDef:
    name: str
    schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolChoiceSpec:
    mode: Literal["auto", "none", "required"] = "auto"
    allowed_names: tuple[str, ...] = ()
    allow_parallel: bool = True


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def parse_optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_int(value: Any, default: int) -> int:
    parsed = parse_optional_int(value)
    return max(1, parsed) if parsed is not None else default


def effective_tps(model: str, base_tps: float) -> float:
    if base_tps <= 0:
        return 0.0
    if model.lower() == FLASH_MODEL.lower():
        return base_tps * FLASH_TPS_MULTIPLIER
    return base_tps


class TokenPacer:
    """Drift-free streaming rate limiter shared across OpenAI, Anthropic, and Gemini SSE streams."""

    def __init__(self, tps: float) -> None:
        self._interval = (1.0 / tps) if tps > 0 else 0.0
        self._start = time.monotonic()
        self._emitted = 0

    async def pace(self) -> None:
        if self._interval <= 0:
            return
        self._emitted += 1
        wait = (self._start + self._emitted * self._interval) - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)


def extract_text(value: Any) -> str:
    """Recursively extract plain text from OpenAI, Anthropic, or Gemini request payloads."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := extract_text(item)))
    if isinstance(value, dict):
        parts = []
        for key in _TEXT_CONTAINER_KEYS:
            if key in value and value[key] is not None:
                if extracted := extract_text(value[key]):
                    parts.append(extracted)
        return "\n".join(parts)
    return ""


def tool_call_probability(prior_tool_turns: int, base_prob: float = 0.85, decay: float = 0.55) -> float:
    """Decaying probability of invoking tools on turn `prior_tool_turns` (0-indexed).

    Encourages multi-turn agent tool loops (~1.5–2 turns on average) while guaranteeing termination.
    """
    r = max(0, prior_tool_turns)
    return max(0.0, min(1.0, base_prob * (decay ** r)))


def plan_tool_calls(
    *,
    tools: list[ToolDef],
    choice: ToolChoiceSpec,
    prior_tool_turns: int,
    vocab: Vocab,
    settings: ServerSettings,
    id_prefix: str = "call",
    seed: int | None = None,
) -> tuple[PlannedToolCall, ...]:
    """Decide whether to emit tool calls this turn and generate schema-valid random JSON arguments."""
    if not tools or choice.mode == "none":
        return ()

    candidates = (
        [t for t in tools if t.name in choice.allowed_names]
        if choice.allowed_names
        else list(tools)
    )
    if not candidates:
        return ()

    rng = random.Random(f"tool:{seed}:{prior_tool_turns}") if seed is not None else random.Random()
    if choice.mode == "auto":
        prob = tool_call_probability(
            prior_tool_turns,
            base_prob=settings.tool_call_base_prob,
            decay=settings.tool_call_decay,
        )
        if rng.random() >= prob:
            return ()

    # Choose 1 tool most of the time; occasionally emit 2–3 parallel calls when allowed
    call_count = 1
    if choice.allow_parallel and len(candidates) > 1 and rng.random() < 0.25:
        call_count = min(len(candidates), rng.randint(2, 3))

    chosen_tools = [rng.choice(candidates) for _ in range(call_count)]
    planned: list[PlannedToolCall] = []
    for tool in chosen_tools:
        args = generate_tool_arguments(tool.schema, vocab, rng)
        planned.append(
            PlannedToolCall(
                call_id=new_id(id_prefix),
                name=tool.name,
                arguments=args,
            )
        )
    return tuple(planned)


def _resolve_thinking_signals(body: dict[str, Any]) -> tuple[bool | None, str | None, int | None]:
    """Normalize thinking flags, effort tier, and token budget across all three vendor schemas."""
    explicit: bool | None = None
    effort: str | None = None
    budget: int | None = None

    # 1. Boolean / structured thinking flags (OpenAI extensions + Anthropic)
    chat_kwargs = body.get("chat_template_kwargs")
    thinking_val = body.get("thinking")
    if isinstance(body.get("enable_thinking"), bool):
        explicit = body["enable_thinking"]
    elif isinstance(chat_kwargs, dict) and isinstance(chat_kwargs.get("enable_thinking"), bool):
        explicit = chat_kwargs["enable_thinking"]
    elif isinstance(thinking_val, bool):
        explicit = thinking_val
    elif isinstance(thinking_val, dict):
        t_type = str(thinking_val.get("type", "")).strip().lower()
        if t_type == "enabled":
            explicit = True
        elif t_type == "disabled":
            explicit = False
        raw_budget = parse_optional_int(thinking_val.get("budget_tokens"))
        if raw_budget is not None and raw_budget > 0:
            budget = raw_budget

    # 2. Gemini generationConfig.thinkingConfig
    gen_cfg = body.get("generationConfig") or body.get("generation_config") or {}
    if isinstance(gen_cfg, dict):
        t_cfg = gen_cfg.get("thinkingConfig") or gen_cfg.get("thinking_config")
        if isinstance(t_cfg, dict):
            raw_g_budget = parse_optional_int(
                t_cfg.get("thinkingBudget") if "thinkingBudget" in t_cfg else t_cfg.get("thinking_budget")
            )
            if raw_g_budget is not None:
                if raw_g_budget == 0 and explicit is None:
                    explicit = False
                elif raw_g_budget > 0:
                    if explicit is None:
                        explicit = True
                    budget = raw_g_budget

            raw_level = t_cfg.get("thinkingLevel") or t_cfg.get("thinking_level")
            if isinstance(raw_level, str):
                norm_level = raw_level.strip().lower()
                if norm_level not in _UNSPECIFIED_EFFORTS:
                    effort = norm_level

    # 3. Effort strings (OpenAI Chat, OpenAI Responses, Anthropic output_config)
    raw_effort = body.get("reasoning_effort")
    if raw_effort is None and isinstance(body.get("reasoning"), dict):
        raw_effort = body["reasoning"].get("effort")
    if raw_effort is None and isinstance(body.get("output_config"), dict):
        raw_effort = body["output_config"].get("effort")
    if isinstance(raw_effort, str):
        norm_effort = raw_effort.strip().lower()
        if norm_effort not in _UNSPECIFIED_EFFORTS:
            effort = norm_effort

    if effort is not None and explicit is None:
        explicit = effort not in _OFF_EFFORTS

    return explicit, effort, budget


def resolve_thinking(
    body: dict[str, Any],
    settings: ServerSettings,
    seed: int | None = None,
) -> tuple[bool, float, float, str | None]:
    """Resolve (enable_thinking, think_scale, eos_scale, effort_label).

    - Explicit thinking flag, effort tier, or positive budget is always respected.
    - When omitted (or adaptive without effort), flips a fair 1/2 coin.
    - Higher effort scales up think_scale, lowering per-step </think> probability.
    """
    explicit, effort, budget = _resolve_thinking_signals(body)

    if explicit is None:
        coin_rng = random.Random(f"think:{seed}") if seed is not None else random
        enable_thinking = coin_rng.random() < 0.5
    else:
        enable_thinking = explicit

    if effort in EFFORT_THINK_MULTIPLIER:
        think_scale = settings.default_think_scale * EFFORT_THINK_MULTIPLIER[effort]
    elif budget is not None:
        think_scale = max(1.0, budget / 0.89)
    else:
        think_scale = settings.default_think_scale

    if enable_thinking and (effort is None or effort not in EFFORT_THINK_MULTIPLIER):
        effort = "medium"

    return enable_thinking, think_scale, settings.default_eos_scale, effort if enable_thinking else None


def sse_data(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def sse_event(event_type: str, payload: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
