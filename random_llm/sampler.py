"""Core random-token generation state machine.

Single source of truth for token sampling across all API endpoints and streaming modes:
- Only normal vocabulary tokens plus thinking (</think>) and EOS (<|endoftext|>) special tokens exist.
- If thinking is enabled, <think> is prefilled at start; </think> is allowed until sampled once.
- If thinking is disabled, no think-related token is ever emitted or eligible.
- EOS probability grows monotonically with generated steps so generation always terminates.
- Supports optional structured outputs and schema-valid random tool calls after the thinking phase.
"""

from __future__ import annotations

import codecs
import json
import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterator

from .schema_gen import generate_structured_text
from .vocab import Vocab

THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"
EOS_TOKEN = "<|endoftext|>"

# Relative multipliers applied to base think_scale (default 400 at medium):
# steep curve so low stays brief while high/xhigh/max go full thunder-thinking.
EFFORT_THINK_MULTIPLIER: dict[str, float] = {
    "minimal": 0.04,  # ~14 tok
    "low": 0.15,      # ~53 tok
    "medium": 1.0,    # ~356 tok
    "high": 5.0,      # ~1,780 tok (~33x low)
    "xhigh": 15.0,    # ~5,340 tok (~100x low)
    "max": 45.0,      # ~16,000 tok (~300x low)
}

_JSON_CHUNK_CHARS = 12


class EventKind(str, Enum):
    THINK_START = "think_start"          # Prefilled <think>
    THINK_TEXT = "think_text"            # Decoded chunk inside thinking block
    THINK_END = "think_end"              # Sampled </think> (at most once)
    TEXT = "text"                        # Decoded chunk in normal / structured answer block
    TOOL_CALL_START = "tool_call_start"  # Begin emitting a tool/function call
    TOOL_CALL_DELTA = "tool_call_delta"  # Streamed arguments JSON chunk
    TOOL_CALL_END = "tool_call_end"      # Completed tool/function call with parsed dict
    DONE = "done"                        # Terminated ("stop" | "length" | "tool_calls")


@dataclass(frozen=True)
class PlannedToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]

    @property
    def arguments_json(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False)


@dataclass(frozen=True)
class StructuredOutputSpec:
    mode: str  # "json_object" | "json_schema" | "enum"
    schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class GenerationEvent:
    kind: EventKind
    text: str = ""
    token_id: int | None = None
    call_id: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    finish_reason: str | None = None  # "stop" | "length" | "tool_calls" on DONE
    reasoning_tokens: int = 0
    answer_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.reasoning_tokens + self.answer_tokens


@dataclass(frozen=True)
class SamplingConfig:
    enable_thinking: bool = False
    max_tokens: int = 65536
    eos_scale: float = 220.0
    think_scale: float = 400.0
    seed: int | None = None
    planned_tool_calls: tuple[PlannedToolCall, ...] = ()
    structured_output: StructuredOutputSpec | None = None


def step_hazard(step: int, scale: float, base_prob: float) -> float:
    """Monotonically increasing per-step probability (Rayleigh hazard).

    At step=0 returns base_prob (= 1 / (V + 1), uniform with normal tokens).
    Cumulative hazard reaches 1.0 around step == scale (mean length ~ 0.89 * scale).
    """
    if scale <= 0:
        return 1.0
    return min(1.0, base_prob + (2.0 * step) / (scale * scale))


def _iter_text_chunks(text: str, chunk_size: int = _JSON_CHUNK_CHARS) -> Iterator[str]:
    if not text:
        return
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]


def generate_stream(vocab: Vocab, config: SamplingConfig) -> Iterator[GenerationEvent]:
    """Yield incremental generation events from the random-token state machine."""
    rng = random.Random(config.seed)
    tokens = vocab.tokens
    vocab_size = len(tokens)
    base_prob = 1.0 / (vocab_size + 1)

    in_thinking = config.enable_thinking
    max_tokens = max(1, config.max_tokens)
    think_steps = 0
    answer_steps = 0
    reasoning_tokens = 0
    answer_tokens = 0
    used_steps = 0

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def flush_decoder(kind: EventKind) -> GenerationEvent | None:
        tail = decoder.decode(b"", final=True)
        decoder.reset()
        return GenerationEvent(kind=kind, text=tail) if tail else None

    if in_thinking:
        yield GenerationEvent(kind=EventKind.THINK_START, text=THINK_START_TOKEN)

    # Phase 1: Thinking (if enabled)
    terminated_early: str | None = None
    while in_thinking and used_steps < max_tokens:
        p_end_think = step_hazard(think_steps, config.think_scale, base_prob)
        # Keep a gentle EOS safeguard during thinking so high/max efforts finish thinking first
        p_eos = step_hazard(think_steps, max(config.eos_scale, config.think_scale * 3.5), base_prob)
        total_special = p_eos + p_end_think
        if total_special > 1.0:
            p_eos /= total_special
            p_end_think /= total_special

        u = rng.random()
        if u < p_eos:
            flushed = flush_decoder(EventKind.THINK_TEXT)
            if flushed:
                yield flushed
            terminated_early = "stop"
            break

        used_steps += 1
        if u < p_eos + p_end_think:
            flushed = flush_decoder(EventKind.THINK_TEXT)
            if flushed:
                yield flushed
            reasoning_tokens += 1
            in_thinking = False
            yield GenerationEvent(kind=EventKind.THINK_END, text=THINK_END_TOKEN)
            break

        idx = rng.randrange(vocab_size)
        piece = decoder.decode(tokens[idx], final=False)
        think_steps += 1
        reasoning_tokens += 1
        if piece:
            yield GenerationEvent(kind=EventKind.THINK_TEXT, text=piece, token_id=idx)

    if terminated_early is not None:
        yield GenerationEvent(
            kind=EventKind.DONE,
            finish_reason=terminated_early,
            reasoning_tokens=reasoning_tokens,
            answer_tokens=0,
        )
        return

    if in_thinking:
        # Exhausted max_tokens while still inside thinking
        flushed = flush_decoder(EventKind.THINK_TEXT)
        if flushed:
            yield flushed
        yield GenerationEvent(
            kind=EventKind.DONE,
            finish_reason="length",
            reasoning_tokens=reasoning_tokens,
            answer_tokens=0,
        )
        return

    # Phase 2A: Tool calls (if planned for this turn)
    if config.planned_tool_calls:
        for call in config.planned_tool_calls:
            args_json = call.arguments_json
            yield GenerationEvent(
                kind=EventKind.TOOL_CALL_START,
                call_id=call.call_id,
                tool_name=call.name,
            )
            for piece in _iter_text_chunks(args_json):
                yield GenerationEvent(
                    kind=EventKind.TOOL_CALL_DELTA,
                    call_id=call.call_id,
                    tool_name=call.name,
                    text=piece,
                )
            answer_tokens += max(1, vocab.count_tokens(call.name) + vocab.count_tokens(args_json))
            yield GenerationEvent(
                kind=EventKind.TOOL_CALL_END,
                call_id=call.call_id,
                tool_name=call.name,
                text=args_json,
                arguments=call.arguments,
            )
        yield GenerationEvent(
            kind=EventKind.DONE,
            finish_reason="tool_calls",
            reasoning_tokens=reasoning_tokens,
            answer_tokens=answer_tokens,
        )
        return

    # Phase 2B: Structured output (JSON Schema / JSON Object / Enum)
    if config.structured_output is not None:
        structured_text = generate_structured_text(
            config.structured_output.mode,
            config.structured_output.schema,
            vocab,
            rng,
        )
        remaining = max_tokens - used_steps
        est_tokens = max(1, vocab.count_tokens(structured_text))
        finish_reason = "stop"
        if remaining <= 0:
            structured_text = ""
            finish_reason = "length"
            est_tokens = 0
        elif est_tokens > remaining:
            # Respect explicit tight max_tokens cap
            approx_chars = max(1, int(len(structured_text) * (remaining / est_tokens)))
            structured_text = structured_text[:approx_chars]
            est_tokens = remaining
            finish_reason = "length"

        for piece in _iter_text_chunks(structured_text):
            yield GenerationEvent(kind=EventKind.TEXT, text=piece)
        yield GenerationEvent(
            kind=EventKind.DONE,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
            answer_tokens=est_tokens,
        )
        return

    # Phase 2C: Free-form random BPE token sampling with growing EOS probability
    finish_reason = "length"
    while used_steps < max_tokens:
        p_eos = step_hazard(answer_steps, config.eos_scale, base_prob)
        if rng.random() < p_eos:
            flushed = flush_decoder(EventKind.TEXT)
            if flushed:
                yield flushed
            finish_reason = "stop"
            break

        idx = rng.randrange(vocab_size)
        piece = decoder.decode(tokens[idx], final=False)
        used_steps += 1
        answer_steps += 1
        answer_tokens += 1
        if piece:
            yield GenerationEvent(kind=EventKind.TEXT, text=piece, token_id=idx)
    else:
        flushed = flush_decoder(EventKind.TEXT)
        if flushed:
            yield flushed

    yield GenerationEvent(
        kind=EventKind.DONE,
        finish_reason=finish_reason,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
    )
