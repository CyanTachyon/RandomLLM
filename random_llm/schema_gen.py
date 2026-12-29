"""Random JSON instance generator conforming to JSON Schema (OpenAI, Anthropic, and Gemini dialects)."""

from __future__ import annotations

import codecs
import json
import math
import random
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from .vocab import Vocab

_MAX_DEPTH = 6
_IDENT_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{1,15}")


def _random_vocab_text(vocab: Vocab, rng: random.Random, min_tokens: int = 1, max_tokens: int = 6) -> str:
    """Sample a short random text string from the real BPE vocabulary."""
    n = rng.randint(min_tokens, max(min_tokens, max_tokens))
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    parts = [dec.decode(vocab.tokens[rng.randrange(vocab.size)], final=False) for _ in range(n)]
    parts.append(dec.decode(b"", final=True))
    text = "".join(parts).strip()
    return text or "random"


def _random_key_name(vocab: Vocab, rng: random.Random, fallback_idx: int) -> str:
    """Sample a clean JSON object key name derived from vocabulary tokens."""
    for _ in range(8):
        raw = _random_vocab_text(vocab, rng, 1, 2)
        if m := _IDENT_RE.search(raw):
            return m.group(0).lower()
    return f"field_{fallback_idx}"


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    """Resolve internal JSON Pointer references like '#/$defs/User' or '#/definitions/Item'."""
    if not ref.startswith("#/"):
        return {}
    node: Any = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return {}
    return node if isinstance(node, dict) else {}


def _merge_all_of(schemas: list[Any], root: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    for sub in schemas:
        if not isinstance(sub, dict):
            continue
        if "$ref" in sub:
            sub = _resolve_ref(str(sub["$ref"]), root)
        for k, v in sub.items():
            if k == "properties" and isinstance(v, dict):
                props.update(v)
            elif k == "required" and isinstance(v, list):
                for r in v:
                    if r not in required:
                        required.append(r)
            elif k != "allOf":
                merged[k] = v
    if props:
        merged["properties"] = props
    if required:
        merged["required"] = required
    return merged


def _normalize_schema(schema: Any, root: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    cur = schema
    for _ in range(8):
        if "$ref" in cur:
            target = _resolve_ref(str(cur["$ref"]), root)
            cur = {**target, **{k: v for k, v in cur.items() if k != "$ref"}}
            continue
        if "allOf" in cur and isinstance(cur["allOf"], list):
            base = _merge_all_of(cur["allOf"], root)
            cur = {**base, **{k: v for k, v in cur.items() if k != "allOf"}}
            continue
        for comb in ("anyOf", "oneOf"):
            if comb in cur and isinstance(cur[comb], list) and cur[comb]:
                options = [o for o in cur[comb] if isinstance(o, dict)]
                if options:
                    # Slightly prefer non-null branches so values stay interesting
                    non_null = [o for o in options if str(o.get("type", "")).lower() != "null"]
                    chosen = rng.choice(non_null if (non_null and rng.random() < 0.85) else options)
                    cur = {**{k: v for k, v in cur.items() if k != comb}, **chosen}
                    break
        else:
            break
    return cur


def _infer_type(schema: dict[str, Any], rng: random.Random) -> str:
    raw_type = schema.get("type")
    if isinstance(raw_type, list) and raw_type:
        lowered = [str(t).lower() for t in raw_type]
        non_null = [t for t in lowered if t != "null"]
        return rng.choice(non_null if (non_null and rng.random() < 0.85) else lowered)
    if isinstance(raw_type, str) and raw_type.strip():
        t = raw_type.strip().lower()
        # Handle Gemini's nullable: true
        if schema.get("nullable") is True and rng.random() < 0.15:
            return "null"
        return t
    if "properties" in schema or "additionalProperties" in schema:
        return "object"
    if "items" in schema or "prefixItems" in schema:
        return "array"
    return rng.choice(("string", "integer", "number", "boolean"))


def _generate_string(schema: dict[str, Any], vocab: Vocab, rng: random.Random) -> str:
    fmt = str(schema.get("format") or "").lower()
    if fmt == "uuid":
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))
    if fmt == "email":
        user = _random_key_name(vocab, rng, 1)
        dom = _random_key_name(vocab, rng, 2)
        return f"{user}@{dom}.example.com"
    if fmt in ("uri", "url"):
        slug = _random_key_name(vocab, rng, 1)
        return f"https://random-llm.example.com/{slug}"
    if fmt == "date":
        dt = datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=rng.randint(0, 3650))
        return dt.strftime("%Y-%m-%d")
    if fmt == "date-time":
        dt = datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=rng.randint(0, 315_360_000))
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if fmt == "ipv4":
        return ".".join(str(rng.randint(1, 254)) for _ in range(4))

    min_len = int(schema.get("minLength", 0) or 0)
    max_len = schema.get("maxLength")
    max_len_int = int(max_len) if isinstance(max_len, (int, float)) else None

    text = _random_vocab_text(vocab, rng, min_tokens=1, max_tokens=5)
    while len(text) < min_len:
        text += " " + _random_vocab_text(vocab, rng, min_tokens=1, max_tokens=3)
    if max_len_int is not None and len(text) > max_len_int:
        text = text[:max_len_int]
        if len(text) < min_len:
            text = text.ljust(min_len, "a")
    return text


def _generate_number(schema: dict[str, Any], rng: random.Random, is_int: bool) -> int | float:
    lo = schema.get("minimum")
    hi = schema.get("maximum")
    ex_lo = schema.get("exclusiveMinimum")
    ex_hi = schema.get("exclusiveMaximum")

    if is_int:
        low = int(math.ceil(lo)) if isinstance(lo, (int, float)) else -100
        if isinstance(ex_lo, (int, float)):
            low = max(low, int(math.floor(ex_lo)) + 1)
        high = int(math.floor(hi)) if isinstance(hi, (int, float)) else max(low + 100, 100)
        if isinstance(ex_hi, (int, float)):
            high = min(high, int(math.ceil(ex_hi)) - 1)
        if high < low:
            high = low
        mult = schema.get("multipleOf")
        if isinstance(mult, (int, float)) and mult > 0:
            step = max(1, int(mult))
            start = math.ceil(low / step) * step
            end = math.floor(high / step) * step
            if start <= end:
                return rng.randrange(start, end + 1, step)
        return rng.randint(low, high)

    low_f = float(lo) if isinstance(lo, (int, float)) else 0.0
    if isinstance(ex_lo, (int, float)):
        low_f = max(low_f, float(ex_lo) + 1e-4)
    high_f = float(hi) if isinstance(hi, (int, float)) else max(low_f + 100.0, 100.0)
    if isinstance(ex_hi, (int, float)):
        high_f = min(high_f, float(ex_hi) - 1e-4)
    if high_f < low_f:
        high_f = low_f
    val = rng.uniform(low_f, high_f)
    mult = schema.get("multipleOf")
    if isinstance(mult, (int, float)) and mult > 0:
        snapped = round(val / mult) * mult
        if low_f <= snapped <= high_f:
            val = snapped
    return round(val, 4)


def _generate_value(
    schema: Any,
    root: dict[str, Any],
    vocab: Vocab,
    rng: random.Random,
    depth: int,
) -> Any:
    norm = _normalize_schema(schema, root, rng)

    if "const" in norm:
        return norm["const"]
    if "enum" in norm and isinstance(norm["enum"], list) and norm["enum"]:
        return rng.choice(norm["enum"])

    t = _infer_type(norm, rng)
    if t == "null":
        return None
    if t == "boolean":
        return rng.choice((True, False))
    if t == "integer":
        return _generate_number(norm, rng, is_int=True)
    if t == "number":
        return _generate_number(norm, rng, is_int=False)
    if t == "string":
        return _generate_string(norm, vocab, rng)

    if t == "array":
        min_items = max(0, int(norm.get("minItems", 0) or 0))
        max_items_raw = norm.get("maxItems")
        max_items = int(max_items_raw) if isinstance(max_items_raw, (int, float)) else max(min_items + 3, 3)
        max_items = max(min_items, min(max_items, 8))

        if depth >= _MAX_DEPTH:
            count = min_items
        else:
            count = rng.randint(min_items, max_items)

        prefix = norm.get("prefixItems")
        item_schema = norm.get("items", {})
        result: list[Any] = []
        for idx in range(count):
            if isinstance(prefix, list) and idx < len(prefix):
                sub = prefix[idx]
            else:
                sub = item_schema if isinstance(item_schema, dict) else {}
            result.append(_generate_value(sub, root, vocab, rng, depth + 1))
        return result

    if t == "object":
        props = norm.get("properties")
        props_dict = props if isinstance(props, dict) else {}
        required = set(norm.get("required") or [])
        obj: dict[str, Any] = {}

        for key, prop_schema in props_dict.items():
            # Always fill required fields; include optional fields with 60% probability
            if key in required or (depth < _MAX_DEPTH and rng.random() < 0.6):
                obj[str(key)] = _generate_value(prop_schema, root, vocab, rng, depth + 1)

        # Free-form object or additionalProperties schema when no properties are declared
        add_props = norm.get("additionalProperties")
        min_props = max(0, int(norm.get("minProperties", 0) or 0))
        if not props_dict and add_props is not False and depth < _MAX_DEPTH:
            target = max(min_props, rng.randint(1, 3))
            val_schema = add_props if isinstance(add_props, dict) else {}
            for i in range(target):
                k = _random_key_name(vocab, rng, i)
                obj[k] = _generate_value(val_schema, root, vocab, rng, depth + 1)
        return obj

    return _random_vocab_text(vocab, rng, 1, 4)


def generate_from_schema(
    schema: dict[str, Any] | None,
    vocab: Vocab,
    rng: random.Random,
    *,
    require_object: bool = False,
) -> Any:
    """Generate a random Python value conforming to a JSON Schema."""
    if not schema:
        if require_object:
            return {
                _random_key_name(vocab, rng, i): _random_vocab_text(vocab, rng, 1, 4)
                for i in range(rng.randint(1, 3))
            }
        return {}
    value = _generate_value(schema, schema, vocab, rng, depth=0)
    if require_object and not isinstance(value, dict):
        return {"value": value}
    return value


def generate_tool_arguments(
    schema: dict[str, Any] | None,
    vocab: Vocab,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate a schema-conforming JSON object for a tool / function call."""
    if not schema:
        return {}
    norm = _normalize_schema(schema, schema, rng)
    if not norm.get("properties") and not norm.get("additionalProperties"):
        return {}
    result = generate_from_schema(schema, vocab, rng, require_object=True)
    return result if isinstance(result, dict) else {}


def generate_structured_text(
    mode: str,
    schema: dict[str, Any] | None,
    vocab: Vocab,
    rng: random.Random,
) -> str:
    """Generate formatted structured output text (JSON object, JSON Schema, or enum)."""
    if mode == "enum" and isinstance(schema, dict) and isinstance(schema.get("enum"), list) and schema["enum"]:
        return str(rng.choice(schema["enum"]))
    if mode == "json_object":
        obj = generate_from_schema(schema, vocab, rng, require_object=True)
        return json.dumps(obj, ensure_ascii=False)
    val = generate_from_schema(schema, vocab, rng, require_object=False)
    return json.dumps(val, ensure_ascii=False)
