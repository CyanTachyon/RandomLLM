"""Vocabulary loader for tiktoken encodings and HuggingFace tokenizer.json files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import tiktoken

# Pattern matching special/control tokens (e.g. <|endoftext|>, <|call|>, <think>, </think>, [INST], <tool_call>)
_CONTROL_TOKEN_RE = re.compile(
    r"^(?:<\|.*\|>|\[/?[A-Z_]{2,}\]|</?(?:think|tool_call|tool_response|function_call|im_start|im_end|bos|eos|pad|unk|s)>)$"
)

# Byte-level BPE unicode mapping used by GPT-2 / Qwen / DeepSeek HuggingFace tokenizer.json files
def _build_gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_DECODER = _build_gpt2_byte_decoder()


def _decode_hf_token(piece: str, byte_level: bool) -> bytes:
    if byte_level:
        try:
            return bytes(_GPT2_BYTE_DECODER[ch] for ch in piece)
        except KeyError:
            pass
    # SentencePiece style space marker
    return piece.replace("▁", " ").encode("utf-8")


@dataclass(frozen=True)
class Vocab:
    """Filtered normal-token vocabulary (excluding tool/structured/control special tokens)."""

    name: str
    tokens: tuple[bytes, ...]
    _encoder: Callable[[str], int]

    @property
    def size(self) -> int:
        return len(self.tokens)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return self._encoder(text)


def load_vocab(spec: str = "o200k_harmony") -> Vocab:
    """Load a filtered vocabulary from a tiktoken encoding name or a HuggingFace tokenizer.json path.

    Special tokens (tool calling, structured output constraints, chat template markers, etc.)
    are excluded from the normal sampling pool so only normal BPE tokens remain.
    """
    path = Path(spec)
    if path.is_file():
        return _load_hf_tokenizer_json(path)

    if spec in tiktoken.list_encoding_names():
        return _load_tiktoken_vocab(spec)

    available = ", ".join(tiktoken.list_encoding_names())
    raise ValueError(
        f"Unknown vocabulary {spec!r}. Use a tiktoken encoding ({available}) "
        "or a path to a HuggingFace tokenizer.json file."
    )


def _is_normal_token_bytes(token_bytes: bytes) -> bool:
    if not token_bytes:
        return False
    try:
        text = token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # Partial UTF-8 byte sequence from raw BPE vocab: legitimate normal token
        return True
    return _CONTROL_TOKEN_RE.match(text) is None


def _load_tiktoken_vocab(encoding_name: str) -> Vocab:
    enc = tiktoken.get_encoding(encoding_name)
    # _mergeable_ranks contains strictly the non-special BPE vocabulary.
    # For o200k_harmony (GPT-4o / o1 / o3 / GPT-5 / gpt-oss), this yields 199,998 normal tokens
    # and automatically excludes all 1,091 special tokens (<|call|>, <|constrain|>, <|return|>, etc.).
    tokens = tuple(
        token_bytes
        for token_bytes in enc._mergeable_ranks.keys()
        if _is_normal_token_bytes(token_bytes)
    )

    def _count(text: str) -> int:
        return len(enc.encode(text, disallowed_special=()))

    return Vocab(name=encoding_name, tokens=tokens, _encoder=_count)


def _load_hf_tokenizer_json(path: Path) -> Vocab:
    data = json.loads(path.read_text(encoding="utf-8"))
    special_texts: set[str] = {
        entry["content"]
        for entry in data.get("added_tokens", [])
        if entry.get("special") or _CONTROL_TOKEN_RE.match(entry.get("content", ""))
    }

    decoder_type = (data.get("decoder") or {}).get("type", "")
    byte_level = decoder_type == "ByteLevel"

    raw_vocab = (data.get("model") or {}).get("vocab")
    if isinstance(raw_vocab, dict):
        pieces = raw_vocab.keys()
    elif isinstance(raw_vocab, list):
        # Unigram models store [[piece, score], ...]
        pieces = (item[0] for item in raw_vocab)
    else:
        raise ValueError(f"Unsupported tokenizer.json model.vocab format in {path}")

    tokens = tuple(
        decoded
        for piece in pieces
        if piece not in special_texts
        and _CONTROL_TOKEN_RE.match(piece) is None
        and _is_normal_token_bytes(decoded := _decode_hf_token(piece, byte_level))
    )
    if not tokens:
        raise ValueError(f"No normal tokens found in {path}")

    # Lightweight token estimator when using an external tokenizer.json without HF runtime
    fallback_enc = tiktoken.get_encoding("o200k_base")
    return Vocab(
        name=path.stem,
        tokens=tokens,
        _encoder=lambda text: len(fallback_enc.encode(text, disallowed_special=())),
    )
