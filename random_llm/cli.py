"""Command-line entry point for Random Token LLM server."""

from __future__ import annotations

import argparse

import uvicorn

from .app import FLASH_TPS_MULTIPLIER, ServerSettings, create_app
from .vocab import load_vocab


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="random-llm",
        description="RandomLLM (Random-V1 / Random-V1-flash): Zero-parameter maximum-entropy reasoning model server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--vocab",
        default="o200k_harmony",
        help="tiktoken encoding name (e.g. o200k_harmony, o200k_base, cl100k_base) "
        "or path to a HuggingFace tokenizer.json (e.g. Qwen / DeepSeek)",
    )
    parser.add_argument(
        "--eos-scale",
        type=float,
        default=220.0,
        help="Characteristic answer length for growing EOS probability (mean ~0.89x, default: 220)",
    )
    parser.add_argument(
        "--think-scale",
        type=float,
        default=400.0,
        help="Base characteristic thinking length at medium effort (default: 400)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=65536,
        help="Default hard cap when request omits max_tokens (default: 65536)",
    )
    parser.add_argument(
        "--tps",
        type=float,
        default=60.0,
        help="Base streaming speed in tokens/sec for Random-V1 (Random-V1-flash runs at 5x); "
        "set 0 for unlimited speed (default: 60)",
    )
    parser.add_argument(
        "--think-format",
        choices=("separate", "inline"),
        default="separate",
        help="Chat Completions thinking output: 'separate' uses reasoning_content, "
        "'inline' embeds <think>...</think> in content (default: separate)",
    )
    parser.add_argument(
        "--tool-prob",
        type=float,
        default=0.85,
        help="Initial probability of emitting tool calls on turn 0 when tools are provided (default: 0.85)",
    )
    parser.add_argument(
        "--tool-decay",
        type=float,
        default=0.55,
        help="Per-turn multiplicative decay for tool call probability: p(r) = tool_prob * tool_decay^r (default: 0.55)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = ServerSettings(
        vocab_spec=args.vocab,
        default_eos_scale=args.eos_scale,
        default_think_scale=args.think_scale,
        default_max_tokens=args.max_tokens,
        tps=args.tps,
        think_format=args.think_format,
        tool_call_base_prob=args.tool_prob,
        tool_call_decay=args.tool_decay,
    )
    vocab = load_vocab(settings.vocab_spec)
    flash_tps = settings.tps * FLASH_TPS_MULTIPLIER if settings.tps > 0 else 0.0
    print(
        f"Loaded vocab '{vocab.name}' ({vocab.size:,} normal tokens; special tool/control tokens stripped)\n"
        f"Listening on http://{args.host}:{args.port} [OpenAI | Anthropic | Google Gemini]\n"
        f"Config: eos_scale={settings.default_eos_scale}, think_scale={settings.default_think_scale}, "
        f"tps={settings.tps} [flash={flash_tps}], think_format={settings.think_format}"
    )
    app = create_app(settings=settings, vocab=vocab)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
