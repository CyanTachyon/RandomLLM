<div align="center">

# RandomLLM

**A Zero-Parameter, Maximum-Entropy Reasoning Foundation Model Suite**

[![CI](https://github.com/CyanTachyon/RandomLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/CyanTachyon/RandomLLM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Parameters: 0B](https://img.shields.io/badge/Parameters-0B%20(100%25%20Sparse)-orange.svg)](#model-family)
[![Cache Hit Rate: 100%](https://img.shields.io/badge/Prompt%20Cache%20Hit-100.0%25-brightgreen.svg)](#zero-overhead-prefix-caching)
[![Protocols](https://img.shields.io/badge/Protocols-OpenAI%20%7C%20Anthropic%20%7C%20Gemini-purple.svg)](#protocol-compatibility)

**English** | [简体中文](README_zh.md)

</div>

---

## Overview

**RandomLLM** introduces the **Random-V1** multimodal family (`Random-V1`, `Random-V1-flash`, `Random-Embed-V1`, and `Random-Image-V1`), an open-source, zero-parameter inference engine that replaces autoregressive neural next-token prediction with mathematically pure **uniform maximum-entropy sampling** over real frontier BPE vocabularies.

Designed as a drop-in, production-grade serving stack for **OpenAI** (Chat Completions & Responses), **Anthropic** (Messages API & Claude Code), and **Google Gemini** (`generateContent`, `streamGenerateContent`, & **Decisions API**), RandomLLM achieves:

- **0 GB VRAM** and **0 FLOPs** per forward pass — runs effortlessly on any CPU.
- **100.0% Prompt Cache Hit Rate** across all three protocols, guaranteed by strict statistical conditional independence $P(y \mid x) = P(y)$.
- **Native Test-Time Compute Scaling**: stochastic adaptive thinking (50% default activation) and a 6-tier reasoning effort spectrum (`minimal` → `max`) capable of sustained **30,000+ token reasoning traces**.
- **Agentic Multi-Turn Tool Calling & Structured Outputs**: generates 100% JSON-Schema-valid random arguments across all three protocols, with turn-decaying invocation probability $p(r) = p_0 \cdot \gamma^r$ that naturally drives multi-turn agent loops without infinite recursion.
- **Provably Unbiased Closed-Ended Decisions**: exact $1/K$ fairness on the Gemini Decisions API (`noul`, `choice`, `score`) via uniform Dirichlet simplex sampling.
- **Deterministic Unit-Hypersphere Embeddings (`Random-Embed-V1`)**: zero-parameter L2-normalized isotropic embeddings (exact `1.0` self-similarity, near-orthogonal separation for distinct texts) for OpenAI `/v1/embeddings` and Gemini `:embedContent` / `:batchEmbedContents`.
- **Step-0 Diffusion Image Generation (`Random-Image-V1`)**: skips all denoising steps to preserve 100% pure uniform pixel entropy — synthesizes standard RGB/RGBA PNGs in milliseconds with zero external image libraries.

> *Note: RandomLLM is a faithfully engineered satirical / protocol-testing / load-testing mock LLM server. Every wire schema, SSE lifecycle, token counter, and SDK integration is 100% real and verified against the official OpenAI, Anthropic, and Google GenAI Python SDKs.*

---

## Model Family

| Model | Active / Total Params | Modality / Output | Context / Resolution | Throughput / Cost | Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Random-V1`** | 0B / 0B | Text, Thinking, Tools, JSON, Decisions | 1M ctx / 64K out (`o200k_harmony`) | **60 tok/s**, 100% cache hit | Adaptive (50%) + 6-tier effort (`minimal` → `max`) |
| **`Random-V1-flash`** | 0B / 0B | Text, Thinking, Tools, JSON, Decisions | 1M ctx / 64K out (`o200k_harmony`) | **300 tok/s** (5x), 100% cache hit | High-throughput thunder-thinking |
| **`Random-Embed-V1`** | 0B / 0B | Embeddings (`float` / `base64`) | Configurable `1–8192` dims (default `1536`) | O(d) CPU | Exact `1.0` self-cosine; isotropic orthogonal separation |
| **`Random-Image-V1`** | 0B / 0B | Images (RGB / transparent RGBA PNG) | Arbitrary `WxH` up to `2048x2048` | <10 ms / image | **Step-0 Diffusion** (0 denoising steps, pure stdlib PNG) |

Custom vocabularies (including `o200k_base`, `cl100k_base`, or any HuggingFace `tokenizer.json` from DeepSeek, Qwen, Llama, etc.) can be loaded at launch via `--vocab`.

---

## Architecture & Methodology

### 1. Filtered Frontier Vocabulary (`o200k_harmony`)
By default, RandomLLM loads the **199,998** standard mergeable BPE tokens from OpenAI's open-source `o200k_harmony` vocabulary and strips all 1,091 tool-calling, structured-constraint, and chat-template special tokens (`<|call|>`, `<|constrain|>`, `<|channel|>`, etc.). Only reasoning (`<think>`, `</think>`) and end-of-sequence (`<|endoftext|>`) control tokens participate in generation. Raw multi-byte BPE sequences are decoded through an incremental UTF-8 stream decoder (`errors="replace"`).

### 2. Stochastic Thinking & Test-Time Scaling State Machine
When a request does not specify a thinking flag or effort tier, `Random-V1` flips an unbiased coin (**50% probability**) to decide whether to think. When thinking is active:
1. `<think>` is prefilled to initialize the reasoning state.
2. At each reasoning step $t_{\text{think}}$, `</think>` is eligible with monotonically increasing hazard rate $h(t_{\text{think}}; L_{\text{think}})$.
3. Once `</think>` is sampled, the state machine **irreversibly transitions** to the answer phase and permanently locks out `</think>`.
4. When thinking is disabled (`none` / `disabled` / `thinkingBudget: 0`), no reasoning tokens are ever emitted.

### 3. Rayleigh Hazard-Rate Termination
To prevent degenerate infinite decoding while preserving exact uniform probability $\frac{1}{V+1}$ at $t = 0$, termination follows a discrete linear hazard (Rayleigh distribution):

$$p(t) = \min\left(1,\; \frac{1}{V + 1} + \frac{2t}{L^2}\right)$$

The thinking phase ($t_{\text{think}}, L_{\text{think}}$) and answer phase ($t_{\text{answer}}, L_{\text{eos}}$) use decoupled step counters, allowing `max` reasoning effort to sustain tens of thousands of reasoning tokens while still concluding with a concise answer.

### 4. Empirical Test-Time Scaling Profile
Measured over 30 independent trials per tier under default server parameters (`--think-scale 400 --eos-scale 220`):

| Effort Tier | Scale Multiplier | `think_scale` ($L_{\text{think}}$) | Mean Reasoning Tokens | Peak Reasoning Tokens | Mean Answer Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `minimal` | 0.04x | 16 | 14.5 | 31 | 218.6 |
| `low` | 0.15x | 60 | 50.7 | 112 | 191.0 |
| `medium` | 1.0x | 400 | 331.4 | 675 | 158.6 |
| `high` | 5.0x | 2,000 | 1,273.5 | 3,175 | 190.6 |
| `xhigh` | 15.0x | 6,000 | 4,358.8 | 9,905 | 156.0 |
| `max` | 45.0x | 18,000 | **13,209.1** | **32,410** | 162.6 |

### 5. Zero-Overhead Prefix Caching
Because the output distribution is strictly invariant to the input prefix, every input token is served directly from cache across all supported APIs:
- **OpenAI**: `cached_tokens == prompt_tokens / input_tokens`, `cache_write_tokens == 0`
- **Anthropic**: `input_tokens == 0`, `cache_creation_input_tokens == 0`, `cache_read_input_tokens == total_input`
- **Google Gemini**: `cachedContentTokenCount == promptTokenCount` (and `total_cached_tokens == total_input_tokens` on Decisions API)

### 6. Agentic Tool Calling & Structured Outputs
When tools are supplied, RandomLLM inspects the prior tool-call turns $r$ in the conversation history and triggers tool calls with exponentially decaying probability (while strictly respecting explicit `tool_choice` / `functionCallingConfig` directives):

$$p_{\text{tool}}(r) = p_0 \cdot \gamma^r \quad (\text{default } p_0 = 0.85,\; \gamma = 0.55)$$

Every tool argument payload and structured output (`response_format`, `text.format`, `output_config.format`, `responseSchema`) is synthesized by a recursive JSON Schema generator supporting `$ref`/`$defs`, `anyOf`/`oneOf`/`allOf`, `enum`, `const`, numeric bounds, array bounds, `format` (`uuid`, `email`, `date`, `date-time`, `uri`), and Gemini uppercase schema types — with string leaves sampled directly from the real BPE vocabulary.

### 7. Unbiased Simplex Decisions (`POST /v1beta/decisions`)
For closed-ended evaluation (`noul`, `choice`, `score`), RandomLLM samples normalized probability vectors directly from the uniform simplex $\text{Dirichlet}(1, \dots, 1)$, guaranteeing exact $1/K$ symmetry across all $K$ options with calibrated `confidence`, expected `score`, and **0 output tokens**.

### 8. Zero-Parameter Hypersphere Embeddings (`Random-Embed-V1`)
Inputs are deterministically seeded via SHA-256 into independent $\mathcal{N}(0, 1)$ draws and projected onto the unit sphere $S^{d-1}$ ($\|v\|_2 = 1$). Identical inputs always yield exact cosine similarity `1.0000`, while distinct inputs are nearly orthogonal with $\mathbb{E}[\cos] = 0$ and $\sigma \approx 1/\sqrt{d}$ — drop-in compatible with vector databases and RAG pipelines.

### 9. Step-0 Diffusion Image Synthesis (`Random-Image-V1`)
Rather than spending GPU hours removing Gaussian noise, `Random-Image-V1` delivers the pristine **Step-0 prior** directly as standards-compliant RGB or transparent RGBA PNGs via pure Python stdlib (`struct` + `zlib`), compatible with OpenAI `/v1/images/generations`, Gemini `generateContent` (`responseModalities: ["IMAGE"]`), and `:predict`.

---

## Benchmarks

| Benchmark / Metric | RandomLLM Suite | Notes |
| :--- | :---: | :--- |
| **Prompt Cache Hit Rate** | **100.00%** | Exact across OpenAI, Anthropic, and Gemini |
| **GPU VRAM Footprint** | **0.00 GB** | Zero weights; pure CPU O(1) sampling |
| **Embedding Self-Recall@1** | **100.00%** | Deterministic unit-hypersphere hashing (`cos = 1.0`) |
| **Diffusion Denoising Steps** | **0 steps** | Step-0 Diffusion SOTA latency (<10 ms @ 1024x1024) |
| **Binary Decision Calibration (`noul`)** | **50.00%** | Maximum entropy, zero confirmation bias |
| **4-Way / 10-Way MCQ (Decisions API)** | **25.00% / 10.00%** | Exact analytical expectation ($\text{Dirichlet}(1^K)$) |
| **Protocol Conformance Suite** | **35 / 35** | Verified with official OpenAI, Anthropic, & Google GenAI SDKs |

---

## Protocol Compatibility

| Provider | Endpoints | Streaming | Thinking / Tools / Structured Output |
| :--- | :--- | :---: | :--- |
| **OpenAI** | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/embeddings`, `POST /v1/images/generations` | SSE | `reasoning_effort`, `reasoning.effort`, `tools`/`tool_choice`, `response_format` / `text.format`, `dimensions`, `size`/`background` |
| **Anthropic** | `GET /v1/models`, `POST /v1/messages`, `POST /v1/messages/count_tokens` | SSE | `thinking`, `output_config.effort`, `tools`/`tool_choice` (`tool_use`), `output_config.format` |
| **Google Gemini** | `GET /v1beta/models`, `:generateContent`, `:streamGenerateContent`, `:countTokens`, `:embedContent`, `:batchEmbedContents`, `:predict`, `POST /v1beta/decisions` | SSE & JSON Array | `thinkingConfig`, `functionDeclarations`/`toolConfig`, `responseSchema`, `responseModalities: ["IMAGE"]`, `outputDimensionality` |

---

## Quick Start

### Installation

```bash
git clone https://github.com/CyanTachyon/RandomLLM.git
cd RandomLLM
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Launch Server

```bash
random-llm --port 8000
```

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8000` | Bind port |
| `--vocab` | `o200k_harmony` | `tiktoken` encoding name or path to a HuggingFace `tokenizer.json` |
| `--eos-scale` | `220.0` | Characteristic answer length ($L_{\text{eos}}$, mean $\approx 0.89 L$) |
| `--think-scale` | `400.0` | Base thinking length at `medium` effort ($L_{\text{think}}$) |
| `--max-tokens` | `65536` | Default hard cap when request omits `max_tokens` |
| `--tps` | `60.0` | Base streaming TPS for `Random-V1` (`Random-V1-flash` runs at 5x; `0` disables throttling) |
| `--think-format` | `separate` | OpenAI Chat thinking output: `separate` (`reasoning_content`) or `inline` (`<think>...</think>`) |
| `--tool-prob` | `0.85` | Turn-0 probability of invoking tools when `tools` are provided (`tool_choice=auto`) |
| `--tool-decay` | `0.55` | Per-turn multiplicative decay for multi-turn tool calls ($p(r) = p_0 \cdot \gamma^r$) |

---

## Client Usage

### Claude Code (Anthropic Protocol)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_API_KEY=sk-random \
ANTHROPIC_MODEL=Random-V1-flash \
claude
```

### OpenAI Python SDK (Chat Completions & Responses)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-random")

# Responses API with max reasoning effort
resp = client.responses.create(
    model="Random-V1",
    input="Explain quantum gravity.",
    reasoning={"effort": "max"},
)
print(resp.output)
print(resp.usage)
```

### Anthropic Python SDK

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8000", api_key="sk-random")

msg = client.messages.create(
    model="Random-V1-flash",
    max_tokens=4096,
    messages=[{"role": "user", "content": "Refactor our authentication service."}],
    extra_body={"output_config": {"effort": "high"}},
)
print(msg.content)
print(msg.usage)
```

### Google GenAI Python SDK (GenerateContent & Decisions API)

```python
from google import genai
from google.genai import types

client = genai.Client(
    api_key="ai-random",
    http_options=types.HttpOptions(base_url="http://127.0.0.1:8000", api_version="v1beta"),
)

# 1. Text + Thinking Generation
resp = client.models.generate_content(
    model="Random-V1-flash",
    contents="Write a distributed lock in Go.",
    config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_level=types.ThinkingLevel.HIGH,
        )
    ),
)
print(resp.candidates[0].content.parts)
print(resp.usage_metadata)

# 2. Calibrated Unbiased Decisions API
decision = client.decisions.create(
    model="Random-V1",
    input="Should we deploy on Friday evening?",
    questions={
        "deploy": {"type": "noul", "instructions": "Deploy to production?"},
        "strategy": {
            "type": "choice",
            "instructions": "Select rollout strategy",
            "criteria": {"canary": "5% canary", "yolo": "100% immediate", "wait": "Wait for Monday"},
        },
        "confidence_level": {
            "type": "score",
            "instructions": "Rate team readiness",
            "criteria": ["Not ready", "Risky", "Acceptable", "Rock solid"],
        },
    },
)
print(decision.answers)
print(decision.usage)
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
```

The test suite verifies vocabulary filtering, thinking state-machine invariants, effort-tier scaling monotonicity, drift-free 5x flash pacing, 100% cache hit reporting, strict Pydantic SSE event validation, and live HTTP end-to-end integration against the official `openai`, `anthropic`, and `google-genai` SDKs.

---

## Citation

If you find **RandomLLM** useful for benchmarking, load testing, SDK conformance verification, or existential reflection on modern test-time compute, please cite:

```bibtex
@misc{randomllm2026,
  title  = {RandomLLM: Zero-Parameter Maximum-Entropy Reasoning Models with 100\% Prefix Cache Hit Rate},
  author = {CyanTachyon},
  year   = {2026},
  url    = {https://github.com/CyanTachyon/RandomLLM}
}
```

## License

This project is released under the [MIT License](LICENSE).
