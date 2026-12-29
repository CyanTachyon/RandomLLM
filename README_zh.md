<div align="center">

# RandomLLM

**零参数、最大熵推理基座模型套件**

[![CI](https://github.com/CyanTachyon/RandomLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/CyanTachyon/RandomLLM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Parameters: 0B](https://img.shields.io/badge/Parameters-0B%20(100%25%20Sparse)-orange.svg)](#模型家族)
[![Cache Hit Rate: 100%](https://img.shields.io/badge/Prompt%20Cache%20Hit-100.0%25-brightgreen.svg)](#零开销-100-前缀缓存)
[![Protocols](https://img.shields.io/badge/Protocols-OpenAI%20%7C%20Anthropic%20%7C%20Gemini-purple.svg)](#协议兼容性)

[English](README.md) | **简体中文**

</div>

---

## 概述

**RandomLLM** 正式发布 **Random-V1** 全模态模型家族（`Random-V1`、`Random-V1-flash`、`Random-Embed-V1` 与 `Random-Image-V1`）——一款开源的零参数推理服务引擎，将传统神经网络自回归预测替换为在真实前沿 BPE 词表上的**纯均匀最大熵采样**。

作为开箱即用的生产级多协议服务栈，RandomLLM 单进程原生兼容 **OpenAI**（Chat Completions & Responses）、**Anthropic**（Messages API & **Claude Code**）以及 **Google Gemini**（`generateContent`、`streamGenerateContent` 与 **Decisions API**），核心特性包括：

- **0 GB 显存、0 FLOPs 前向计算**：纯 CPU 轻松运行。
- **全协议 100.0% 缓存命中率**：基于输出与输入严格条件独立 $P(y \mid x) = P(y)$ 的数学性质，实现零成本 100% 缓存读取。
- **原生测试时扩展（Test-Time Compute Scaling）**：支持默认 50% 概率自适应思考，以及从 `minimal` 到 `max` 的 6 档思考强度，高强度下可输出 **30,000+ tokens 雷霆大思考**。
- **多轮工具调用与结构化输出**：全三协议原生支持 Function Calling / Tool Use 与 JSON Schema 结构化输出；严格按 Schema 生成合法随机 JSON（字符串依然从真实词表抽卡），并通过轮次衰减概率 $p(r) = 0.85 \times 0.55^r$ 自然支持多轮 Agent 工具循环而不陷入死循环。
- **严格无偏决策 API**：在 Gemini Decisions API（`noul`、`choice`、`score`）上基于均匀单纯形 $\text{Dirichlet}(1, \dots, 1)$ 采样，保证任意 $K$ 选一问题严格 $1/K$ 绝对公平。
- **最大判别力零参数 Embedding（`Random-Embed-V1`）**：基于输入 SHA-256 在 $d$ 维单位超球面上确定性生成高斯单位向量（相同文本余弦相似度严格 = 1.0，不同文本天然近似正交），兼容 OpenAI `/v1/embeddings` 与 Gemini `:embedContent` / `:batchEmbedContents`。
- **零步扩散生图（`Random-Image-V1`）**：**Step-0 Diffusion**，跳过全部去噪步骤保留 100% 原始像素先验，纯标准库毫秒级输出标准 RGB / 透明 RGBA PNG，兼容 OpenAI `/v1/images/generations`、Gemini `responseModalities: ["IMAGE"]` 与 `:predict`。

> *注：RandomLLM 是一个严格遵循各大厂商线上协议规范的娱乐整活 / 客户端联调 / 压测 Mock 服务。所有接口结构、SSE 事件流、Token 计数与缓存字段均经过官方 OpenAI、Anthropic 与 Google GenAI Python SDK 的真实端到端测试验证。*

---

## 模型家族

| 模型 | 激活 / 总参数量 | 模态 / 能力 | 规格 | 速度 / 成本 | 核心特性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Random-V1`** | 0B / 0B | 文本、思考、工具、JSON、决策 | 1M 上下文 / 64K 输出（`o200k_harmony`） | **60 tok/s**，100% 缓存命中 | 默认 50% 随机思考 + 6 档强度（`minimal` → `max`） |
| **`Random-V1-flash`** | 0B / 0B | 文本、思考、工具、JSON、决策 | 1M 上下文 / 64K 输出（`o200k_harmony`） | **300 tok/s**（5x），100% 缓存命中 | 5 倍极速雷霆大思考 |
| **`Random-Embed-V1`** | 0B / 0B | 向量 Embedding（`float` / `base64`） | 可配 `1–8192` 维（默认 `1536`） | O(d) 纯 CPU | 同文本余弦 `1.0`，异文本近似正交 |
| **`Random-Image-V1`** | 0B / 0B | 图像生成（RGB / 透明 RGBA PNG） | 任意 `WxH`（上限 `2048x2048`） | <10 ms / 张 | **Step-0 零步扩散**，零外部图像依赖 |

支持通过 `--vocab` 参数切换其他 `tiktoken` 编码或任意 HuggingFace `tokenizer.json`（如 DeepSeek、Qwen 等）。

---

## 架构与核心机制

### 1. 纯净前沿词表（`o200k_harmony`）
默认加载 OpenAI 公开词表 `o200k_harmony` 的 **199,998** 个普通 BPE token，自动剔除全部 1,091 个工具调用、结构化约束与模板控制类 special token（如 `<|call|>`、`<|constrain|>`、`<|channel|>` 等），仅保留思考控制与 EOS 结束 token，并采用增量 UTF-8 流式解码器优雅处理不完整字节序列。

### 2. 随机 / 可控雷霆大思考状态机
当请求未传入任何思考开关或强度参数时，`Random-V1` 以 **1/2 概率**随机决定是否进入思考模式。开启思考后：
1. 开局预置 `<think>` 进入思考态；
2. 思考阶段允许按风险率 $h(t_{\text{think}}; L_{\text{think}})$ 随机抽中 `</think>`；
3. **一旦抽中 `</think>` 一次，立即切换至正文态并永久锁定，不再允许再次出现 `</think>`**；
4. 关闭思考（`none` / `disabled` / `thinkingBudget: 0`）时，绝不输出任何 think 相关 token。

### 3. Rayleigh 风险率收束机制
为防止随机采样无限输出，结束 token（EOS）单步概率随已生成步数 $t$ 单调增长：

$$p(t) = \min\left(1,\; \frac{1}{V + 1} + \frac{2t}{L^2}\right)$$

思考阶段与正文阶段步数独立计数，从而在 `max` 雷霆大思考飙出上万字思考后，正文依然保持精炼收尾。

### 4. 思考强度实测分布
默认参数（`--think-scale 400 --eos-scale 220`）下每档 30 次独立采样统计：

| 思考强度 | 尺度倍率 | `think_scale` ($L_{\text{think}}$) | 平均思考长度 | 峰值思考长度 | 平均正文长度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `minimal` | 0.04x | 16 | 14.5 tok | 31 tok | 218.6 tok |
| `low` | 0.15x | 60 | 50.7 tok | 112 tok | 191.0 tok |
| `medium` | 1.0x | 400 | 331.4 tok | 675 tok | 158.6 tok |
| `high` | 5.0x | 2,000 | 1,273.5 tok | 3,175 tok | 190.6 tok |
| `xhigh` | 15.0x | 6,000 | 4,358.8 tok | 9,905 tok | 156.0 tok |
| `max` | 45.0x | 18,000 | **13,209.1 tok** | **32,410 tok** | 162.6 tok |

### 5. 零开销 100% 前缀缓存
全协议统一按 100% 缓存读取命中计费上报：
- **OpenAI**：`cached_tokens == prompt_tokens / input_tokens`，`cache_write_tokens == 0`
- **Anthropic**：`input_tokens == 0`，`cache_creation_input_tokens == 0`，`cache_read_input_tokens == total_input`
- **Google Gemini**：`cachedContentTokenCount == promptTokenCount`（Decisions API：`total_cached_tokens == total_input_tokens`）

---

## 协议兼容性

| 厂商协议 | 支持接口 | 流式 | 思考 / 工具调用 / 结构化输出 |
| :--- | :--- | :---: | :--- |
| **OpenAI** | `GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/responses`、`POST /v1/embeddings`、`POST /v1/images/generations` | SSE | `reasoning_effort`、`tools`、`response_format`、`dimensions`、`size`/`background` |
| **Anthropic** | `GET /v1/models`、`POST /v1/messages`、`POST /v1/messages/count_tokens` | SSE | `thinking`、`output_config.effort`、`tools`（`tool_use`）、`output_config.format` |
| **Google Gemini** | `GET /v1beta/models`、`:generateContent`、`:streamGenerateContent`、`:countTokens`、`:embedContent`、`:batchEmbedContents`、`:predict`、`POST /v1beta/decisions` | SSE & JSON 数组 | `thinkingConfig`、`functionDeclarations`、`responseSchema`、`responseModalities: ["IMAGE"]` |

---

## 快速开始

### 安装与启动

```bash
git clone https://github.com/CyanTachyon/RandomLLM.git
cd RandomLLM
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

random-llm --port 8000
```

### 接入 Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_API_KEY=sk-random \
ANTHROPIC_MODEL=Random-V1-flash \
claude
```

### 运行测试

```bash
pip install -e ".[dev]"
pytest -v
```

完整的多 SDK 代码示例（OpenAI、Anthropic、Google GenAI 及 Decisions API）请参见英文主文档 [README.md](README.md)。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
