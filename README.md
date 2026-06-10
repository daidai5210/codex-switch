# codex-switch

Local proxy that accepts Codex CLI's OpenAI **Responses API** requests and forwards them to domestic **Chat Completions** or **Anthropic Messages** APIs, with bidirectional protocol conversion.

```
Codex ──POST /v1/responses──▶ [codex-switch:8080] ──▶ upstream (OpenAI or Anthropic)
       ◀── SSE (Responses)──
```

## Quick start

### Option A: Python

```bash
cd codex-switch
cp .env.example .env   # edit API_KEY, BASE_URL, DEFAULT_MODEL
pip install -r requirements.txt
python main.py
```

Or use helper scripts: `.\start.ps1` (Windows) / `./start.sh` (Linux/macOS)

### Option B: Docker

```bash
cp .env.example .env
docker compose up -d --build
curl http://127.0.0.1:8080/health
```

### Configure Codex

See `examples/codex-config.toml` for ready-to-use configs for DeepSeek, Kimi, GLM, Qwen, and Anthropic upstream.

Minimal config (`~/.codex/config.toml`):

```toml
model_provider = "codex-switch"
model = "deepseek-chat"

[model_providers.codex-switch]
name = "codex-switch"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
requires_openai_auth = false
env_key = "OPENAI_API_KEY"
```

## Environment variables

| Variable | Description | Default |
|----------|-------------|---------|
| `UPSTREAM_PROTOCOL` | `openai` or `anthropic` | `openai` |
| `API_KEY` | OpenAI-compatible upstream key | — |
| `BASE_URL` | OpenAI-compatible upstream URL | `https://api.deepseek.com/v1` |
| `ANTHROPIC_API_KEY` | Anthropic key (falls back to `API_KEY`) | — |
| `ANTHROPIC_BASE_URL` | Anthropic upstream URL | `https://api.anthropic.com` |
| `DEFAULT_MODEL` | Model for OpenAI native names | `deepseek-chat` |
| `REASONING_MODEL` | Model when `reasoning.effort` is set | `deepseek-reasoner` |
| `PROXY_API_KEY` | Optional Bearer auth for incoming requests | — |
| `UPSTREAM_MAX_RETRIES` | Retries for 429/502/503/timeout | `2` |
| `PORT` | Proxy listen port | `8080` |
| `CONVERSATION_TTL_SECONDS` | `previous_response_id` store TTL | `7200` |

## Anthropic upstream

Use when your relay speaks the Anthropic Messages API (e.g. Claude-compatible domestic gateways):

```env
UPSTREAM_PROTOCOL=anthropic
ANTHROPIC_BASE_URL=https://your-anthropic-relay.com
ANTHROPIC_API_KEY=sk-ant-xxx
DEFAULT_MODEL=claude-sonnet-4-20250514
```

Codex still talks Responses API to codex-switch; the proxy converts to/from Anthropic Messages (`POST /v1/messages`) internally. Tool calls, streaming, and conversation store all work the same from Codex's perspective.

## Provider profiles

Auto-detected from `BASE_URL` hostname:

| Provider | Host hints | Adaptations |
|----------|------------|-------------|
| DeepSeek | `deepseek` | `reasoning.effort` → `REASONING_MODEL` |
| Moonshot/Kimi | `moonshot`, `kimi` | `max_completion_tokens`; `tool_choice` → `auto` |
| GLM/Zhipu | `bigmodel`, `glm`, `zhipu` | Flatten content arrays |
| Qwen/DashScope | `dashscope`, `aliyuncs` | Flatten content; `enable_thinking` on reasoning |
| SiliconFlow | `siliconflow` | Reasoning model switch |
| MiniMax | `minimax` | `tool_choice` → `auto` |
| Generic | other | Standard mapping |

## Phase 2: Multi-upstream routing & three-protocol proxy

Clients may call **any** of these endpoints; codex-switch converts to each backend's native protocol:

| Endpoint | Protocol | Typical client |
|----------|----------|----------------|
| `POST /v1/responses` | OpenAI Responses | Codex CLI |
| `POST /v1/chat/completions` | OpenAI Chat | Generic OpenAI SDK |
| `POST /v1/messages` | Anthropic Messages | Claude Code |

### Configure multiple backends

Copy `backends.yaml.example` → `backends.yaml` (gitignored). Global settings stay in `.env` (`PORT`, `PROXY_API_KEY`).

```yaml
default_backend: deepseek-1

backends:
  - name: deepseek-1
    url: https://api.deepseek.com/v1
    protocol: openai
    models: [deepseek-chat]
    keys: [sk-key-1, sk-key-2]
    strategy: round_robin    # round_robin | random | failover | least_busy
    max_concurrency: 5

  - name: claude-relay
    url: https://api.anthropic.com
    protocol: anthropic
    models: [claude-sonnet-4-20250514]
    keys: [sk-ant-xxx]
    strategy: failover
```

If `backends.yaml` is missing, codex-switch falls back to single-backend `.env` mode (unchanged from Phase 1).

### Model capabilities (vision & context window)

Each model can declare **vision** (image input) and **context_window** (max tokens). The proxy analyzes each request and auto-routes:

| Request | Routing behavior |
|---------|------------------|
| Contains images | Random pick among `vision: true` models with enough context |
| Text only, context fits | Use requested model (or default) |
| Text only, context too large | Upgrade to smallest model with `context_window ≥ estimated tokens` |
| No capable model | HTTP 400 with `needs_vision` / `estimated_tokens` |

**Shared catalog** (`models_catalog` at top of YAML):

```yaml
models_catalog:
  qwen-plus:
    context_window: 131072
    vision: false
  qwen-vl-max:
    context_window: 131072
    vision: true
```

**Per-backend inline**:

```yaml
models:
  - name: qwen-plus
    context_window: 131072
    vision: false
  - qwen-vl-max   # merges with models_catalog if present
```

Defaults when omitted: `vision: false`, `context_window: 128000`.

Token estimate uses a lightweight heuristic (text length ÷ 4 + ~1024 per image). Check `/v1/models` or `/health` for configured capabilities.

### Two routing modes: explicit model vs `ark-auto`

| `model` in request | Behavior |
|--------------------|----------|
| **Specific name** (e.g. `MiniMax-M3`) | **Direct route** — use that exact model/backend. No silent substitution. Returns 404 if not in `backends.yaml`, 400 if vision/context insufficient. |
| **`ark-auto`** | **Pool route** — pick from the protocol-specific auto pool among models that fit vision + context. Strategy: `random` or `round_robin`. API keys still load-balanced per backend `strategy`. |
| **Unknown / OpenAI native** (e.g. `gpt-5.4`, `gpt-5.4-mini`) | **Fallback to ark-auto pool** — Codex default model names are auto-routed when not in `backends.yaml`. |

**Protocol-aware ark-auto pools** — the auto pool is split by client protocol:

| Client protocol | Endpoint | ark-auto pool source |
|-----------------|----------|----------------------|
| `responses` | `POST /v1/responses` (Codex) | `protocol: openai` backends only |
| `chat` | `POST /v1/chat/completions` | `protocol: openai` backends only |
| `anthropic` | `POST /v1/messages` (Claude Code) | `protocol: anthropic` backends only |

Vision and context-window filtering still apply within each protocol pool. Unknown model fallback uses the same protocol-based pool rules.

> Use `ark-auto` instead of `auto` to avoid conflicts with clients that treat `auto` as a built-in model name.

Configure the auto pool in `backends.yaml`:

```yaml
auto:
  strategy: random
  models: []              # all models, or e.g. [qwen3.7-plus, MiniMax-M3, xopdeepseekv4pro]
```

Codex `config.toml` example for load balancing:

```toml
model = "ark-auto"
```

`/v1/models` lists `ark-auto` as a virtual model plus all explicit models.

See `docs/phase2-design.md` for architecture and research notes.

## Phase 3 features

- **Conversation store**: `previous_response_id` with LRU + TTL; `store: false` to skip
- **Streaming tool calls**: `response.function_call_arguments.delta` events
- **Anthropic upstream**: full Responses ↔ Anthropic Messages conversion
- **Upstream retry**: exponential backoff for 429/502/503/timeout
- **Proxy auth**: optional `PROXY_API_KEY` Bearer token
- **Docker**: `Dockerfile` + `docker-compose.yml`

## Tests

```bash
# Unit tests
python -m unittest discover -s tests -v

# Smoke test (conversion + health, no real API)
python scripts/smoke_test.py
```

## Project structure

```
codex-switch/
├── main.py
├── config.py
├── backends.yaml.example     # Multi-upstream config template
├── router/
│   ├── backend.py            # Backend registry
│   ├── model_spec.py         # Model vision/context metadata
│   ├── request_analysis.py   # Image detection & token estimate
│   ├── pool.py               # API key pool & strategies
│   ├── selector.py           # Capability-aware route selection
│   ├── concurrency.py        # Per-key semaphores
│   └── handler.py            # Convert + forward
├── convert/
│   ├── messages.py           # Shared message building
│   ├── request.py            # Responses → Chat Completions
│   ├── anthropic_request.py  # Responses → Anthropic Messages
│   ├── chat_anthropic.py     # Chat ↔ Anthropic (bidirectional)
│   ├── response.py           # Chat → Responses
│   ├── anthropic_response.py # Anthropic → Responses
│   ├── streaming.py          # Chat SSE → Responses SSE
│   └── anthropic_streaming.py
├── docs/phase2-design.md
├── store/context.py          # Conversation LRU store
├── providers/                # Per-vendor adaptations
├── upstream/client.py        # Retry logic
├── examples/codex-config.toml
├── scripts/smoke_test.py
└── tests/
```

## Phase 4 (future)

- Persistent conversation store (Redis/SQLite)
- Built-in Codex tools passthrough (`computer_use`, `web_search`)
- Metrics / observability
- Weighted routing & Redis-backed rate limits
