# Phase 2 设计文档：多上游路由与三协议转换

## 目标

在 Phase 1 单上游 `.env` 模式基础上，新增：

1. **多上游代理商（backends）**：按 model 路由到不同后端
2. **账号池与负载均衡**：每后端多 key，支持 round_robin / random / failover / least_busy
3. **三协议双向转换**：客户端可走 Responses / Chat Completions / Anthropic Messages 任一入口

## 架构

```mermaid
flowchart LR
    subgraph clients [客户端]
        Codex["Codex\n/v1/responses"]
        OpenAI["OpenAI 客户端\n/v1/chat/completions"]
        Claude["Claude Code\n/v1/messages"]
    end

    subgraph proxy [codex-switch]
        Auth[Proxy Auth]
        Router[Router / Selector]
        Pool[Account Pool]
        Conv[Protocol Converter]
    end

    subgraph backends [上游 backends.yaml]
        B1["deepseek-1\nopenai"]
        B2["minimax-relay\nopenai"]
        B3["claude-relay\nanthropic"]
    end

    Codex --> Auth
    OpenAI --> Auth
    Claude --> Auth
    Auth --> Router
    Router --> Pool
    Pool --> Conv
    Conv --> B1
    Conv --> B2
    Conv --> B3
```

## 调研摘要

### CC Switch (`farion1231/cc-switch`)

- 代理层按 `api_format`（`openai_chat` / `openai_responses` / anthropic）选择转换器
- `transform.rs`：Anthropic ↔ OpenAI Chat 消息结构互转
- `transform_responses.rs`：Anthropic ↔ OpenAI Responses 扁平 input/output 互转；流式在 `streaming_responses.rs` 逐 chunk 映射
- 路由按 provider meta 决定是否需要 transform，请求与响应共用同一格式标记，避免两侧猜测不一致
- SSE 跨协议：读上游原生流 → 解析 event/data → 发射目标协议事件（非整段缓冲）

### LiteLLM Router

- `model_list` 中多个 deployment 共享 `model_name` 别名，Router 按策略选 deployment
- 策略：`simple-shuffle`（随机）、`least-busy`、`usage-based-routing`（TPM/RPM）、`latency-based-routing`
- 429/5xx 自动 failover 到同组下一 deployment；可选 Redis 共享限流状态
- 启示：model 别名 + deployment 列表 + 策略枚举，与 codex-switch `backends.yaml` 结构一致

### One API / New API

- **Channel（渠道）** = 一个上游端点 + 一组 key + 权重
- **加权随机**选渠道；失败自动重试下一渠道（可配置次数）
- 统一对外 OpenAI 格式，内部按渠道类型转换
- `STREAMING_TIMEOUT`、按行缓冲上限等用于 SSE 中继稳定性

### GPT-Load

- 按 **group** 管理 key 池；组内 round-robin + 黑名单恢复
- 透明代理：保持上游原生 API path，仅替换 Authorization
- `max_retries` 用不同 key 重试单次请求；`max_concurrency` 按 key 限制

### codex-switch Phase 2 取舍

| 能力 | MVP 实现 | 后续 |
|------|----------|------|
| 多 backend | `backends.yaml` | 动态热加载 |
| 策略 | round_robin, random, failover, least_busy | 加权随机、延迟路由 |
| 并发 | 每 key `asyncio.Semaphore` | Redis 分布式 |
| 协议 | 三入口全支持；流式 chat↔anthropic 基础实现 | 完整 reasoning/tool 流式 |
| 兼容 | 无 backends 文件时回退 `.env` | — |

## 配置

### 全局（`.env`）

`PORT`、`PROXY_API_KEY`、`LOG_LEVEL`、对话存储等保持不变。

### 上游（`backends.yaml`，可选）

```yaml
default_backend: deepseek-1   # 可选，model 未匹配时使用第一个

backends:
  - name: deepseek-1
    url: https://api.deepseek.com/v1
    protocol: openai          # openai | anthropic
    models: [deepseek-chat, deepseek-reasoner]
    keys: [sk-xxx, sk-yyy]
    strategy: round_robin     # round_robin | random | failover | least_busy
    max_concurrency: 5
    weight: 1                 # 预留

  - name: claude-relay
    url: https://api.anthropic.com
    protocol: anthropic
    models: [claude-sonnet-4-20250514]
    keys: [sk-ant-aaa]
    strategy: failover
    max_concurrency: 3
```

环境变量 `BACKENDS_FILE` 可指定路径（默认 `./backends.yaml`）。

### 回退模式

若 `backends.yaml` 不存在或 `backends` 为空，自动从 `.env` 合成单 backend：

- `UPSTREAM_PROTOCOL=openai` → `BASE_URL` + `API_KEY`
- `UPSTREAM_PROTOCOL=anthropic` → `ANTHROPIC_BASE_URL` + `ANTHROPIC_API_KEY`

## 路由流程

1. **解析客户端协议**：path → `responses` | `chat` | `anthropic`
2. **解析 model**：从 JSON body 读取 `model`
3. **选择 backend**：`models` 列表匹配；否则 `default_backend` 或第一个
4. **选择 key**：按 `strategy` 从 pool 取 key；`failover` 在 429/503 时尝试下一 key
5. **协议转换**：`client_protocol` → `backend.protocol`
6. **转发**：带 concurrency 令牌；失败可换 key 重试

## 协议转换矩阵

| 客户端 ↓ / 上游 → | openai (chat) | anthropic (messages) |
|-------------------|---------------|----------------------|
| `/v1/responses` | `build_chat_payload` / `chat_response_to_responses` | `build_anthropic_payload` / `anthropic_response_to_responses` |
| `/v1/chat/completions` | 直通 | `chat_anthropic.chat_to_anthropic` |
| `/v1/messages` | `chat_anthropic.anthropic_to_chat` | 直通 |

流式路径对称：读上游 SSE → 转换为目标协议 SSE chunk。

## 模块结构

```
router/
  backend.py      # Backend 定义与注册表
  pool.py         # Key 池与策略
  concurrency.py  # 每 key 信号量
  selector.py     # backend + key 选择
  handler.py      # 统一请求处理（转换 + 转发）
convert/
  chat_anthropic.py   # chat ↔ anthropic 双向转换
```

## 测试范围

- `test_pool.py`：round_robin、failover 轮换
- `test_chat_anthropic.py`：请求/响应互转
- `test_router.py`：model→backend、协议路由矩阵（mock 无网络）
