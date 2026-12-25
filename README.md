# 企业级 AI Agent 服务

基于 **FastAPI** 的企业级 AI Agent 服务，提供 **Agent 编排（ReAct / Plan-Execute / 反思）**、**意图识别**、**RAG 检索增强**、**会话记忆**、**工具调用**、**多模型路由与熔断**、**语义缓存** 与 **链路追踪** 能力，并支持在本地内存 / Redis / Milvus / PostgreSQL 之间按需切换后端。

---

## 核心特性

| 能力 | 说明 |
|------|------|
| Agent 编排 | 支持 `react`（推理-行动循环）与 `plan_execute`（先计划后执行、失败重规划）两种模式；可切换 `native` 手写循环或 `langgraph` 图实现 |
| 意图识别 | 基于关键词规则的意图分类，将请求映射到推荐模式与允许调用的工具白名单，降低误用风险 |
| RAG | 文档解析 → 分块 → 向量化 → 检索 → 重排（Cross-Encoder）→ 生成；支持向量检索与混合检索（向量 + BM25 + RRF） |
| 会话记忆 | 短期对话历史（后端可切换内存 / Redis，超长自动摘要压缩）+ 长期记忆检索 |
| 工具调用 | 内置计算器（AST 安全求值）、时间查询、联网搜索、数据库查询、知识库检索等工具，工具通过 JSON Schema 暴露给模型 |
| 多模型路由 | 通过 `LLM_MODELS` 配置多个 OpenAI 兼容模型，按优先级与权重路由，配合三态熔断器实现故障隔离与自动降级 |
| 语义缓存 | 对 LLM 最终答案做语义相似度缓存，降低重复请求成本与延迟（可选） |
| 可观测性 | 基于 `loguru` 的结构化日志与 `trace_logs` 链路追踪 |
| 流式输出 | 支持 SSE 流式对话接口 |
| 后端可插拔 | 记忆、向量库、关系库、Agent 引擎均以 Protocol + Adapter 解耦，便于测试与替换 |

---

## 架构

```
                         ┌──────────────────────────────┐
                         │  接入层 app/api/routes       │
                         │  chat / document / rag / health │
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────▼───────────────┐
                         │  组合根 app/core/agent/wiring │
                         │  build_orchestrator() 等      │
                         └──────────────┬───────────────┘
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        │                               ▼                               │
┌───────┴────────┐  ┌──────────────────────┐  ┌────────────────────────┐
│ 意图识别        │  │ Agent 编排 Orchestrator│  │   记忆 / RAG / 工具     │
│ IntentRecognizer│→ │ ReAct / Plan-Execute  │←─│ Memory / RAG / Tools    │
└────────────────┘  │ + ReflectionAgent     │  └────────────────────────┘
                    └──────────┬────────────┘
                               │ 仅依赖 Protocol
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │  model_router│  │memory_manager│  │tool_registry │
    │  多模型+熔断  │  │ 短/长期记忆   │  │  工具白名单   │
    └──────┬───────┘  └──────┬───────┘  └──────────────┘
           ▼                 ▼
    ┌─────────────────────────────────────────────┐
    │   基础设施 app/infrastructure                │
    │   LLM / 向量库 / 缓存 / 关系库 / 追踪         │
    └─────────────────────────────────────────────┘
```

**分层职责：**

- **接入层** `app/api/routes/`：按领域拆分路由，负责请求校验、参数组装与响应。
- **领域核心** `app/core/`：与框架无关的业务逻辑，仅依赖 Protocol 接口。
- **组合根** `app/core/agent/wiring.py`：在 `adapters.py` 中把具体基础设施适配为 Protocol，统一装配依赖。
- **基础设施** `app/infrastructure/`：封装 LLM 路由、向量库、缓存、数据库、追踪等外部系统访问。
- **数据与 ETL** `app/models/`、`app/etl/`：定义数据模型，并承载文档解析、分块、入库流水线。

---

## 目录结构

```
.
├── app/
│   ├── main.py                     # FastAPI 入口
│   ├── config.py                   # 全局配置（pydantic-settings）
│   ├── api/routes/                 # chat / document / rag / health 路由
│   ├── core/
│   │   ├── agent/                  # orchestrator、adapters、wiring、langgraph 图
│   │   ├── intent/                 # 意图识别
│   │   ├── memory/                 # 短期/长期记忆
│   │   ├── rag/                    # RAG 服务、检索、重排
│   │   └── tools/                  # 工具与工具注册表
│   ├── infrastructure/
│   │   ├── llm/                    # LLM 客户端、多模型路由、熔断、语义缓存
│   │   ├── vectordb/               # 内存 / Milvus 向量库
│   │   ├── cache/                  # Redis 缓存
│   │   ├── database/               # SQLite / PostgreSQL 持久化
│   │   └── trace/                  # 链路追踪
│   ├── etl/                        # 文档解析、分块、流水线
│   ├── models/                     # schemas、enums
│   └── test/                       # 单元测试与集成测试
├── Dockerfile
├── docker-compose.yml
├── .env.example                    # 配置示例（切勿将真实 .env 提交到仓库）
├── requirements.txt
├── pyproject.toml
└── README.md
```

> 运行时生成的 `data/`、`uploads/`、`*.db`、`*.rdb` 以及 `.env`、`.claude/` 等均已通过 `.gitignore` 排除，不会提交到仓库。

---

## 技术栈

| 类别 | 技术 |
|------|------|
| Web 框架 | FastAPI、Uvicorn |
| Agent / LLM | LangChain、LangGraph、OpenAI 兼容 API |
| 向量库 | Milvus（pymilvus）/ 内存向量库 |
| 缓存 | Redis |
| 关系库 | PostgreSQL、SQLite、SQLAlchemy（异步） |
| 配置与校验 | Pydantic v2、pydantic-settings |
| 文档处理 | unstructured、pypdf、sentence-transformers |
| 可观测性与韧性 | loguru、tenacity、httpx |

---

## 快速开始

### 环境要求

- Python 3.11+
- 可选中间件：PostgreSQL、Redis、Milvus（使用内存 / SQLite 后端时可不启动）

### 本地开发

1. 创建虚拟环境并安装依赖：

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -e .
   ```

2. 复制环境变量并填写你的模型 API Key：

   ```bash
   cp .env.example .env
   ```

   至少填写 `OPENAI_API_KEY`、`OPENAI_API_BASE`、`OPENAI_MODEL`，或用 `LLM_MODELS` 配置多模型。

3. 启动服务：

   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

4. 检查服务状态：

   ```bash
   curl http://127.0.0.1:8000/api/v1/health
   ```

### Docker Compose

准备 `.env` 后，在项目根目录执行：

```bash
docker compose up -d --build
```

Compose 包含 **app、postgres、redis、milvus**，以及 Milvus 依赖的 **etcd、minio**。应用默认映射 `8000` 端口。

> 首次启动 Milvus 可能需要数十秒就绪；如应用启动过快导致连接失败，请稍后重试或为 app 增加健康检查重试策略。

---

## 配置说明

所有配置通过环境变量注入（见 `.env.example`）。常用项如下：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `APP_NAME` | `enterprise-ai-agent` | 应用名称 |
| `APP_ENV` | `development` | 运行环境 |
| `DEBUG` | `true` | 调试模式 |
| `API_PREFIX` | `/api/v1` | 接口前缀 |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | 监听地址与端口 |
| `OPENAI_API_KEY` | - | 单模型模式的 API Key |
| `OPENAI_API_BASE` | - | OpenAI 兼容接口地址 |
| `OPENAI_MODEL` | - | 单模型模式的模型名 |
| `LLM_MODELS` | - | 多模型 JSON 数组（含 `model_id`、`api_key`、`base_url`、`priority`、`weight`） |
| `MEMORY_BACKEND` | `in_memory` | `in_memory` / `redis` |
| `PERSISTENCE_BACKEND` | `sqlite` | `sqlite` / `postgresql` |
| `VECTOR_BACKEND` | `in_memory` | `in_memory` / `milvus` |
| `AGENT_BACKEND` | `native` | `native` / `langgraph` |
| `LLM_CACHE_ENABLED` | `false` | 是否启用语义缓存 |
| `LLM_CACHE_THRESHOLD` | `0.92` | 语义缓存相似度阈值 |
| `LLM_CACHE_TTL` | `1800` | 缓存过期时间（秒） |
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/agent.db` | 关系库连接串 |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis 连接串 |
| `MILVUS_HOST` / `MILVUS_PORT` | `localhost` / `19530` | Milvus 地址 |
| `MILVUS_COLLECTION_NAME` | `agent_knowledge` | Milvus 集合名 |
| `LOG_LEVEL` | `INFO` | 日志级别 |

`LLM_MODELS` 示例：

```json
[
  {"model_id": "qwen3.7-plus", "api_key": "sk-xxx", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "priority": 0},
  {"model_id": "deepseek-v4-pro", "api_key": "sk-yyy", "base_url": "https://api.deepseek.com/v1", "priority": 10}
]
```

> `priority` 越小越优先，同优先级内按 `weight` 加权随机；模型故障时由熔断器自动降级到下一个优先级。

---

## API 接口

基础前缀 `API_PREFIX`（默认 `/api/v1`）。

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/chat` | 对话接口，支持 `react` / `plan_execute` 模式与 `enable_reflection` |
| `POST` | `/chat/simple` | 简化对话接口 |
| `POST` | `/chat/stream` | SSE 流式对话 |
| `POST` | `/documents/upload` | 上传并解析文档 |
| `GET` | `/documents` | 查询已上传文档 |
| `POST` | `/rag/upload` | 上传文档并写入向量库 |
| `POST` | `/rag/query` | RAG 检索与问答 |
| `GET` | `/rag/stats` | 向量库统计信息 |
| `GET` | `/health` | 存活探针 |
| `GET` | `/health/ready` | 就绪探针 |

---

## 核心设计说明

### Agent 编排

- 请求进入 `/chat` 后先经 `IntentRecognizer` 识别意图，得到推荐模式与工具白名单。
- `Orchestrator.run()` 选择 `react` 或 `plan_execute` 执行；若所选模式执行失败，会**降级为 ReAct** 并在结果中标记 `degraded=true`。
- `react` 采用 Thought → Action → Observation 循环（默认 `max_steps=10`）；`plan_execute` 先由 Planner 生成子任务 JSON 计划，失败时最多重规划 2 次。
- 开启 `enable_reflection` 时，由 `ReflectionAgent` 对答案做质量评分与幻觉检测（阈值 `min_quality=60`）。
- 通过 `AGENT_BACKEND` 可切换手写循环（`native`）与 LangGraph 状态图（`langgraph`）。

### 记忆系统

- **短期记忆**：`in_memory`（进程内，默认保留 40 条）或 `redis`（列表，窗口 20 条 / 4000 tokens，超限时调用 LLM 做摘要压缩）。
- **长期记忆**：按关键词匹配检索历史信息。

### RAG 管道

文档上传 → 解析（unstructured / pypdf）→ 分块 → 向量化（`sentence-transformers` 多语言模型，384 维）→ 写入向量库 → 检索时执行向量检索 + Cross-Encoder 重排 → 上下文生成。

### 多模型路由与熔断

`ModelRouter` 依据 `priority` / `weight` 选择模型；`CircuitBreaker` 维护关闭 / 打开 / 半开三态（`failure_threshold=5`、`recovery_timeout=60s`），连续失败后自动切换，避免级联故障。

### 语义缓存

`CachedLLMWrapper` 仅缓存模型的最终答案（不缓存工具 Action，含 `web_search` 的结果不缓存），缓存键由系统提示、最后一条用户消息与会话维度拼接后做哈希。

---

## 测试

```bash
python -m pytest app/test/ -v
```

---

## 安全与注意事项

- **切勿提交 `.env`**：其中包含真实 API Key 与中间件凭据。`.gitignore` 已排除 `.env*` 形式的本地配置。
- 不要提交运行时数据（`data/`、`uploads/`、`*.db`、`*.rdb`）与本地编辑器 / 工具配置（`.idea/`、`.vscode/`、`.claude/`）。
- 若仓库曾共享或泄露密钥，请立即**轮换 API Key 与数据库/Redis 密码**。
- 本项目当前未内置登录鉴权，部署到公网前请在网关层或服务内补充认证与限流。

---

## 许可证

MIT
