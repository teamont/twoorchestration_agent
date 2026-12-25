# Agent 项目开发计划

> 创建日期：2026-07-23 · 最后更新：2026-07-24

---

## 一、当前项目状态

### 1.1 整体架构（DDD 分层）

```
接入层 (app/api/)            → FastAPI 路由：chat / document / rag / health
领域核心 (app/core/)         → Agent编排、RAG、记忆、工具、意图识别
基础设施 (app/infrastructure/) → LLM路由/熔断、Milvus、Redis、SQLite、追踪
数据模型 (app/models/)       → Pydantic Schema + SQLAlchemy ORM
数据管道 (app/etl/)           → 文档解析、分块、入库
```

### 1.2 各模块实现状态

| 模块 | 核心文件 | 状态 | 说明 |
|------|----------|------|------|
| **Agent 编排器** | `core/agent/orchestrator.py` | ✅ 完成 | react / plan_execute 模式切换、Reflection、降级、流式 |
| **ReAct Agent** | `core/agent/react_agent.py` | ✅ 完成 | Thought→Action→Observation 循环，支持流式 |
| **Planner Agent** | `core/agent/planner.py` | ✅ 完成 | 子任务拆分→执行→失败重规划 |
| **Reflection Agent** | `core/agent/reflection.py` | ✅ 完成 | 幻觉检测、完整性评估、质量评分 |
| **Agent Wiring** | `core/agent/wiring.py` | ✅ 完成 | `build_orchestrator()` 工厂，支持 memory_backend 切换 |
| **Agent Adapters** | `core/agent/adapters.py` | ✅ 完成 | 5 个适配器：Config、ModelRouter、Memory、ToolRegistry、Tracer |
| **LangGraph** | `core/agent/graphs/` | ⚠️ 已实现 | StateGraph 已写但未接入编排器，当前使用手写循环 |
| **RAG 管道** | `core/rag/` | ✅ 完成 | 文档解析→分块→向量化→Milvus存储→检索→CrossEncoder重排→生成 |
| **嵌入模型** | `infrastructure/vectordb/embedding.py` | ✅ 完成 | paraphrase-multilingual-MiniLM-L12-v2（中文+英文，384维） |
| **记忆系统** | `core/memory/` | ✅ 完成 | 短期(Redis滑动窗口+摘要)、长期(Milvus向量)、InMemory兜底 |
| **工具系统** | `core/tools/` | ✅ 完成 | calculator、web_search、datetime、database_query、rag_search |
| **意图识别** | `core/intent/` | ✅ 完成 | 树形关键词分类→IntentContext（工具白名单+推荐模式） |
| **LLM 路由** | `infrastructure/llm/` | ✅ 完成 | 多模型优先级+加权随机+三态熔断器 |
| **数据库** | `infrastructure/database/` | ✅ 完成 | AsyncSession + SQLite/PostgreSQL兼容 |
| **对话持久化** | `infrastructure/persistence.py` | ✅ 完成 | 每轮对话自动写入DB |
| **链路追踪** | `infrastructure/trace/` | ✅ 完成 | DBTracer 写入 trace_logs 表 |
| **向量库** | `infrastructure/vectordb/` | ✅ 完成 | Milvus Lite（持久化）+ InMemory（测试用） |
| **ETL 管道** | `app/etl/` | ✅ 完成 | PDF/TXT解析 + 多种分块策略 |
| **缓存** | `infrastructure/cache/` | ✅ 实现 | Redis KV + 语义缓存（已实现但未接入对话链路） |
| **Chat API** | `app/api/routes/chat.py` | ✅ 完成 | 非流式 + SSE流式，集成意图识别+记忆+持久化 |
| **RAG API** | `app/api/routes/rag.py` | ✅ 完成 | 上传自动向量化+DB存储，查询检索+重排+生成 |
| **Doc API** | `app/api/routes/document.py` | ✅ 完成 | 上传自动同步到RAG知识库 |

### 1.3 当前能力总结

```
用户输入 → 意图识别(关键词规则) → Agent编排(ReAct/Plan-Execute)
                                    ├─ 工具调用(5个内置工具)
                                    ├─ 记忆检索(Redis短期+Milvus长期)
                                    ├─ RAG知识库(中文嵌入模型)
                                    ├─ 多模型路由(qwen3.7-plus→deepseek-v4-pro降级+熔断)
                                    ├─ 对话持久化(SQLite)
                                    ├─ 链路追踪(DB)
                                    └─ 反思审查(幻觉检测+质量评分)
                                    → 响应(非流式JSON / SSE流式)
```

---

## 二、升级改进路线图

### 🔴 Tier 1：安全与质量基线（建议最先做）

| 序号 | 项目 | 当前状态 | 目标 | 预估改动 |
|------|------|----------|------|----------|
| **T1.1** | **测试覆盖** | 零测试文件 | 单元测试 + 集成测试覆盖核心链路 | `tests/` 目录，pytest-asyncio |
| **T1.2** | **API 鉴权** | 无认证 | API Key 或 JWT 中间件保护所有接口 | `app/api/middleware.py` |
| **T1.3** | **速率限制** | 无流控 | 按用户/IP 限制请求频率，保护模型配额 | `slowapi` 或自实现中间件 |

**T1.1 测试覆盖详细项：**
```
单元测试:
  - 工具执行: CalculatorTool, DateTimeTool, WebSearchTool 参数校验与输出
  - 意图识别: IntentRecognizer 关键词命中/未命中/边界情况
  - ReAct 解析: _parse_react_step() 各输出格式解析
  - 配置解析: Settings.get_llm_model_configs() 多模型/单模型/空配置
  - RAG: DocumentParser, Chunker, Reranker 输入输出

集成测试:
  - Agent 编排端到端: 计算类/知识问答类/搜索类意图
  - RAG 管道: 上传→检索→生成完整链路
  - 记忆系统: 多轮对话上下文保持
  - 多模型路由: 主模型正常→主模型失败降级→全部不可用
```

---

### 🟡 Tier 2：体验与成本优化

| 序号 | 项目 | 当前状态 | 目标 | 预估改动 |
|------|------|----------|------|----------|
| **T2.1** | **LLM 语义缓存接入** | `infrastructure/cache/` 已实现未接入 | 相同/相似问题命中缓存直接返回，降本 | `chat.py` 调用前查缓存，`wiring.py` 注入 |
| **T2.2** | **LangGraph 激活** | `graphs/` 已写未接入 | 用 StateGraph 替代手写循环，获得可视化+checkpoint | `orchestrator.py` 新增 `run_with_graph()` |
| **T2.3** | **Plan-Execute 流式化** | 仅 ReAct 支持流式 | plan_execute 模式也输出 SSE 事件 | `planner.py` 新增 `run_stream()` |
| **T2.4** | **会话管理 API** | 只能传 session_id | 完整的 CRUD：列表/详情/删除会话 | `routes/conversation.py` |
| **T2.5** | **中文 Reranker** | CrossEncoder 用英文模型 | 切换为 BAAI/bge-reranker-v2-m3 等多语言模型 | `reranker.py` |

---

### 🟢 Tier 3：架构与运维升级

| 序号 | 项目 | 当前状态 | 目标 | 预估改动 |
|------|------|----------|------|----------|
| **T3.1** | **容器化部署** | 无 Dockerfile | 多阶段构建 + docker-compose 一键部署 | `Dockerfile`, `docker-compose.yml` |
| **T3.2** | **CI/CD 配置** | 无 | GitHub Actions: lint→test→build→deploy | `.github/workflows/ci.yml` |
| **T3.3** | **配置环境分离** | 单一 .env | dev / staging / prod 分层配置 | `app/config.py` 增加环境选择 |
| **T3.4** | **日志规范化** | 混用 logging + loguru | 统一为 loguru + 结构化 JSON 日志 | 全局替换 + 中间件 |
| **T3.5** | **意图识别升级** | 规则引擎 | LLM few-shot 分类器，支持更细粒度意图 | `recognizer.py` 可选 LLM 模式 |
| **T3.6** | **多模态支持** | 纯文本 | 支持图片、音频输入 | 依赖 openai vision API |
| **T3.7** | **监控与告警** | 无 | Prometheus metrics + Grafana 面板 | `prometheus-fastapi-instrumentator` |

---

## 三、建议实施顺序

```
现在 → T1.1 测试覆盖         ← 项目稳定性的底线
     → T1.2 API 鉴权        ← 安全基线
     → T1.3 速率限制        ← 保护模型配额
     → T2.1 LLM 语义缓存    ← 直接降本
     → T2.2 LangGraph 激活  ← 架构升级
     → T2.3 Plan-Execute流式
     → T2.4 会话管理 API
     → T2.5 中文 Reranker
     → T3.x 按需推进
```

---

## 四、历史记录

<details>
<summary><b>Phase 1-5（已完成 · 2026-07-23 ~ 2026-07-24）</b></summary>

- ✅ Phase 1: 依赖注入 Wiring（adapters.py + wiring.py）
- ✅ Phase 2: Chat 路由接入 AgentOrchestrator
- ✅ Phase 3: 内置工具（calculator、web_search、datetime、database_query、rag_search）
- ✅ Phase 4: SSE 流式 Agent 输出
- ✅ Phase 5: LangGraph StateGraph 实现
- ✅ 多模型路由 + 熔断器
- ✅ 多轮对话记忆（Redis + Milvus）
- ✅ 对话持久化 + Trace 持久化（SQLite）
- ✅ RAG 管道 + Milvus Lite 持久化
- ✅ 中文嵌入模型切换（multilingual-MiniLM-L12-v2）
- ✅ RAG + 文档管理上传统一

</details>
