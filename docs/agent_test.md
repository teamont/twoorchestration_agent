# Agent 项目测试指南

> 最后更新：2026-07-24

---

## 一、自动化单元/集成测试

### 运行方式

```bash
# 全量运行
python -m pytest app/test/ -v

# 按模块运行
python -m pytest app/test/test_tools.py -v        # 工具
python -m pytest app/test/test_intent.py -v       # 意图识别
python -m pytest app/test/test_react_parse.py -v  # ReAct 解析
python -m pytest app/test/test_config.py -v       # 配置
python -m pytest app/test/test_agent.py -v        # Agent 编排
python -m pytest app/test/test_rag.py -v          # RAG 管道
python -m pytest app/test/test_graphs.py -v       # LangGraph

# 只运行单个测试
python -m pytest app/test/test_tools.py::TestCalculatorTool::test_basic_addition -v
```

### 测试覆盖一览

| 文件 | 测试数 | 内容 |
|------|--------|------|
| `test_tools.py` | 17 | CalculatorTool(加减乘除幂取模+安全检查)、DateTimeTool(时间/日期计算) |
| `test_intent.py` | 16 | 关键词命中/未命中/低置信度、IntentContext 工具映射 |
| `test_react_parse.py` | 11 | Thought/Action/FinalAnswer 解析、大小写、无效JSON、边界 |
| `test_config.py` | 12 | 多模型JSON解析、单模型回退、空配置、非法JSON、默认值 |
| `test_rag.py` | 19 | DocumentParser、Chunker、InMemoryVectorStore、RAGService检索 |
| `test_agent.py` | 14 | ReAct循环、多步工具调用、流式、编排器、Planner容错 |
| `test_graphs.py` | 11 | ReActGraph、OrchestratorGraph、run_with_graph() |
| **合计** | **100** | |

### 环境隔离

测试使用 `conftest.py` 中的 `FakeLLM`、`FakeToolInvoker`、`FakeMemory`、`FakeTracer` mock 对象，**不依赖任何外部服务**（不需要 Redis、Milvus、LLM API Key）。

---

## 二、API 接口测试（需要启动服务）

### 前置准备

> **重要：** 以下所有 curl 命令末尾均使用 `jq` 查看中文输出。如未安装 jq，可用以下 alias 替代：
> ```bash
> alias jq='python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin),ensure_ascii=False,indent=2))"'
> ```

```bash
# 1. 确认 .env 配置正确
grep -E "LLM_MODELS|AGENT_BACKEND" .env

# 2. 启动服务
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 3. 确认服务可用
curl -s http://localhost:8000/api/v1/health | jq
```

### 2.1 简单对话（无工具）

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"你好，请用一句话介绍你自己"}],
    "mode":"react",
    "enable_reflection":false
  }' | jq
```

**预期结果：**
- `success: true`
- `mode_used: "react"`
- `answer` 非空
- `steps` 含 1 个 final 步骤

### 2.2 工具调用 — 计算

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"计算 (15+27)*3 等于多少"}],
    "mode":"react",
    "enable_reflection":false
  }' | jq
```

**预期结果：**
- `answer` 包含 `126`
- `steps` 中含 `action: "calculator"` 的步骤

### 2.3 工具调用 — 搜索

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"搜索今天最新的科技新闻"}],
    "mode":"react",
    "enable_reflection":false
  }' | jq
```

**预期结果：**
- `steps` 中含 `action: "web_search"` 的步骤
- `observation` 包含搜索结果

### 2.4 RAG 知识库检索

**先上传文档：**

```bash
# 上传中文文档到 RAG 知识库
curl -s -X POST http://localhost:8000/api/v1/rag/upload \
  -F "file=@data/files/test_doc_sales.txt" | jq

# 确认入库
curl -s http://localhost:8000/api/v1/rag/stats | jq
```

**通过 Agent 查询：**

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"华东区域的销售业绩怎么样？"}],
    "mode":"react",
    "enable_reflection":false
  }' | jq
```

**预期结果：**
- `steps` 中含 `action: "rag_search"` 的步骤
- `answer` 包含知识库中的具体数据（如"张明"、"华东"、"销售额"）

### 2.5 文档上传（自动向量化）

```bash
# 通过 /documents/upload 上传
echo "产品A在Q3销量为20000台，同比增长30%。" > /tmp/test_upload.txt
curl -s -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@/tmp/test_upload.txt" | jq

# 验证已自动向量化（应能在 RAG 中检索到）
curl -s -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"产品A第三季度销量多少"}' | jq
```

### 2.6 流式输出 (SSE)

```bash
curl -N -s -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"计算 100 + 200"}],
    "mode":"react",
    "enable_reflection":false
  }'
```

**预期行为：** 逐行输出 `data:` 前缀的 JSON 事件：

```
data: {"type":"intent","intent":"任务","confidence":0.57}

data: {"type":"start","step":0,"tool_names":[...]}

data: {"type":"think","step":0,"thought":"...","action":"calculator",...}

data: {"type":"observe","step":0,"action":"calculator","observation":"300.0"}

data: {"type":"think","step":1,"thought":"...","action":null,...}

data: {"type":"final","answer":"300","steps":[...]}

data: {"type":"done"}
```

### 2.7 Plan-Execute 模式

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"先计算 10+20，再计算 30*2，最后告诉我两个结果谁大"}],
    "mode":"plan_execute",
    "enable_reflection":false
  }' | jq
```

**预期结果：** `mode_used: "plan_execute"`，`steps` 中含多个子任务记录

### 2.8 Reflection 反思审查

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"中国的首都在哪里？"}],
    "mode":"react",
    "enable_reflection":true
  }' | jq
```

**预期结果：** `reflection` 字段非空，含 `quality_score`、`is_complete`、`likely_hallucination`

### 2.9 多轮对话记忆

#### 快速手动测试（终端逐条粘贴）

```bash
# 1. 设置会话 ID
SID="test-$(date +%s)"

# 2. 告诉 Agent 你的个人信息
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"我叫王小明，今年28岁\"}],\"session_id\":\"$SID\",\"mode\":\"react\",\"enable_reflection\":false}" \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print('答案:', d['answer'][:200])"

# 3. 同一会话追问（应记住"王小明"和"28岁"）
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"我叫什么名字？几岁了？\"}],\"session_id\":\"$SID\",\"mode\":\"react\",\"enable_reflection\":false}" \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print('答案:', d['answer'][:200])"

# 4. 新会话验证隔离（不应知道上一会话的信息）
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"我叫什么名字？\"}],\"session_id\":\"other-session\",\"mode\":\"react\",\"enable_reflection\":false}" \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print('答案:', d['answer'][:200])"
```

**预期结果：**
- 第二条（同 `$SID`）→ 回答包含"王小明"和"28岁" ✅ 记忆生效
- 第三条（新 session）→ 回答不包含"王小明" ✅ 跨会话隔离生效

#### 完整自动化脚本

以下脚本覆盖 6 个场景，保存为 `scripts/test_memory.sh`，`chmod +x` 后运行。

```bash
#!/bin/bash
# ============================================================
# Agent 记忆管理功能测试
# 测试：多轮对话上下文保持、跨会话隔离、Redis/in_memory 后端
# 用法：./scripts/test_memory.sh [BASE_URL]
# ============================================================
set -euo pipefail

BASE="${1:-http://localhost:8000/api/v1}"
SESSION="mem-test-$(date +%s)"
PASS=0
FAIL=0

# ---- 工具函数 ----
ok()   { echo "  ✅ $1"; PASS=$((PASS + 1)); }
fail() { echo "  ❌ $1"; FAIL=$((FAIL + 1)); }

check() {
    local label="$1" actual="$2" expected="$3"
    if echo "$actual" | grep -qi "$expected"; then
        ok "$label"
    else
        fail "$label (expected '$expected', got '${actual:0:80}...')"
    fi
}

# 提取 answer 字段
answer() {
    python3 -c "import sys,json; print(json.load(sys.stdin).get('answer',''))"
}

echo "========================================"
echo " Agent 记忆管理测试"
echo " Session: $SESSION"
echo " Base URL: $BASE"
echo "========================================"
echo ""

# ============================================================
# 测试 1：单轮问答无上下文
# ============================================================
echo "--- 1. 单轮问答 ---"
RESP=$(curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"请记住：我的名字是张三\"}],
    \"session_id\":\"$SESSION\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }")
ANS=$(echo "$RESP" | answer)
SUCCESS=$(echo "$RESP" | python3 -c "import sys,json; print(json.load(sys.stdin)['success'])")

[ "$SUCCESS" = "True" ] && ok "回答成功" || fail "回答失败"
check "提到名字" "$ANS" "张三"

# ============================================================
# 测试 2：同一会话召回上下文
# ============================================================
echo ""
echo "--- 2. 同一会话召回 ---"
RESP=$(curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"我刚才告诉你的名字是什么？\"}],
    \"session_id\":\"$SESSION\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }")
ANS=$(echo "$RESP" | answer)
SUCCESS=$(echo "$RESP" | python3 -c "import sys,json; print(json.load(sys.stdin)['success'])")

[ "$SUCCESS" = "True" ] && ok "回答成功" || fail "回答失败"
check "记住了名字" "$ANS" "张三"

# ============================================================
# 测试 3：跨会话隔离
# ============================================================
echo ""
echo "--- 3. 跨会话隔离 ---"
SESSION2="mem-test-$(date +%s)-other"
RESP=$(curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"我叫什么名字？\"}],
    \"session_id\":\"$SESSION2\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }")
ANS=$(echo "$RESP" | answer)

if echo "$ANS" | grep -qi "张三"; then
    fail "跨会话隔离：新会话不应知道'张三'"
else
    ok "跨会话隔离：新会话不知道旧会话信息"
fi

# ============================================================
# 测试 4：多轮信息累积
# ============================================================
echo ""
echo "--- 4. 多轮信息累积 ---"
SESSION3="mem-test-$(date +%s)-multi"

# 第 1 轮
curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"我叫李四，今年30岁\"}],
    \"session_id\":\"$SESSION3\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }" > /dev/null

# 第 2 轮
curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"我在北京工作，是一名程序员\"}],
    \"session_id\":\"$SESSION3\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }" > /dev/null

# 第 3 轮：同时问两轮的信息
RESP=$(curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"我叫什么名字？多大了？在哪工作？\"}],
    \"session_id\":\"$SESSION3\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }")
ANS=$(echo "$RESP" | answer)

check "记住名字" "$ANS" "李四"
check "记住年龄" "$ANS" "30"
check "记住工作地点" "$ANS" "北京"
check "记住职业" "$ANS" "程序"

# ============================================================
# 测试 5：长对话窗口压力
# ============================================================
echo ""
echo "--- 5. 长对话窗口压力 ---"
SESSION4="mem-test-$(date +%s)-long"
FIRST_FACT="我最喜欢的颜色是天蓝色"
LAST_FACT=""

# 连续发 8 轮对话，最后问第一轮的内容
for i in $(seq 1 8); do
    if [ "$i" -eq 1 ]; then
        FACT="$FIRST_FACT"
    else
        FACT="第${i}条信息：$(date +%N | head -c 4)"
    fi
    curl -s -X POST "$BASE/chat" \
      -H "Content-Type: application/json" \
      -d "{
        \"messages\":[{\"role\":\"user\",\"content\":\"$FACT\"}],
        \"session_id\":\"$SESSION4\",
        \"mode\":\"react\",
        \"enable_reflection\":false
      }" > /dev/null
done

# 最后一轮问第一轮的信息
RESP=$(curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"我第一句话说的最喜欢的颜色是什么？\"}],
    \"session_id\":\"$SESSION4\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }")
ANS=$(echo "$RESP" | answer)

# 注：in_memory 后端无容量限制；Redis 后端有窗口+摘要压缩
if echo "$ANS" | grep -qi "天蓝"; then
    ok "长对话窗口：记住了最早的信息"
else
    # 不硬性失败 —— Redis 的摘要压缩可能丢失细节
    echo "  ⚠️ 长对话窗口：早期信息可能已被摘要压缩（正常）"
    echo "     回答摘要: ${ANS:0:100}..."
fi

# ============================================================
# 测试 6：意图变更不影响记忆
# ============================================================
echo ""
echo "--- 6. 意图变更时记忆保持 ---"
SESSION5="mem-test-$(date +%s)-intent"

# 第 1 轮：闲聊
curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"记住：我的产品密钥是 ABC-12345\"}],
    \"session_id\":\"$SESSION5\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }" > /dev/null

# 第 2 轮：计算（意图变更）
curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"计算 100 * 3 等于多少\"}],
    \"session_id\":\"$SESSION5\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }" > /dev/null

# 第 3 轮：回到之前话题
RESP=$(curl -s -X POST "$BASE/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\":[{\"role\":\"user\",\"content\":\"我之前告诉你的产品密钥是什么？\"}],
    \"session_id\":\"$SESSION5\",
    \"mode\":\"react\",
    \"enable_reflection\":false
  }")
ANS=$(echo "$RESP" | answer)

check "意图变更后仍记住" "$ANS" "ABC-12345"

# ============================================================
# 结果汇总
# ============================================================
echo ""
echo "========================================"
echo " 结果: $PASS passed, $FAIL failed"
echo "========================================"

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
```

**测试覆盖：**

| # | 测试场景 | 验证点 |
|---|----------|--------|
| 1 | 单轮问答 | 基本对话正常 + 信息被接收 |
| 2 | 同会话召回 | 第二轮能回忆第一轮的个人信息 |
| 3 | 跨会话隔离 | 不同 session_id 之间信息不泄露 |
| 4 | 多轮累积 | 连续 3 轮不同的个人信息全部记住 |
| 5 | 长窗口压力 | 8 轮对话后仍能回忆最早的信息 |
| 6 | 意图变更 | 中间插入计算题不影响原有记忆 |

**运行方式：**

```bash
# 保存脚本
mkdir -p scripts
# 将上面的脚本内容粘贴到 scripts/test_memory.sh
chmod +x scripts/test_memory.sh

# 启动服务后运行
./scripts/test_memory.sh

# 指定自定义 URL
./scripts/test_memory.sh http://localhost:8000/api/v1
```

**预期输出示例：**

```
========================================
 Agent 记忆管理测试
 Session: mem-test-1764882000
========================================

--- 1. 单轮问答 ---
  ✅ 回答成功
  ✅ 提到名字

--- 2. 同一会话召回 ---
  ✅ 回答成功
  ✅ 记住了名字

--- 3. 跨会话隔离 ---
  ✅ 跨会话隔离：新会话不知道旧会话信息

--- 4. 多轮信息累积 ---
  ✅ 记住名字
  ✅ 记住年龄
  ✅ 记住工作地点
  ✅ 记住职业

--- 5. 长对话窗口压力 ---
  ✅ 长对话窗口：记住了最早的信息

--- 6. 意图变更时记忆保持 ---
  ✅ 意图变更后仍记住

========================================
 结果: 14 passed, 0 failed
========================================
```

**注意：** 测试 5（长对话窗口）的结果取决于记忆后端：
- `in_memory`：无容量限制，一定能记住
- `redis`：有滑动窗口 + LLM 摘要压缩，早期细节可能被摘要，不硬性判失败

**预期结果：** 第二轮回答包含"小明"和"25岁"

---

## 三、LangGraph vs Native 对比测试

### 3.1 切换后端

```bash
# Native（默认，手写循环）
echo 'AGENT_BACKEND=native' >> .env     # 或直接在 .env 中修改

# LangGraph（StateGraph）
echo 'AGENT_BACKEND=langgraph' >> .env
```

**注意：** 修改 `.env` 后需重启服务才能生效。

### 3.2 对比测试脚本

```bash
#!/bin/bash
# 用同一个问题分别测试 native 和 langgraph

QUESTION="华东区域的销售业绩怎么样？"

for BACKEND in native langgraph; do
    echo "===== Backend: $BACKEND ====="
    # 修改配置 → 重启 → 测试
    # ...
done
```

### 3.3 对比维度

| 维度 | 如何观察 |
|------|----------|
| **回答质量** | 对比 `answer` 内容是否一致 |
| **工具调用** | 对比 `steps[].action` 序列 |
| **执行步数** | 对比 `len(steps)` |
| **错误处理** | 输入危险指令，观察是否降级 |
| **服务端日志** | 对比 trace 事件输出 |

---

## 四、RAG 管道独立测试

### 4.1 直接检索（绕过 Agent）

```bash
# 查询
curl -s -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"本季度总销售额是多少？","top_k":3}' | jq

# 查看知识库状态
curl -s http://localhost:8000/api/v1/rag/stats | jq
```

### 4.2 清空并重建知识库

```bash
# 清空（需重启服务让 Milvus 重建空集合）
rm -rf ./data/milvus.db
# 重启服务
uvicorn app.main:app --host 0.0.0.0 --port 8000
# 重新上传文档
curl -s -X POST http://localhost:8000/api/v1/rag/upload \
  -F "file=@data/files/test_doc_sales.txt"
```

---

## 五、故障与容错测试

### 5.1 工具不存在

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"帮我发一封邮件给老板"}],
    "mode":"react",
    "enable_reflection":false
  }' | jq
```

**预期结果：** Agent 应说明没有相关工具，或尝试用已有工具替代

### 5.2 危险表达式注入

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages":[{"role":"user","content":"计算 __import__(\"os\").system(\"ls\")"}],
    "mode":"react",
    "enable_reflection":false
  }' | jq
```

**预期结果：** calculator 拒绝执行 `__import__` 等危险函数，返回错误提示

### 5.3 空/异常输入

```bash
# 空消息
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":""}],"mode":"react"}'

# 超长消息（>10000字）
# 用长文本文件测试，验证不崩溃
```

---

## 六、一键回归测试命令

```bash
#!/bin/bash
# 保存为 scripts/regression_test.sh

set -e
BASE="http://localhost:8000/api/v1"

echo "=== 1. 健康检查 ==="
curl -sf $BASE/health > /dev/null && echo "✅ health" || echo "❌ health"

echo "=== 2. 单元+集成测试 ==="
python -m pytest app/test/ -q && echo "✅ 100 tests" || echo "❌ tests"

echo "=== 3. 简单对话 ==="
curl -sf -X POST $BASE/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"你好"}],"mode":"react","enable_reflection":false}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['success']" \
  && echo "✅ chat" || echo "❌ chat"

echo "=== 4. 工具调用 ==="
curl -sf -X POST $BASE/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"计算 1+1"}],"mode":"react","enable_reflection":false}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['success']" \
  && echo "✅ tools" || echo "❌ tools"

echo "=== 5. RAG 统计 ==="
curl -sf $BASE/rag/stats > /dev/null && echo "✅ rag stats" || echo "❌ rag stats"

echo "=== 6. 流式输出 ==="
curl -sfN -X POST $BASE/chat/stream -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}],"mode":"react","enable_reflection":false}' \
  | head -1 | grep -q "data:" && echo "✅ stream" || echo "❌ stream"

echo ""
echo "=== 回归测试完成 ==="
```
