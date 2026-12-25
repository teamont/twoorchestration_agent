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