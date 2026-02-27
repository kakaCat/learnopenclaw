# s08: Heartbeat & Proactive Behavior (心跳与主动行为)

> "不只是回应, 而是主动关注" -- 从被动聊天到主动监控。

## At a Glance

```
  +--- HeartbeatRunner (background thread) -------+
  |  loop every 1s:                                |
  |    should_run()?                                |
  |      [1] enabled?        (HEARTBEAT.md exists)  |
  |      [2] interval?       (>= N seconds elapsed) |
  |      [3] active hours?   (09:00-22:00)          |
  |      [4] has content?    (skip empty headings)   |
  |      [5] main lane idle? (lock.acquire nowait)   |
  |      [6] not running?    (self.running == False)  |
  |    all pass -> acquire lock -> run agent          |
  +---------------------------------------------------+
            |                         |
            v                    (mutual exclusion)
     Agent(HEARTBEAT.md)              |
            |                         v
            v                    User Message
     +------+------+            (holds same lock)
     |             |
  HEARTBEAT_OK   Content
  (suppress)       |
                   v
              SHA-256 dedup
              (24h window)
                   |
                   v
              Output to user
```

- **What we build**: 后台线程让 Agent 定期检查是否有事需要主动汇报
- **Core mechanism**: 6 步 should_run 检查链 + HEARTBEAT_OK 静默信号 + SHA-256 去重
- **Design pattern**: 心跳让位于用户消息 (互斥锁), 只在安全时机运行

## The Problem

1. **完全被动**: s07 的 Agent 必须等用户说话才能响应。用户告诉 Agent "3 点前提交报告", Agent 不会主动在 2:50 提醒。
2. **凌晨打扰**: 没有时间窗口控制, 后台任务可能在凌晨 3 点给用户发消息。
3. **重复通知**: Agent 可能反复报告同一件事 -- "你有一个待办" 每隔 30 秒发一遍, 直到用户崩溃。

## How It Works

### 1. HEARTBEAT.md -- 心跳指令文件

和 SOUL.md 一样, HEARTBEAT.md 是一个 Markdown 文件, 定义心跳时 Agent 应该检查什么:

```md
# Heartbeat Instructions

Check the following and report ONLY if action is needed:

1. Review today's memory log for any unfinished tasks or pending items.
2. If the user mentioned a deadline or reminder, check if it is approaching.
3. If there are new daily memories, summarize any actionable items.

If nothing needs attention, respond with exactly: HEARTBEAT_OK
```

文件是否存在决定心跳是否启用。删除文件即关闭心跳, 创建文件即开启, 无需改代码。

**文件存在性 = 开关。非程序员也能控制心跳。**

### 2. 6 步 should_run 检查链

每秒检查一次, 全部 6 个条件通过才执行心跳:

```python
def should_run(self) -> tuple[bool, str]:
    if not self._is_enabled():
        return False, "disabled (no HEARTBEAT.md)"
    if not self._interval_elapsed():
        return False, "interval not elapsed"
    if not self._is_active_hours():
        return False, "outside active hours"
    if not self._heartbeat_has_content():
        return False, "HEARTBEAT.md has no actionable content"
    if not self._main_lane_idle():
        return False, "main lane busy (user message in progress)"
    if self.running:
        return False, "heartbeat already running"
    return True, "ok"
```

其中 `_heartbeat_has_content()` 会跳过纯 heading 和空 checkbox, 确保文件有真正的指令:

```python
def _heartbeat_has_content(self) -> bool:
    if not self.heartbeat_path.exists():
        return False
    content = self.heartbeat_path.read_text(encoding="utf-8")
    for line in content.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^#+(\s|$)", stripped):
            continue
        if re.match(r"^[-*+]\s*(\[[\sXx]?\]\s*)?$", stripped):
            continue
        return True
    return False
```

**每一步失败都返回具体原因, 方便调试: 不用猜为什么心跳没触发。**

### 3. Lane 互斥 -- 心跳让位于用户

心跳和用户消息共享同一把 `threading.Lock`。关键区别在于获取方式:

```python
# 心跳线程: 非阻塞获取, 失败就跳过
def _background_loop(self, agent_fn) -> None:
    while not self._stop_event.is_set():
        should, reason = self.should_run()
        if should:
            acquired = self._lock.acquire(blocking=False)
            if not acquired:
                self._stop_event.wait(1.0)
                continue
            try:
                self.running = True
                self.last_run = time.time()
                result = self.run_heartbeat_turn(agent_fn)
                if result:
                    with self._output_lock:
                        self._output_queue.append(result)
            finally:
                self.running = False
                self._lock.release()
        self._stop_event.wait(1.0)

# 主线程: 阻塞获取, 等心跳完成后立即进入
heartbeat._lock.acquire()
try:
    # 处理用户消息...
finally:
    heartbeat._lock.release()
```

**用户优先: 心跳非阻塞 (失败即跳过), 用户消息阻塞 (等心跳完成)。用户永远不需要等心跳。**

### 4. HEARTBEAT_OK -- 静默信号

Agent 认为没事可报时返回 `HEARTBEAT_OK`, 系统不输出给用户:

```python
def _strip_heartbeat_ok(self, text: str) -> tuple[bool, str]:
    stripped = text.strip()
    if not stripped:
        return True, ""
    without_token = stripped.replace(HEARTBEAT_OK_TOKEN, "").strip()
    # 移除后无实质内容或残留不超过 5 字符 -> 静默
    if not without_token or len(without_token) <= 5:
        return True, ""
    if HEARTBEAT_OK_TOKEN in stripped:
        return False, without_token
    return False, stripped
```

**HEARTBEAT_OK 让 Agent 自行判断 "是否有值得报告的事", 而不是每次心跳都打扰用户。**

### 5. SHA-256 去重 -- 24 小时窗口

即使 Agent 认为有事要报, 如果同样内容 24 小时内已发过, 也不再发送:

```python
def _content_hash(self, content: str) -> str:
    normalized = content.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

def is_duplicate(self, content: str) -> bool:
    h = self._content_hash(content)
    now = time.time()
    expired = [k for k, v in self.dedup_cache.items()
               if now - v > DEDUP_WINDOW_SECONDS]
    for k in expired:
        del self.dedup_cache[k]
    if h in self.dedup_cache:
        return True
    self.dedup_cache[h] = now
    return False
```

**哈希只占 16 字符, 归一化 (strip + lower) 后再哈希, 避免大小写/空格差异产生误判。**

### 6. 心跳执行全流程

一次完整的心跳: 加载指令 -> 构建 prompt -> 调用 Agent -> 静默检查 -> 去重检查 -> 输出:

```python
def run_heartbeat_turn(self, agent_fn) -> str | None:
    heartbeat_content = self.heartbeat_path.read_text(encoding="utf-8").strip()
    heartbeat_prompt = (
        "This is a scheduled heartbeat check. "
        "Follow the HEARTBEAT.md instructions below strictly.\n"
        "Do NOT infer or repeat old tasks from prior context.\n"
        "If nothing needs attention, respond with exactly: HEARTBEAT_OK\n\n"
        f"--- HEARTBEAT.md ---\n{heartbeat_content}\n--- end ---"
    )
    response_text = agent_fn(heartbeat_prompt)
    if not response_text:
        return None
    is_ok, cleaned = self._strip_heartbeat_ok(response_text)
    if is_ok:
        return None
    if self.is_duplicate(cleaned):
        return None
    return cleaned
```

心跳使用单轮无工具调用, 降低 token 消耗, 也避免心跳期间写入记忆等副作用。

**心跳是低成本探测: 简单提问, 简单回答, 不触发工具链。**

## What Changed from s07

| Component | s07 | s08 |
|-----------|-----|-----|
| 行为模式 | 被动 (等用户输入) | 主动 + 被动 (后台线程周期触发) |
| 配置文件 | SOUL.md + MEMORY.md | 增加 HEARTBEAT.md |
| 线程模型 | 单线程 | 主线程 + 后台心跳线程 |
| 并发控制 | 无 | threading.Lock 互斥 |
| 输出过滤 | 无 | HEARTBEAT_OK 静默 + SHA-256 去重 |
| 时间控制 | 无 | active_hours 活跃时段 |

**Key shift**: Agent 从 "等用户说话才动" 变成 "自己检查是否有事要报"。心跳系统是 OpenClaw 最具辨识度的特性之一。

## Design Decisions

**Why a 6-step chain instead of just a timer?**

纯定时器无法处理复杂约束: 用户正在聊天时不应打断, 凌晨不应发消息, 文件被删了不应运行。6 步链把所有前置条件显式列出, 任何一步失败都返回具体原因, 方便调试。

**Why HEARTBEAT_OK instead of empty string?**

LLM 不会返回完全空的响应。让模型返回一个明确的标记比期待它返回空更可靠。这也给了模型一个清晰的退出机制: 检查完没事就说 HEARTBEAT_OK, 不需要硬编无意义内容。

**Why SHA-256 content hash instead of time-based dedup?**

只靠时间去重会漏判: 同一件事在不同时间触发, 时间不同但内容相同。用内容哈希, 只要输出一样 (忽略大小写和空白), 就认为是重复。

**In production OpenClaw:** 心跳通过 `HeartbeatRunner` 在 `src/heartbeat/` 实现, should_run 检查链与本节完全对齐。生产版额外支持 cron 表达式定义触发时间, HEARTBEAT_OK 检测兼容 HTML/Markdown 包裹形式 (`<b>HEARTBEAT_OK</b>`), ackMaxChars 允许附带少量文字的 OK 也视为静默。互斥使用 CommandLane 的队列深度判断, 比简单互斥锁更精细。

## Try It

```sh
cd claw0
python agents/s08_heartbeat.py
```

默认心跳间隔 60 秒 (可通过 `HEARTBEAT_INTERVAL` 环境变量调整)。

先写入一条待办, 再观察心跳是否自动检测到:

```
You > Remember that I need to submit the report by 3pm tomorrow.
Assistant: I've saved that to memory...

(等待心跳触发)
[Heartbeat] Reminder: you need to submit the report by 3pm tomorrow.
```

查看心跳状态和手动触发:

```
You > /heartbeat
--- Heartbeat Status ---
  Enabled: True
  Active hours: True
  Interval: 60s
  Last run: 45s ago
  Next in: ~15s
  Should run: False (interval not elapsed)
  Dedup cache: 1 entries

You > /trigger
[Heartbeat] Your memory log shows a pending task...
```
