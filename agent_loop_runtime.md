# 量化投研 Agent Loop Runtime 架构设计指南

> **用途说明**：本文基于量化公司 Agent 开发工程师 35 分架构设计真题整理，覆盖生产级 Agent Runtime 的 7 大核心工程模块。后续在阅读开源 Agent 框架（如 LangGraph、Temporal + LLM、自研 Runner）或上手公司内部项目代码时，可按本文模块逐一对照排查实现细节。

---

## 一、 整体架构与 7 大核心模块

在真实项目中，Agent 的核心并不是“调一次大模型 API”，而是外层负责调度、状态持久化、容错与安全护栏的 **Runtime（Harness）**。

| 核心模块 | 核心职责 | 看代码时重点找什么（工程映射） |
| :--- | :--- | :--- |
| **1. Loop Controller** | 无状态 Worker 集群，拉取可执行 `run`，组装上下文，驱动“决策→执行→观察”状态机流转与预算检查 | `runner.py` / `engine.py` / `worker.py` 中的主循环与任务消费入口 |
| **2. 状态存储 (State Store)** | 关系型 DB（PostgreSQL/MySQL）持久化 `runs`、`steps`、`tool_invocations`、`approvals`，作为唯一事实源（SSOT）；大对象（代码输出、回测报告）落对象存储，DB 仅存 URI 与哈希 | ORM Model / SQL Schema 定义、Checkpoint 读写接口 |
| **3. 模型调用模块 (LLM Client)** | 封装模型服务调用、超时重试、严格 JSON Schema 校验与 Token 计费统计 | `llm_client.py`、Structured Output / Pydantic 校验层 |
| **4. 工具调用模块 (Tool Executor)** | 对接 Tool Gateway，处理同步直连、异步投递、幂等键生成、结果清洗与字节截断 | `tool_executor.py`、MCP Client、同步/异步分发器 |
| **5. 消息队列 (Message Queue)** | 采用至少一次投递（At-Least-Once）队列解耦 Loop 推进事件与长耗时异步工具回调（如 10 分钟+ 回测） | Kafka / RabbitMQ / Redis Streams 的 Producer 与 Consumer |
| **6. 权限策略模块 (Policy Engine)** | 确定性规则引擎：校验用户 RBAC 权限、工具黑/白名单（硬拦截实盘下单）、参数边界与 `data_snapshot_id` 范围，决定是否触发人工审批 | `policy.py` / `guardrails.py` / 审批拦截中间件 |
| **7. Trace 模块** | 基于 OpenTelemetry 记录全链路 `run_id / step_id / span_id`，落盘模型输入输出、工具参数结果、状态变更与资源消耗 | Tracing 中间件、结构化日志与指标埋点 |

---

## 二、 Agent Loop 核心流程与伪代码

**完整生命周期**：
创建 `run`（绑定不可变 `as_of` 与 `data_snapshot_id`） $\rightarrow$ 入队触发 Worker $\rightarrow$ 抢占租约并加载最新状态 $\rightarrow$ 预算与终止前置检查 $\rightarrow$ 组装上下文调用模型 $\rightarrow$ Schema 校验动作类型（`TOOL_CALL` / `FINAL` / `REQUEST_APPROVAL` / `ABORT`） $\rightarrow$ 分发执行 $\rightarrow$ 写入观察结果与 Checkpoint $\rightarrow$ 推进下一轮循环。

```python
def advance_run(run_id: str):
    # 1. 并发互斥：保证同一时刻最多只有一个 Worker 推进该 run
    if not acquire_run_lease(run_id, worker_id, ttl=30):
        return

    run = db.load_run(run_id)
    if run.status != "RUNNING":
        return

    # 2. 确定性预算检查（max_steps / max_model_tokens / max_tool_calls / max_wall_time）
    if exceed_budget(run):
        db.transition_run(run_id, "TERMINATED_BUDGET")
        return

    # 3. 决策先落盘（Checkpoint），再执行动作（防止崩溃后重复调用模型）
    step = db.create_or_load_pending_step(run_id, run.current_step)
    if step.status == "PLANNING":
        action = llm_module.decide(build_context(run, step))  # 含 Schema 校验与 Token 记账
        db.save_step_action(step.id, action, next_status="DECIDED")
    else:
        action = step.action  # 崩溃恢复：直接复用已落盘的决策

    # 4. 按动作类型分发
    if action.type == "TOOL_CALL":
        policy = policy_engine.check(run.user_id, action, run.as_of, run.data_snapshot_id)
        if policy.denied:
            db.append_observation(step.id, error="PERMISSION_DENIED")
            enqueue_advance(run_id)
        elif policy.need_approval:
            db.transition_run(run_id, "WAITING_APPROVAL", pending_step=step.id)
        else:
            idem_key = make_idempotency_key(run_id, step.id, step.attempt_no, action)
            if is_sync_tool(action.tool_name):
                obs = tool_module.call_sync(action, idempotency_key=idem_key)
                db.commit_observation_and_advance_step(run_id, step.id, obs)
                enqueue_advance(run_id)
            else:
                # 异步长耗时工具：投递后挂起 Run，释放 Worker
                tool_module.submit_async(action, idempotency_key=idem_key)
                db.transition_run(run_id, "WAITING_TOOL")

    elif action.type == "FINAL":
        # 确定性校验：所有 evidence_refs 必须真实存在于本 run 的历史工具结果中
        if verify_evidence_refs(run_id, action.evidence_refs):
            db.transition_run(run_id, "COMPLETED", final_answer=action)
        else:
            db.append_observation(step.id, error="INVALID_EVIDENCE_REF")
            enqueue_advance(run_id)

    elif action.type == "REQUEST_APPROVAL":
        db.transition_run(run_id, "WAITING_APPROVAL")

    elif action.type == "ABORT":
        db.transition_run(run_id, "ABORTED", reason=action.reason)
```

---

## 三、 状态机设计与并发控制

### 1. 两级状态机
*   **Run 级状态**：`CREATED` $\rightarrow$ `RUNNING` $\leftrightarrow$ `WAITING_TOOL` / `WAITING_APPROVAL` / `PAUSED` $\rightarrow$ 终态（`COMPLETED` / `FAILED` / `ABORTED` / `CANCELLED` / `TERMINATED_BUDGET`）。
*   **Step 级状态**：`PLANNING` $\rightarrow$ `DECIDED` $\rightarrow$ `POLICY_CHECKED` $\rightarrow$ `TOOL_DISPATCHED` $\rightarrow$ `OBSERVED`（或 `FAILED`）。

### 2. 三类操作如何改变 Run 状态
*   **同步工具**：Run 保持 `RUNNING`，在当前 Worker 内短暂等待返回后直接写回观察并推进 `current_step + 1`。
*   **异步工具（10 分钟+）**：Run 切换为 `WAITING_TOOL` 并释放 Worker；待 MQ 收到回调后将 Run 改回 `RUNNING` 并重新入队。
*   **人工审批**：Run 切换为 `WAITING_APPROVAL` 挂起；审批通过后恢复 `RUNNING` 执行该动作，拒绝则将拒绝原因作为 Observation 喂回模型改道。

### 3. 防双 Worker 同时推进（核心取舍）
*   **方案**：**Redis 分布式租约（带 Fencing Token）+ 数据库乐观锁（CAS）**。
*   **DB 兜底 SQL**：`UPDATE runs SET version = version + 1 WHERE run_id = ? AND version = ?`。
*   **取舍说明**：仅靠 Redis 锁可能因 Worker GC 停顿导致锁过期、引发脑裂；必须以数据库乐观锁作为最终强一致兜底。

---

## 四、 幂等与故障恢复（4 种极端崩溃场景）

### 1. 工具调用幂等键设计（严禁使用随机 UUID）
```python
idempotency_key = f"{run_id}:{step_id}:{attempt_no}:{tool_name}:{sha256(canonical_json(arguments))}"
```
*   **规则**：基础设施故障重试时 `attempt_no` **保持不变**（保证命中下游幂等缓存）；真正逻辑重跑时 `attempt_no` **递增**。

### 2. 四种故障场景的精确处理
1.  **模型已生成 `TOOL_CALL`，但 Runtime 发送前崩溃**：
    *   因决策已先落盘 DB（`DECIDED`），恢复后 Worker 发现已有决策但无结果，**直接用原决策和相同幂等键补发工具请求，不重复调模型**。
2.  **工具已执行成功，但 Runtime 没收到结果**：
    *   超时后 Worker 携带**相同幂等键**重试或反查；Tool Gateway 查幂等表发现该键已成功，直接返回缓存结果，**工具底层不重复执行**。
3.  **同一个工具结果被重复回调 / 旧结果在重试后才到达**：
    *   DB 对 `(run_id, step_id, attempt_no)` 建唯一约束。重复回调按幂等直接 ACK 丢弃；若回调的 `attempt_no` 小于当前步最新 `attempt_no`（或该步已 `OBSERVED`），判定为过期回调直接 ACK 丢弃。
4.  **Runtime 写入观察结果后、启动下一轮循环前崩溃**：
    *   采用 **Transactional Outbox（事务发件箱）**：在同一个 DB 事务里写入 `OBSERVED` 状态和一条待推进事件记录，后台中继扫描器确保崩溃恢复后必将 `run_id` 重新投递进队列。

---

## 五、 循环终止与预算控制

### 1. 四维硬预算与软水位优雅降级
*   在每次调模型和调工具前，由确定性代码检查 `max_steps`、`max_model_tokens`、`max_tool_calls`、`max_wall_time`。
*   **工程最佳实践**：设置 **80% 软水位**（撤销非必要工具权限，提示模型立即基于现有证据输出阶段性 `FINAL` 结论）与 **100% 硬水位**（强制终止并返回已落盘证据）。

### 2. 识别重复动作、无进展循环与无效反思
*   **重复动作**：对规范化 `(tool_name, args_hash)` 建滑动窗口，拦截连续 2~3 次相同调用及 `A -> B -> A -> B` 乒乓震荡。
*   **无进展 / 无效反思**：连续 $N$ 步未产出新的 `evidence_id` 且报错签名重复，先注入强提示要求切换策略，仍无改善则强制熔断。

### 3. 严格区分三种恢复行为
*   **重新调用模型**：用于模型输出不合法 Schema、引用不存在的 `evidence_refs`、或工具返回参数语义错误。
*   **重试同一工具调用**：仅用于网络超时、HTTP 429/5xx 等**瞬时基础设施故障**（指数退避 + 相同幂等键，**不消耗模型步数**）。
*   **放弃当前计划并重新规划**：用于工具确定性业务失败（数据缺失）、审批被拒或触发无进展熔断。

---

## 六、 安全与人工审批

1.  **三层确定性校验**：
    *   **工具权限**：RBAC 校验用户角色 + 硬编码黑名单彻底禁止实盘交易/下单工具；
    *   **参数校验**：Pydantic / JSON Schema 强校验类型与取值范围；
    *   **数据访问范围**：Runtime 强制向所有查数工具注入 `run` 绑定的 `as_of` 与 `data_snapshot_id`，严防未来函数与跨租户越权。
2.  **防御工具结果中的提示词注入（Indirect Prompt Injection）**：
    *   将工具输出视为**不可信数据**，用明确标签（如 `<untrusted_tool_output>...</untrusted_tool_output>`）包裹后放入 `role: "tool"` 消息，并在系统指令中声明绝不执行数据区指令；对文本做长度截断与模式清洗；最关键的是所有高危动作必须过确定性 Policy Engine 与人工审批。
3.  **必须由确定性程序完成的判断（绝不交给模型）**：
    *   四维预算上限、实盘交易禁止、用户权限与 `as_of` 时点约束、是否触发人工审批、幂等去重与过期回调丢弃、`FINAL` 动作中 `evidence_refs` 的真实存在性校验。

---

## 七、 可观测性、评测与关键设计取舍

### 1. 核心 Trace 字段与监控指标
*   **Trace 字段**：`trace_id, run_id, step_id, attempt_no, user_id, as_of, data_snapshot_id, model_version, prompt_tokens, completion_tokens, tool_name, idempotency_key, latency_ms, state_from, state_to, error_code, artifact_uri`。
*   **监控指标**：任务成功率、P95 端到端耗时、工具超时/报错率、死循环熔断率、单次 Run 平均 Token 成本、人工审批等待时长。

### 2. 六大维度评测体系
基于固定 `data_snapshot_id` 的离线回放集与线上抽检：
*   **任务成功率**（含稳定性指标 `pass^k`）、**平均步骤数**、**工具调用正确率**（Schema 合规率 + 参数准确率）、**循环率**、**恢复成功率**（混沌工程注入崩溃与重复回调后的最终一致率）、**Token 成本**、以及**最终结论的证据完整性**（自动校验 `evidence_refs` 100% 真实存在 + LLM-as-a-Judge 核查结论是否被证据严格支撑）。

### 3. 核心设计取舍（面试/笔试高分要点）
1.  **强一致落盘 vs. 极致低延迟**：每步决策先写 DB 再调工具（略增毫秒级写库延迟），换取崩溃不丢状态、不重复扣费与金融级可审计性。
2.  **同步直连 vs. 异步回调分离**：短工具同步跑省去 MQ 往返开销，长工具（10 分钟+）异步释放 Worker 避免占满连接池。
3.  **确定性护栏 vs. 模型自主性**：将权限、预算、时间快照和证据存在性全部下沉到确定性代码，宁可牺牲局部灵活性，也要杜绝实盘越权与未来函数泄露。