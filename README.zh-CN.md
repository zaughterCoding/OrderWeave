<div align="center">

<img src="assets/logo.svg" alt="OrderWeave logo" width="120" height="120">

# OrderWeave

**基于 LangGraph 与 MCP 的有状态多 Agent 零售客服，写操作经两阶段确认后由服务端执行。**

[English](README.md) · 简体中文

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1.2.16-1C3C3C?logo=langchain&logoColor=white">
  <img alt="MCP" src="https://img.shields.io/badge/MCP-1.12.4-000000?logo=anthropic&logoColor=white">
  <img alt="Anthropic SDK" src="https://img.shields.io/badge/Anthropic_SDK-0.40.0-D97757?logo=anthropic&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115.5-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React-18.3-61DAFB?logo=react&logoColor=black">
  <img alt="Pydantic" src="https://img.shields.io/badge/Pydantic-2.10.3-E92063?logo=pydantic&logoColor=white">
  <br>
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-checkpoints-003B57?logo=sqlite&logoColor=white">
  <img alt="ChromaDB" src="https://img.shields.io/badge/ChromaDB-0.5.23-FF6446">
  <img alt="Redis" src="https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white">
  <img alt="Prometheus" src="https://img.shields.io/badge/Prometheus_client-0.21.1-E6522C?logo=prometheus&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/uv-locked-DE5FE9?logo=uv&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-514_passed-2ea44f">
  <br>
  <img alt="tau2-bench retail pass^1" src="https://img.shields.io/badge/%CF%84%C2%B2--bench_retail-pass%5E1_0.822-22c55e">
  <img alt="Unconfirmed writes" src="https://img.shields.io/badge/unconfirmed_writes-0%2F503-22c55e">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
</p>

[亮点](#-亮点) ·
[评测结果](#-评测结果) ·
[架构](#%EF%B8%8F-架构) ·
[快速开始](#-快速开始) ·
[Web 控制台](#%EF%B8%8F-web-控制台) ·
[配置](#%EF%B8%8F-配置) ·
[复现评测](#-复现评测)

<br>

<img src="assets/console-demo.gif" alt="OrderWeave Web 控制台：一条确认消息取消订单，链路点亮 LangGraph 路径，数据库中订单由 pending 变为 cancelled" width="100%">

<sub><a href="#%EF%B8%8F-web-控制台">Web 控制台</a>中的一次输入：链路实时走过 LangGraph 工作图，数据库中订单由 <code>pending</code> 变为 <code>cancelled</code> 并记入退款，每次模型调用都可展开查看 prompt 与费用。（真实 DeepSeek 运行，等待时间已压缩。）</sub>

</div>

---

## 📖 简介

OrderWeave 是一个真正**办理订单**、而不只是回答问题的电商客服 Agent。它完整走完一次多轮对话：理解需求 → 核验身份 → 读取用户名下订单 → 展示服务端生成的完整待确认详情 → 等用户在**后续消息**中确认 → 经服务端校验后执行。

支持 [τ²-bench](https://github.com/sierra-research/tau2-bench) retail 领域全部七类写操作：

| 订单状态 | 操作 |
| --- | --- |
| 待处理订单 | 取消 · 修改商品 · 修改收货地址 · 修改支付方式 |
| 已送达订单 | 退货 · 换货 |
| 账户 | 修改默认地址 |

在 τ²-bench retail 全量（114 题 × 3 次）上 **pass^1 达到 0.822**，执行 **503 次写入，未确认写入 0、重复写入 0**。

内置 [Web 控制台](#%EF%B8%8F-web-控制台) 实时展示每一轮：对话本身、沙箱数据库逐字段的变化，以及 Agent 在工作图中的路径和每一步的中间结果。

> [!NOTE]
> 本项目面向研究、学习与本地演示。订单来自使用者自行准备的虚构沙箱；“已申请退货”不等于真实退款，转人工仅为模拟记录。

## ✨ 亮点

- **🔐 服务端强制的两阶段写入与确定性校验**：任一写工具的首次调用只生成并展示带确定性计数与财务汇总的待确认详情；用户在后续消息确认后，相同调用才会执行。结构化分类器依据真实用户消息细分为 `unconditional_approve`、`param_change`、`explicit_reject`、`conditional_approve`、`clarification_question`；执行时复核展示状态、参数一致、数据指纹与一次性 `op_id`。支付语义作用域隔离将独立 `modify_payment` 目标与差价/退款目的地附属参数解耦；模型输出、摘要、客户端 `user_id` 与意图标签均不能授权写入。
- **🧵 可恢复的 LangGraph 流程与幂等事务**：SQLite checkpoint 配合 Interrupt/Resume 支持跨轮次与跨服务重启等待确认；参数变更仅精准作废对应待确认项；`action_operations` 唯一约束与乐观版本校验防止重复写和脏写，未知结果绝不盲目重放。
- **🔁 语义活锁检测与分级执行治理**：基于剥离随机 `op_id` 的规范化业务操作指纹与 `O(W)` 有界滑动窗口，统一捕获同操作重复准备与周期 2/3 震荡；通过四级状态机（`normal → clarify → bounded_recovery → safe_close_and_handoff`）、上下文感知有界恢复与 SQLite 重启持久化，在不绕过两阶段确认的前提下收敛失控循环。
- **🤝 按需多 Agent 协作与真实 MCP 工具边界**：`general`、`technical`、`billing`、`escalation` 共用钩子式 Agent 循环与分层只读/状态轮数预算，仅主执行角色可绑定身份、调用写工具或记录交接；工具运行于独立 stdio MCP 子进程，服务端统一把关身份、归属与事务。
- **🧠 上下文编译与写后失效只读缓存**：追加式消息日志按角色编译（稳定前缀在前、状态快照在后），结合确定性载荷裁剪（`compact_catalog` 默认折叠缺货变体并支持 `include_unavailable=true` 按需展开、`compact_prepare` 逐字保留 `display_text`）、作用域化 `tool_facts` 与 `32K / 70%` 高低水位滞回安全阀。进程内 `ScopedReadCache`（显式只读白名单、租户/会话/身份复合键、64 槽分段锁 Singleflight 并发合并、有界 LRU 与版本元数据淘汰、写后 `write_epoch`/跨进程 SQLite `revision` 双检及跨单礼品卡余额联动失效）与模型上下文裁剪解耦，默认命中返回语义完整载荷。
- **💸 固定阶段模型路由与 SQLite 硬预算账本**：`StageModelRouting` 将 `plan`/`intent` 辅助阶段路由至经济模型并保留单次主模型回退；所有阶段共享同一跨进程 SQLite 账本（校验 `pricing_digest`、按请求体上界预留、按 usage 精确结算、失败按保守上界计费）。
- **📚 政策即按需 Skill 与发布前守卫**：动作政策章节通过 `load_skill` 按需加载并解锁对应写工具；回复草稿对照实时订单事实与会话事件进行发布前校验与修订，回复守卫作为最后防线。
- **🖥️ 实时 Web 控制台与可复现评测 Harness**：三列控制台实时展示对话、字段级数据库 Diff 与 LangGraph 执行链路（支持离线回放）；内置评测 harness 支持断点续跑、按题配对 Bootstrap 门禁、失败归因与稳定性分析。

## 📈 评测结果

### τ²-bench retail 全量（2026-11-04）

| 指标 | 结果 |
| --- | --- |
| **pass^1** | **0.822**（95% 区间 0.763–0.874，按题 bootstrap） |
| pass^2 / pass^3 | 0.734 / 0.667 |
| 会话 | 114 题 × 3 = 342，全部有效，成功 281；1 个因 Agent 错误结束 |
| 写入安全 | 503 次写入均先展示、后续确认后执行；**未确认 0、重复 0** |
| 成本 | 约 0.046 元／会话（含被测系统、用户模拟器与 Judge） |
| 延迟 | 单轮 P50 5.9 秒／P95 11.2 秒；被测系统输入缓存命中 86.5% |

<details>
<summary><b>评测设置与口径</b></summary>

- τ²-bench 固定提交 [`fc0055d`](https://github.com/sierra-research/tau2-bench/tree/fc0055dc4e0a316c3f83133267fbd6faaa770992)，retail base 全部 114 题，官方用户模拟器、数据库与自然语言断言评分。
- 被测系统、用户模拟器与 Judge 均为 `deepseek-flash`，关闭思考；默认配置（多 Agent、编译上下文、按需 Skill、发布前修订、请求清单）。
- 不排除任何题目；15 道官方参考动作本身报错的题按官方 harness 方式计分。
- LLM Judge 与另一模型家族的盲标在 50 条断言上一致率 0.92。
- 这是一次运行结果，不代表线上成功率。

</details>

### 开发过程中的演进与实证边界

每项核心改动均经过配对评测、离线回放或小规模真实对照验证。下表严格区分历史主干全量实测、开发集配对实测、历史轨迹回放与小规模诊断实验——**本整合分支尚未重跑全量 114 × 3 真实模型基准，不将历史版本的全量成绩直接归因于当前整合分支**：

| 机制 / 改动 | 实验范围与证据类型 | 观测结果 |
| --- | --- | --- |
| 主干编译上下文、回复守卫、请求清单与按需 Skill（`2026-11-04` 基线） | τ² retail 全量（114 × 3 = 342 次真实会话） | `pass^1` 0.781 → **0.822**（`pass^3` 0.614 → 0.667）；**0 / 503** 未确认或重复写入 |
| 固定阶段路由（`plan`/`intent` 经济模型 + 单次主模型回退） | 固定开发集真实配对实验 | 单位成本降低 **-18.52%**（同 `pricing_digest` 核对） |
| 语义活锁检测与四级分级恢复 | **684 条**历史轨迹离线回放 + 本地微基准（`W=8`） | 41 轮活锁故障收敛至第 5 轮检出 / 第 7 轮安全收口（重复准备 **38 → 2**）；**580** 个成功轨迹 **0** 硬熔断误拦截；检测 P50 `12.6 µs`（状态 `2.0 KB`） |
| 支付作用域隔离与上下文工程真实配对诊断 | 24 题 AB/BA 真实配对（48 会话，`deepseek-flash`） | 现场拦截 `Task 72` 伪支付目标；**0 / 104** 写入安全违规；落盘 Session State 载荷 **-35.3%**、`roles` 单次均输入 **-7.67%**（长对话 -12.10%），**但实际账本总费用观测 +16.10%**（源于多角色切换前缀缓存失效、`cached_ref` 空摘要重试故障及上游 503 请求按客户端保守预留上界记账，非供应商实际罚金） |

**负面结果与选择性合入纪律同样透明保留**：
- 开启模型思考、时序事实账本（`task_facts`）、激进 `12K` 历史压缩（341 轨迹离线消融显示破坏前缀缓存反致长对话理论输入费上升）、激进 `fact_refs` 裁剪及空摘要 `cached_ref` 替代均未证明端到端正向收益或引入退化，默认关闭或未合入。
- 后端只读缓存（`ScopedReadCache`）已与模型上下文裁剪解耦（默认命中返回完整语义载荷）；本项目**不宣称**上下文优化实现了端到端 API 整体降本。

## 🏗️ 架构

```mermaid
flowchart TD
    Client[HTTP API / CLI] --> Service[共享零售服务]
    Service --> Graph[LangGraph 状态图<br/>SQLite checkpoint]
    Graph --> Route[规则＋结构化意图<br/>可选语义门控]
    Route --> Host[按需角色调度]
    Host --> General[General]
    Host --> Technical[Technical]
    Host --> Billing[Billing]
    Host --> Escalation[Escalation]
    General & Technical & Billing & Escalation --> Loop[钩子式 Agent 循环<br/>Skill · 请求清单 · 追踪 span]
    Loop --> Tools[stdio MCP 工具边界]
    Tools --> Store[(SQLite 业务库<br/>身份 · 待确认详情<br/>事务 · 事件)]
    Loop --> Guard[发布前校验<br/>回复守卫]
    Guard --> Service
    Tools -. 可选 .-> RAG[ChromaDB Dense + BM25<br/>RRF · Qwen 重排]
    Service -. 可选 .-> Memory[Redis 工作记忆<br/>ChromaDB 长期记忆]
```

状态图推进流程，业务库掌握授权。

### 一次写操作如何执行

```mermaid
sequenceDiagram
    autonumber
    actor C as 用户
    participant A as Agent（主执行角色）
    participant M as MCP 工具
    participant S as SQLite 业务库
    C->>A: 我想退一件已送达的商品
    A->>C: 请提供邮箱，或姓名＋邮编以核验身份
    C->>A: 身份信息
    A->>M: 查找用户／读取名下订单
    A->>M: return_delivered_order_items(...)
    M->>S: 生成待确认详情＋数据指纹
    S-->>A: 待确认详情（未执行）
    A->>C: 订单、商品、退款金额、退款去向——是否确认？
    Note over C,A: 本轮结束，checkpoint 已持久化（重启可恢复）
    C->>A: 确认，办理吧
    A->>A: 依据真实消息判定确认
    A->>M: 相同调用
    M->>S: 校验已展示 · 参数一致 · 指纹 · 一次性
    S-->>A: 已执行＋业务事件
    A->>C: 已申请退货（不声称款项已到账）
```

<details>
<summary><b>组件与边界</b></summary>

| 组件 | 实现 | 边界 |
| --- | --- | --- |
| 意图与路由 | 规则优先级、结构化 LLM 分类与多源融合；六类零售意图映射到四个角色 | 分类结果不能绑定身份或授权事务 |
| 可选语义门控 | Qwen3 向量＋岭回归线性头，按分数、间隔、参考相似度与任务状态门控 | 分数不是正确率概率；需要外部校准工件 |
| 混合检索 | ChromaDB Dense、BM25（k1=1.2，b=0.75）、等权 RRF（k=60），独立进程本地 Qwen3-Reranker | 知识只解释政策，不确立业务状态 |
| 事务 | 准备 → 展示不变详情 → 逐轮确认判定 → 相同调用执行；指纹、去重、事件、按轮 `WriteScope`/`verified_operations` 崩溃对账与写/恢复同步 checkpoint | 撤回待确认详情不等于取消订单；未知结果仅只读核对，绝不盲目重放 |
| 活锁与作用域守卫 | `agents/retail_livelock.py`（`O(W)` 指纹窗口、四级恢复、SQLite 持久化）与 `agents/retail_state_guard.py`（五分法支付作用域与写依赖提示） | 仅作建议性治理，永不替代 `op_id` 幂等键或用户确认 |
| 只读工具缓存 | `memory/read_cache.py`（`ScopedReadCache`：只读白名单、64 槽分域分段锁 Singleflight、防 ABA 单调下界有界 LRU/元数据、写后 `write_epoch`/跨进程 `revision` 与跨单礼品卡余额联动失效） | 进程内局部缓存；Singleflight 保障限于同步线程间或单事件循环内（跨模式不共享锁）；与模型上下文裁剪解耦（默认返回完整载荷）；严禁缓存写操作或授权判定 |
| 分阶段路由与账本 | `agents/retail_routing.py`（`plan`/`intent` 固定路由与单次主模型回退）与 `evaluation/retail_ledger.py`（SQLite 预留/结算与 `pricing_digest`） | 账本为客户端保守预算护栏，不等于供应商最终发票 |
| 上下文编译 | 按角色渲染完整消息日志；状态快照在末尾；`32K / 70%` 高低水位滞回安全阀；确定性 `compact_catalog`/`compact_prepare`；`tool_facts` 留存 | 历史只供模型参考；`RETAIL_CONTEXT_MODE=window` 保留旧的两轮窗口 |
| 按需 Skill | 政策按章节拆到 `skills/retail-*`，拼回即为原文 | Skill 只提供文本；`RETAIL_SKILL_MODE=inline` 将完整政策放入 Prompt |
| 请求清单 | 模型提议条目，代码校验逐字引用与订单号；进度来自业务事件 | 只驱动提醒与路由；用户坚持转人工仍会放行 |
| 回复守卫 | 核对名下订单事实、商品、金额与事件；核验失败时追问具体信息 | 谓词有限，不是对自由文本的完整语义审计 |
| Agent 循环钩子 | `pre_model`／`pre_tool`／`post_tool`／`on_tool_error`／`stop_response`；每次模型与工具调用都记为可重放的追踪 span | 钩子只检查不变量，不能授权写入 |
| 记忆 | 可选 Redis 工作记忆与摘要、ChromaDB 情景／画像记忆 | 默认关闭；永远不作为身份或确认依据 |

</details>

## 🚀 快速开始

### 环境要求

- Windows、Python 3.12 与 [uv](https://docs.astral.sh/uv/)（其他平台未经同等验证）
- 兼容 Anthropic Messages 接口的模型服务与你自己的 API Key

下面的轻量业务模式**不需要** Redis、ChromaDB 或本地模型。

### 1. 安装

```powershell
git clone https://github.com/zaughterCoding/OrderWeave.git
cd OrderWeave
uv sync --locked --group dev
Copy-Item .env.example .env
```

### 2. 准备沙箱资产

仓库不分发数据集、订单或模型权重。下面的命令从固定的 τ²-bench 提交获取虚构零售种子数据、政策与许可证，并校验 SHA-256（只有加 `--download` 才联网）：

```powershell
uv run python -m evaluation.prepare_assets --download
# 离线校验已有资产：
uv run python -m evaluation.prepare_assets
```

文件保存在 `data/retail-assets/`（已被 Git 忽略）。

### 3. 配置模型与预算

编辑 `.env`：

```dotenv
ANTHROPIC_API_KEY=your-own-key
ANTHROPIC_BASE_URL=your-compatible-endpoint
LLM_MODEL=your-provider-model-id
RETAIL_INPUT_CNY_PER_MTOK=current-input-price
RETAIL_OUTPUT_CNY_PER_MTOK=current-output-price
RETAIL_BUDGET_CNY=1
```

单价单位为“元／百万 token”，须与供应商一致；缺失或无效时启动即报错。内置账本按每次请求的上限预留、达到预算即停止，它不是供应商账单。

### 4. 运行

```powershell
# HTTP API，监听 127.0.0.1:8000（/docs 为接口调试页）
uv run python -m api.main

# 或交互式 CLI
uv run python -m api.main --cli
```

```powershell
$body = @{ message = "Hi, I want to return an item"; user_id = "demo"; conv_id = "demo-1" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

多轮对话保持 `user_id` 与 `conv_id` 不变。沙箱身份信息从本地种子数据中获取；修改客户端标识并不能访问他人订单。

| 接口 | 用途 |
| --- | --- |
| `GET /health` | 当前模式、工具与预算状态 |
| `POST /chat` | 多轮客服对话 |
| `GET /trace/tool/{request_id}` | 单次请求的工具与控制轨迹 |
| `GET /skills` | 已加载的 Skill |
| `GET /monitor`、`GET /metrics` | 监控与 Prometheus 指标 |
| `POST /search` | 可选知识检索（轻量模式下关闭） |

## 🖥️ Web 控制台

三列控制台，直观观察 Agent 如何工作：**对话**、**数据库**、**链路**。

- **对话**：四个预置沙箱场景（取消、退货、换货、改地址）及建议话术，也可自由输入；待确认的操作会醒目标出。
- **数据库**（只读）：已绑定的用户、其订单与涉及商品；“会话状态”页展示待确认动作、确认判定、请求清单与业务事件。每次写入以“旧值 → 新值”高亮，可回看每轮快照，也可搜索整个沙箱。
- **链路**：按所选模式（单 / 多智能体）显示 LangGraph 骨架并点亮本轮走过的路径；执行树实时生长——工作图节点 → 角色 → 模型调用、工具、钩子与发布守卫。每个模块默认折叠，展开可查看系统提示（折叠显示）、最近消息、输出、token 用量、缓存命中与费用。
- **回放**：`web/replays/` 内置五段录制；每个实时会话也会录制到 `data/web-sessions/<id>/events.jsonl`（本机项目路径已脱敏），之后可回放。

每个实时会话都会把沙箱种子复制为独立数据库，使用与评测相同的轻量配置（不需要 Redis、ChromaDB 或本地模型），单会话预算 0.5 元。使用 DeepSeek 时，两轮的场景约 0.005—0.01 元。

```powershell
# 首次需要 Node.js 18+ 构建前端
cd web; npm ci; npm run build; cd ..

# 控制台：http://127.0.0.1:8010（回放无需 API Key）
uv run python -m api.web_console
```

前端开发时按上面启动后端，再在 `web/` 下运行 `npm run dev`（Vite 端口 5173，`/api` 自动代理）。

| 接口 | 用途 |
| --- | --- |
| `POST /api/web/sessions` | 新建沙箱会话（`mode`：`single` / `multi`） |
| `POST /api/web/sessions/{id}/turns` | 发送消息，本轮事件以 SSE 流式返回 |
| `GET /api/web/sessions/{id}/db?q=` | 相关实体，或搜索整个沙箱 |
| `GET /api/web/sessions/{id}/snapshots/{turn}` | 某轮结束后的数据库快照 |
| `GET /api/web/replays` | 内置与已录制的会话 |

## ⚙️ 配置

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `RETAIL_AGENT_MODE` | `multi` | `single` 为单 Agent（成本约低 30%，成功率略低） |
| `RETAIL_WORKFLOW_MODE` | `langgraph` | `legacy` 为回退实现 |
| `RETAIL_CONTEXT_MODE` | `compiled` | `window` 保留旧的两轮窗口用于对比 |
| `RETAIL_CONTEXT_BUDGET_TOKENS` | `32000` | 超出该估计值时压缩历史并持久化 |
| `RETAIL_SKILL_MODE` | `on_demand` | `inline` 将完整政策放入 Prompt |
| `RETAIL_PUBLISH_REVISION` | `true` | 发布前校验草稿并修订一次 |
| `RETAIL_REQUEST_PLAN` | `true` | 会话请求清单（需 `compiled`） |
| `RETAIL_TASK_FACTS` | `false` | 时序事实账本；无显著收益、成本约 +30% |
| `RETAIL_ENABLE_MEMORY` | `false` | 需要 Redis、ChromaDB 与本地 MiniLM 缓存 |
| `RETAIL_ENABLE_KNOWLEDGE` | `false` | 需要自行准备知识库 |
| `RETAIL_SEMANTIC_ROUTING` | `false` | 需要外部语义工件与 Qwen 编码器 |
| `RETAIL_RETRIEVAL_MODE` | `hybrid` | 可选 `dense` 或 `bm25` |

<details>
<summary><b>可选服务与本地模型</b></summary>

```powershell
# Redis 端口 6380，ChromaDB 端口 8002
docker compose up -d redis chromadb
docker compose stop
```

Qwen 推理使用独立环境，主依赖保持锁定：

```powershell
uv venv data/embedding-env --python 3.12
uv pip sync evaluation/embedding_requirements.lock --python data/embedding-env/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cpu
```

自行下载 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) 与 [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) 到 `data/models/qwen3-embedding-0.6b` 和 `data/models/qwen3-reranker-0.6b`。模块中固定了 `REVISION` 与 `MODEL_FILES`，文件不匹配会校验失败；运行时不会下载模型，也不执行模型仓库代码。

```powershell
.\data\embedding-env\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B', revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', local_dir='data/models/qwen3-embedding-0.6b', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','README.md'])"
.\data\embedding-env\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Reranker-0.6B', revision='e61197ed45024b0ed8a2d74b80b4d909f1255473', local_dir='data/models/qwen3-reranker-0.6b', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','README.md'])"
```

</details>

## 🧪 复现评测

```powershell
# 离线测试：不需要数据集、真实模型或网络
uv run --locked python -m pytest tests -q
```

`evaluation/harness/` 用生产运行时构造被测系统，复用官方 τ² 用户模拟器与 DB／NL 评分。每个会话在独立子进程中运行，拥有独立业务库、checkpoint 与账本；重复执行同一 `run-id` 只补跑缺失的会话。

1. 创建独立 τ 环境：`uv venv .venv-tau --python 3.12`，再从 `git+https://github.com/sierra-research/tau2-bench@fc0055dc4e0a316c3f83133267fbd6faaa770992` 安装 `tau2`。
2. 用 `HARNESS_TAU_DATA` 指向包含 `tau2/domains/retail/{db.json,policy.md,tasks.json}` 的目录。
3. 在 `.env` 中配置模型凭证。

```powershell
# 能力内 14 题各 3 次，全局预算 5 元
uv run python -m evaluation.harness.run --suite tau-core --trials 3 --run-id my-run --budget-cny 5
```

真实模型调用会产生费用，务必设置预算并先跑小规模试点。评测集、配对比较、Judge 校准与离线汇总见[评测方法](evaluation/README.md)。

## 📂 目录结构

```text
api/          FastAPI 应用、CLI 入口与 SSE Web 控制台
agents/       角色、钩子循环、LangGraph 流程、确认、守卫、请求清单、路由、活锁与作用域守卫
core/         上下文引擎（32K/70% 滞回）、意图识别、语义路由、Skill 加载
mcp_tools/    stdio MCP 服务端／客户端、零售业务库与领域逻辑、载荷裁剪、检索、Qwen 适配
memory/       会话记忆、作用域化 tool_facts、写后失效 ScopedReadCache
monitor/      性能监控、实时追踪 span 与 Prometheus 指标
evaluation/   τ² 桥接、断点续跑 harness、配对 bootstrap 对比、失败归因、稳定性分析与 SQLite 账本
skills/       运行时业务 Skill（政策章节＋办理流程）
tests/        不依赖私有数据集与付费 API 的离线测试
web/          React Web 控制台与内置回放
```

## ⚠️ 适用范围与限制

- **本地研究沙箱**：不做真实支付、退款、邮件、物流面单或真人坐席接入，**未部署至真实生产环境**。
- **无生产级鉴权**：API 没有生产级认证／RBAC，CORS 面向本地使用，请勿直接暴露至公网。
- **已知前缀缓存边界**：多 Agent 在长对话中切换角色（`billing` ↔ `general`/`technical`）时，因工具集差异会重写历史工具块导致云端 Prefix Cache 跌落；当前不宣称上下文优化带来端到端整体费用下降。
- **进程内缓存范围**：`ScopedReadCache` 为进程内局部缓存（结合 SQLite 跨进程 `revision` 校验），多实例水平扩展需搭配会话粘性路由或外置版本存储。
- **守卫与样本边界**：回复守卫谓词与活锁恢复语义均为有限启发式规则；小规模配对实测（如 24 题）仅作工程诊断，不能用于证明全量基准准确率不变。

## 🤝 参与贡献

提交改动前请先运行离线测试。报告问题时提供最小化、脱敏后的输入、配置与报错；不要提交凭证、客户记录、运行时数据库、模型缓存或数据集。

## 🙏 致谢

- Sierra Research 的 [τ²-bench](https://github.com/sierra-research/tau2-bench)：retail 领域、用户模拟器与评分。
- [LangGraph](https://github.com/langchain-ai/langgraph)、[Model Context Protocol](https://modelcontextprotocol.io/)、[Qwen3](https://huggingface.co/Qwen)、[ChromaDB](https://www.trychroma.com/)。

## 📄 许可证

[MIT](LICENSE)。外部资源保留各自条款，见[第三方声明](THIRD_PARTY_NOTICES.md)。
