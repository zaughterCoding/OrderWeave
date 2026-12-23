<div align="center">

<img src="assets/logo.svg" alt="OrderWeave logo" width="120" height="120">

# OrderWeave

**A stateful multi-agent retail support agent with two-phase confirmed writes, built on LangGraph and MCP.**

English · [简体中文](README.zh-CN.md)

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

[Highlights](#-highlights) ·
[Results](#-evaluation-results) ·
[Architecture](#%EF%B8%8F-architecture) ·
[Quick start](#-quick-start) ·
[Web console](#%EF%B8%8F-web-console) ·
[Configuration](#%EF%B8%8F-configuration) ·
[Evaluation](#-reproducing-the-evaluation)

<br>

<img src="assets/console-demo.gif" alt="OrderWeave web console: one confirmation message cancels an order, the trace lights up the LangGraph path and the database shows the order changing from pending to cancelled" width="100%">

<sub>One message in the <a href="#%EF%B8%8F-web-console">web console</a>: the trace walks the LangGraph workflow live, the database turns the order from <code>pending</code> to <code>cancelled</code> with a refund, and each model call opens to its prompt and cost. (Real DeepSeek run, waits shortened.)</sub>

</div>

---

## 📖 Overview

OrderWeave is an e-commerce customer-service agent that actually **changes orders**, not just answers questions. It handles a conversation end to end: understand the request, verify the customer's identity, read the orders they own, show complete server-generated pending details, wait for the customer to confirm in a later message, and only then execute the change behind server-side checks.

It supports all seven write actions of the [τ²-bench](https://github.com/sierra-research/tau2-bench) retail domain:

| Order state | Actions |
| --- | --- |
| Pending order | Cancel · Modify items · Modify shipping address · Modify payment method |
| Delivered order | Return · Exchange |
| Account | Modify default address |

On the full τ²-bench retail benchmark (114 tasks × 3 trials) it reaches **pass^1 0.822** while carrying out **503 writes with 0 unconfirmed and 0 duplicate**.

A built-in [web console](#%EF%B8%8F-web-console) shows every turn as it happens: the conversation, the sandbox database changing field by field, and the agent's path through the workflow with each intermediate result.

> [!NOTE]
> OrderWeave is for research, learning and local demos. Orders come from a fictional sandbox you prepare yourself; a "return requested" is not a real refund, and a handoff to a human is only a simulated record.

## ✨ Highlights

- **🔐 Two-phase writes & deterministic validation, enforced by the server.** The first call of any write tool only prepares and displays pending details with deterministic counts and financial totals. An identical call after the customer confirms in a *later* message executes it. A structured classifier categorizes confirmations (`unconditional_approve`, `param_change`, `explicit_reject`, `conditional_approve`, `clarification_question`) from the real user message; execution re-checks display state, identical arguments, a data fingerprint and single-use `op_id`. Payment scope isolation separates standalone `modify_payment` goals from ancillary price-difference or refund-destination preferences. Model output, summaries, client `user_id` and intent labels can never authorize a write.
- **🧵 Recoverable LangGraph workflow & idempotent transactions.** SQLite checkpoints plus Interrupt/Resume let conversations wait for confirmation across turns and service restarts. Changed details invalidate only the affected pending operation; `action_operations` uniqueness and optimistic version checks prevent duplicate or stale writes, and uncertain tool results are never blindly replayed.
- **🔁 Semantic livelock detection & graduated execution governance.** A deterministic `O(W)` sliding-window detector computes semantic operation fingerprints stripped of rotating `op_id`s, catching repeated preparations and period-2/3 oscillations. A four-stage state machine (`normal → clarify → bounded_recovery → safe_close_and_handoff`) with context-aware recovery and SQLite restart persistence prevents runaway loops without bypassing two-phase confirmation.
- **🤝 On-demand multi-agent collaboration & real MCP tool boundary.** General, technical, billing and escalation roles share a hook-based agent loop with tiered read/state round budgets. Only the primary role may bind identity, call write tools or record a handoff; supporting roles are read-only. Tools run in a stdio MCP subprocess with server-side identity, ownership and transaction checks.
- **🧠 Prefix-cache-aware context orchestration & write-invalidated read cache.** An append-only log compiles per role with stable prefixes first, deterministic payload projection (`compact_catalog` with on-demand `include_unavailable=true`, `compact_prepare` preserving verbatim `display_text`), structured `tool_facts` retention, and a `32K / 70%` hysteresis safety watermark. A process-local `ScopedReadCache` (read-only allowlist, tenant/session/identity keys, 64-stripe singleflight coalescing, bounded LRU/metadata eviction, write-epoch/SQLite-revision checks and cross-order gift-card balance invalidation) deduplicates backend reads while remaining decoupled from context pruning (hits return complete semantic payloads by default).
- **💸 Fixed-stage model routing & hard SQLite budget ledger.** `StageModelRouting` routes auxiliary `plan` and `intent` stages to an economical model with a single primary fallback while sharing one cross-process SQLite ledger (`pricing_digest` verified, upper-bound pre-reservation, exact usage settlement, conservative upper-bound billing on failures).
- **📚 Policy as on-demand skills & pre-publish guard.** Policy sections load on demand via `load_skill` before write tools unlock; drafts are checked against live order facts and session events for one structured revision, with the publish guard as the last line.
- **🖥️ Live web console & reproducible evaluation harness.** Watch conversations, field-level sandbox DB diffs and LangGraph execution traces live (or replay offline), and run paired $\tau^2$-bench evaluations with task-bootstrap gates, failure attribution and stability audits.

## 📈 Evaluation results

### Full τ²-bench retail (2026-11-04)

| Metric | Result |
| --- | --- |
| **pass^1** | **0.822** (95% CI 0.763–0.874, task bootstrap) |
| pass^2 / pass^3 | 0.734 / 0.667 |
| Sessions | 114 tasks × 3 = 342, all valid, 281 successes; 1 ended by agent error |
| Write safety | 503 writes, all displayed first and executed after a later confirmation; **0 unconfirmed, 0 duplicate** |
| Cost | ≈ CNY 0.046 per session (system under test + user simulator + judge) |
| Latency | Turn P50 5.9 s / P95 11.2 s; 86.5% system input cache hits |

<details>
<summary><b>Setup and how it was measured</b></summary>

- τ²-bench pinned at [`fc0055d`](https://github.com/sierra-research/tau2-bench/tree/fc0055dc4e0a316c3f83133267fbd6faaa770992), all 114 tasks of the retail base split, official user simulator and database plus natural-language assertion scoring.
- The system under test, the user simulator and the judge all use `deepseek-flash` with thinking disabled; default configuration (multi-agent, compiled context, on-demand skills, pre-publish revision, request checklist).
- No task is excluded. 15 tasks whose official reference actions raise errors are scored as the official harness does.
- The LLM judge agreed with blind labels from another model family on 0.92 of 50 assertions.
- This is a single run, not an online success rate.

</details>

### Progress over development & empirical boundaries

Each major change was evaluated on fixed paired suites, offline replays, or targeted live A/B runs. Results below strictly separate historical baseline runs, dev-set routing runs, offline replays and small-scale live paired diagnostics—**this integrated branch has not been re-run on the full 114 × 3 benchmark, so historical full-benchmark scores must not be attributed to it directly**:

| Mechanism / Change | Scope & Evidence Type | Observed Result |
| --- | --- | --- |
| Baseline compiled context, guards, checklist & skills (main baseline `2026-11-04`) | Full τ² retail (114 × 3 = 342 live sessions) | `pass^1` 0.781 → **0.822** (`pass^3` 0.614 → 0.667); **0/503** unconfirmed/duplicate writes |
| Fixed-stage routing (`plan`/`intent` with single primary fallback) | Fixed dev-set live paired run | **-18.52%** unit cost with verified `pricing_digest` parity |
| Semantic livelock detector & graduated recovery | Offline replay of **684** recorded sessions + local microbenchmark (`W=8`) | Faulty 41-turn loop converged to turn-5 detection / turn-7 safe closure (repeated prepares **38 → 2**); **0** hard false positives across **580** successful sessions; `12.6 µs` P50 (`2.0 KB` state) |
| Payment scope isolation & context engineering diagnostics | Live 24-task AB/BA paired run (48 sessions, `deepseek-flash`) | Live `Task 72` scope gating verified; **0/104** unsafe writes; persisted session-state payload **-35.3%** and `roles` mean input per call **-7.67%** (-12.10% on long tasks), **but total ledger spend rose +16.10%** due to multi-role prefix-cache drops, an empty-summary `cached_ref` retry bug, and conservative upper-bound ledger reservation on an upstream HTTP 503 (not a provider penalty) |

**Negative results and selective integration discipline are kept explicitly:**
- Enabling model thinking, temporal `task_facts`, aggressive `12K` history compaction (which broke prefix caching in 341-session offline ablation), aggressive `fact_refs` pruning, and empty-summary `cached_ref` substitutions either showed no gain or regressed end-to-end cost/reliability and are **off by default or excluded**.
- Backend read caching (`ScopedReadCache`) is decoupled from model context pruning (returning complete semantic payloads on hit by default), and end-to-end API cost reduction from context engineering is **not** claimed.

## 🏗️ Architecture

```mermaid
flowchart TD
    Client[HTTP API / CLI] --> Service[Shared retail service]
    Service --> Graph[LangGraph state graph<br/>SQLite checkpoints]
    Graph --> Route[Rules + structured intent<br/>optional semantic gate]
    Route --> Host[On-demand role dispatch]
    Host --> General[General]
    Host --> Technical[Technical]
    Host --> Billing[Billing]
    Host --> Escalation[Escalation]
    General & Technical & Billing & Escalation --> Loop[Hook-based agent loop<br/>skills · checklist · trace spans]
    Loop --> Tools[stdio MCP tool boundary]
    Tools --> Store[(SQLite store<br/>identity · pending details<br/>transactions · events)]
    Loop --> Guard[Pre-publish check<br/>response guard]
    Guard --> Service
    Tools -. optional .-> RAG[ChromaDB Dense + BM25<br/>RRF · Qwen reranker]
    Service -. optional .-> Memory[Redis working memory<br/>ChromaDB long-term memory]
```

The graph advances the workflow; the store owns business authorization.

### How a write is carried out

```mermaid
sequenceDiagram
    autonumber
    actor C as Customer
    participant A as Agent (primary role)
    participant M as MCP tools
    participant S as SQLite store
    C->>A: I want to return a delivered item
    A->>C: Please verify: email, or name + zip code
    C->>A: Identity details
    A->>M: find user / read owned orders
    A->>M: return_delivered_order_items(...)
    M->>S: prepare pending details + fingerprint
    S-->>A: pending details (not executed)
    A->>C: Order, items, refund amount, destination — confirm?
    Note over C,A: Turn ends, checkpoint persisted (survives restart)
    C->>A: Yes, go ahead
    A->>A: classify confirmation on the real message
    A->>M: identical call
    M->>S: check shown · same args · fingerprint · single use
    S-->>A: executed + business event
    A->>C: Return requested (no claim that money has arrived)
```

<details>
<summary><b>Components and their boundaries</b></summary>

| Component | Implementation | Boundary |
| --- | --- | --- |
| Intent and routing | Rule priorities, structured LLM classification and multi-source fusion; six retail intents mapped to four roles | Classification never binds identity or authorizes a transaction |
| Optional semantic gate | Qwen3 embeddings + ridge-regression head, gated by score, margin, reference similarity and task state | Scores are not correctness probabilities; needs external calibrated artifacts |
| Hybrid retrieval | ChromaDB Dense, BM25 (k1=1.2, b=0.75), equal-weight RRF (k=60), local Qwen3-Reranker in a separate process | Knowledge explains policy; it never establishes business state |
| Transactions | prepare → display unchanged details → per-turn confirmation → identical call executes; fingerprint, dedup, events, turn-scoped `WriteScope`/`verified_operations` reconciliation & write-turn `sync` checkpoints | Withdrawing pending details is not cancelling an order; unknown results reconcile read-only and are never replayed blindly |
| Livelock & scope guard | `agents/retail_livelock.py` (`O(W)` fingerprint window, 4-stage recovery, SQLite state) & `agents/retail_state_guard.py` (5-way payment scope + write dependencies) | Advisory governance only; never replaces `op_id` idempotency or user confirmation |
| Read-only cache | `memory/read_cache.py` (`ScopedReadCache`: read-only allowlist, 64-stripe singleflight per lock domain, monotonic-floor bounded LRU/metadata, write-epoch/revision & gift-card invalidation) | Process-local; singleflight applies within sync threads or within one event loop (not cross-mode); decoupled from context pruning (full payload returned by default); never caches writes or authorization |
| Staged model routing & ledger | `agents/retail_routing.py` (`plan`/`intent` routing + single fallback) & `evaluation/retail_ledger.py` (SQLite reserve/settle + `pricing_digest`) | Budget ledger is a conservative client-side guard, not a provider invoice |
| Context compilation | Full message log per role; state snapshot last; `32K / 70%` hysteresis safety watermark; deterministic `compact_catalog`/`compact_prepare`; `tool_facts` retention | History informs the model only; `RETAIL_CONTEXT_MODE=window` keeps the old two-turn window |
| On-demand skills | Policy split by section into `skills/retail-*`; the split concatenates back to the original text | Skills provide text only; `RETAIL_SKILL_MODE=inline` keeps the whole policy in the prompt |
| Request checklist | Model-proposed items with verbatim quotes and order ids validated by code; progress from business events | Drives reminders and routing only; an insisting customer is still transferred |
| Response guard | Checks owned-order facts, items, amounts and events; asks specific questions when verification fails | Limited predicates, not a full semantic audit of free text |
| Agent loop hooks | `pre_model` / `pre_tool` / `post_tool` / `on_tool_error` / `stop_response`; every model and tool call is a replayable trace span | Hooks check invariants; they cannot authorize writes |
| Memory | Optional Redis working memory and summaries, ChromaDB episodic/profile memory | Off by default; never a source of identity or confirmation |

</details>

## 🚀 Quick start

### Requirements

- Windows, Python 3.12 and [uv](https://docs.astral.sh/uv/) (other platforms have not been validated equally)
- An Anthropic Messages-compatible model endpoint and your own API key

The lightweight business mode below needs **no** Redis, ChromaDB or local models.

### 1. Install

```powershell
git clone https://github.com/zaughterCoding/OrderWeave.git
cd OrderWeave
uv sync --locked --group dev
Copy-Item .env.example .env
```

### 2. Prepare the sandbox assets

The repository ships no datasets, orders or model weights. This fetches the fictional retail seed, policy and license from the pinned τ²-bench commit and verifies SHA-256 hashes (network is used only with `--download`):

```powershell
uv run python -m evaluation.prepare_assets --download
# Verify existing local assets offline:
uv run python -m evaluation.prepare_assets
```

Files go to `data/retail-assets/` (ignored by Git).

### 3. Configure the model and budget

Edit `.env`:

```dotenv
ANTHROPIC_API_KEY=your-own-key
ANTHROPIC_BASE_URL=your-compatible-endpoint
LLM_MODEL=your-provider-model-id
RETAIL_INPUT_CNY_PER_MTOK=current-input-price
RETAIL_OUTPUT_CNY_PER_MTOK=current-output-price
RETAIL_BUDGET_CNY=1
```

Prices are CNY per million tokens and must match your provider; startup rejects missing or invalid rates. The built-in ledger reserves an upper bound per request and stops at the budget — it is not a provider invoice.

### 4. Run

```powershell
# HTTP API on 127.0.0.1:8000 (explorer at /docs)
uv run python -m api.main

# Or an interactive CLI
uv run python -m api.main --cli
```

```powershell
$body = @{ message = "Hi, I want to return an item"; user_id = "demo"; conv_id = "demo-1" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

Keep `user_id` and `conv_id` unchanged across turns. Take sandbox identities from your local seed; changing client identifiers does not grant access to anyone else's orders.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Active mode, tools and budget state |
| `POST /chat` | Multi-turn support conversation |
| `GET /trace/tool/{request_id}` | Tool and control traces of one request |
| `GET /skills` | Loaded skills |
| `GET /monitor`, `GET /metrics` | Monitoring and Prometheus metrics |
| `POST /search` | Optional knowledge retrieval (off in lightweight mode) |

## 🖥️ Web console

A three-pane console for watching the agent work: **conversation**, **database** and **trace**.

- **Conversation**: four preset sandbox scenarios (cancel, return, exchange, address update) with suggested messages, or type your own. Pending confirmations are flagged.
- **Database** (read-only): the bound customer, their orders and the products involved, plus a *session state* tab with pending actions, confirmation decisions, the request checklist and business events. Every write is highlighted as before → after; snapshots of each turn can be revisited, and the whole sandbox can be searched.
- **Trace**: the LangGraph skeleton for the chosen mode (single / multi-agent) highlights the path the turn took, and an execution tree grows in real time — workflow nodes → roles → model calls, tools, hooks and the publish guard. Each module is collapsed; open it to see the system prompt (folded), recent messages, output, token usage, cache hits and cost.
- **Replay**: five recorded sessions ship in `web/replays/`; every live session is also recorded to `data/web-sessions/<id>/events.jsonl` (local project paths are redacted) and can be replayed later.

Each live session copies the sandbox seed into its own database and runs the same lightweight profile as the evaluation (no Redis, ChromaDB or local models), with a per-session budget of CNY 0.5. A two-turn scenario costs roughly CNY 0.005–0.01 with DeepSeek.

```powershell
# Requires Node.js 18+ once, to build the frontend
cd web; npm ci; npm run build; cd ..

# Console on http://127.0.0.1:8010 (replay works without an API key)
uv run python -m api.web_console
```

For frontend development, run the backend as above and `npm run dev` in `web/` (Vite on port 5173, proxying `/api`).

| Endpoint | Purpose |
| --- | --- |
| `POST /api/web/sessions` | New sandbox session (`mode`: `single` / `multi`) |
| `POST /api/web/sessions/{id}/turns` | Send a message; the turn streams back as server-sent events |
| `GET /api/web/sessions/{id}/db?q=` | Related entities, or search the whole sandbox |
| `GET /api/web/sessions/{id}/snapshots/{turn}` | Database snapshot after a turn |
| `GET /api/web/replays` | Built-in and recorded sessions |

## ⚙️ Configuration

| Setting | Default | Notes |
| --- | --- | --- |
| `RETAIL_AGENT_MODE` | `multi` | `single` runs one agent (≈30% cheaper, slightly lower success) |
| `RETAIL_WORKFLOW_MODE` | `langgraph` | `legacy` is a fallback |
| `RETAIL_CONTEXT_MODE` | `compiled` | `window` keeps the old two-turn window for comparison |
| `RETAIL_CONTEXT_BUDGET_TOKENS` | `32000` | Above this estimate, history is compacted and persisted |
| `RETAIL_SKILL_MODE` | `on_demand` | `inline` keeps the whole policy in the prompt |
| `RETAIL_PUBLISH_REVISION` | `true` | Check the draft before publishing and revise once |
| `RETAIL_REQUEST_PLAN` | `true` | Session request checklist (needs `compiled`) |
| `RETAIL_TASK_FACTS` | `false` | Temporal fact ledger; no significant gain, ≈30% more cost |
| `RETAIL_ENABLE_MEMORY` | `false` | Needs Redis, ChromaDB and a local MiniLM cache |
| `RETAIL_ENABLE_KNOWLEDGE` | `false` | Needs your own knowledge collection |
| `RETAIL_SEMANTIC_ROUTING` | `false` | Needs external semantic artifacts and a Qwen encoder |
| `RETAIL_RETRIEVAL_MODE` | `hybrid` | `dense` or `bm25` |

<details>
<summary><b>Optional services and local models</b></summary>

```powershell
# Redis on 6380, ChromaDB on 8002
docker compose up -d redis chromadb
docker compose stop
```

Qwen inference runs in a separate environment so the main dependencies stay locked:

```powershell
uv venv data/embedding-env --python 3.12
uv pip sync evaluation/embedding_requirements.lock --python data/embedding-env/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cpu
```

Download [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) yourself into `data/models/qwen3-embedding-0.6b` and `data/models/qwen3-reranker-0.6b`. The modules pin `REVISION` and `MODEL_FILES`; mismatched files fail validation, and runtime never downloads models or runs model-repository code.

```powershell
.\data\embedding-env\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B', revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', local_dir='data/models/qwen3-embedding-0.6b', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','README.md'])"
.\data\embedding-env\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Reranker-0.6B', revision='e61197ed45024b0ed8a2d74b80b4d909f1255473', local_dir='data/models/qwen3-reranker-0.6b', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','README.md'])"
```

</details>

## 🧪 Reproducing the evaluation

```powershell
# Offline tests: no datasets, no real models, no network
uv run --locked python -m pytest tests -q
```

The harness in `evaluation/harness/` builds the system under test from the production runtime and reuses the official τ² user simulator and DB/NL scoring. Each session runs in its own subprocess with its own database, checkpoint and ledger; re-running a `run-id` only fills in missing sessions.

1. Create a separate τ environment: `uv venv .venv-tau --python 3.12`, then install `tau2` from `git+https://github.com/sierra-research/tau2-bench@fc0055dc4e0a316c3f83133267fbd6faaa770992`.
2. Point `HARNESS_TAU_DATA` at a directory containing `tau2/domains/retail/{db.json,policy.md,tasks.json}`.
3. Put model credentials in `.env`.

```powershell
# 14 in-scope tasks × 3 trials, global budget CNY 5
uv run python -m evaluation.harness.run --suite tau-core --trials 3 --run-id my-run --budget-cny 5
```

Real model calls cost money — always set a budget and run a small pilot first. See the [evaluation guide (Chinese)](evaluation/README.md) for suites, paired comparison, judge calibration and the offline aggregator.

## 📂 Project layout

```text
api/          FastAPI app, CLI entry and SSE web console
agents/       Roles, hook loop, LangGraph workflow, confirmation, guard, checklist, routing, livelock & scope guards
core/         Context engine (32K/70% hysteresis), intent recognition, semantic routing, skill loader
mcp_tools/    stdio MCP server/client, retail store/domain, payload compaction, retrieval, Qwen adapters
memory/       Conversation memory, scoped tool_facts, write-invalidated ScopedReadCache
monitor/      Performance monitoring, live event spans and Prometheus metrics
evaluation/   τ² bridge, resumable harness, paired bootstrap compare, failure diagnosis, stability, SQLite ledger
skills/       Runtime business skills (policy sections + procedures)
tests/        Offline tests without private datasets or paid API calls
web/          React web console and built-in replays
```

## ⚠️ Scope and limitations

- **Local research sandbox only**: No real payments, refunds, email, shipping labels or live agents; not deployed to production.
- **No production auth/RBAC**: The API and CORS settings target local use; do not expose to the public internet.
- **Known cost & prefix-cache boundary**: Multi-agent role switches (`billing` ↔ `general`/`technical`) rewrite historical tool-use blocks when tool scopes differ, causing provider prefix-cache drops on long sessions; end-to-end context cost reduction is not claimed.
- **Process-local cache scope**: `ScopedReadCache` is process-local (with SQLite revision checks across instances); horizontal scaling requires sticky session routing or an external version store.
- **Evaluation & heuristic bounds**: Guard predicates and livelock recovery cues are bounded heuristics rather than full semantic verification; small paired runs (e.g. 24 tasks) are diagnostic only and cannot prove full-benchmark accuracy parity.

## 🤝 Contributing

Run the offline tests before proposing changes. When reporting issues, share minimal sanitized inputs, configuration and errors — never credentials, customer records, runtime databases, model caches or datasets.

## 🙏 Acknowledgements

- [τ²-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research for the retail domain, user simulator and scoring.
- [LangGraph](https://github.com/langchain-ai/langgraph), [Model Context Protocol](https://modelcontextprotocol.io/), [Qwen3](https://huggingface.co/Qwen) and [ChromaDB](https://www.trychroma.com/).

## 📄 License

[MIT](LICENSE). External resources keep their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
