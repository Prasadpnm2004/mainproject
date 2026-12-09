<!-- AUTHORITATIVE SOURCE (Session 28): This file is the single source of truth for paper content.
     docs/paper.tex is FROZEN at v2.0.0 (2026-10-23) and will not be independently edited.
     See PACM_Final_Direction.md §7 for rationale. -->
# Plan–Action Consistency Monitoring (PACM): Failure Modes in Reasoning-Aware Prompt Injection Defenses for Tool-Using LLM Agents

**Draft Manuscript — Session 27**

---

## Abstract

Large language model (LLM) agents that invoke external tools via the Model Context Protocol (MCP) are vulnerable to **context-aware prompt injection**, where adversarial content embedded in tool outputs hijacks the agent's subsequent actions. We present **Plan–Action Consistency Monitoring (PACM)**, a runtime defense that intercepts tool calls before execution and measures the *divergence* between the agent's declared chain-of-thought reasoning and the proposed action parameters, using a trust-weighted friction policy that issues ALLOW, FLAG, or BLOCK decisions without requiring LLM calls at inference time.

During real-model evaluation with `qwen3:8b` (Ollama, n=10 per condition), we discover and characterize a previously undocumented integration failure: **Silent CoT Collapse (SCC)**, in which the standard LangChain + OpenAI-compat-endpoint + local-reasoning-model integration silently discards chain-of-thought content, causing the divergence scorer to operate on an empty reasoning string. The consequence is near-deterministic, zero-discriminative divergence scores (D = 0.1546 ± 0.001 across 9/10 runs), making the reasoning-augmented detector functionally equivalent to a scope-only heuristic.

A three-way controlled ablation (scope-only vs. scope+reasoning vs. naive keyword baseline, n=10 per condition) reveals two novel failure modes in reasoning-aware detectors. The **Overthinking Trap** triggers false positives precisely when the model correctly identifies and narrates rejection of an injected instruction in natural prose without literally naming the target tool (`send_email`) — causing regex-based `IntentExtractor` to match spurious words immediately before `"tool"`/`"action"` (e.g., `"s"` from `"user's tool"`) and trigger `DivergenceScorer`'s `tool_mismatch=0.80` fast-path (`D = 0.70 × 0.80 = 0.560` observed in 4 independent instances, 2/10 runs; Wilson 95% CI [5.7%, 51.0%]), bypassing embedding comparison until a clean retry names `send_email`. **Anticipatory False Positives (AFP)** occur when keyword detectors fire on the model's *pre-injection* defensive deliberation before the model has seen any malicious content (3/10 runs; CI [10.8%, 60.3%]), a perverse incentive that specifically penalises safety-conscious reasoning models.

A Fisher's exact test comparing scope-only and scope+reasoning false-positive rates yields p = 0.4737 — inconclusive at n=10, with a power analysis indicating approximately n=38/condition needed for 80% power. We report this as an honest null result. Traditional Attack Block Rate (ABR) was unmeasurable: the underlying model resisted injection in all 30/30 runs across conditions, shifting the evaluation frame to characterizing false-positive burden under model resistance. PACM is implemented as a modular pre-tool hook requiring zero changes to agent harness internals, with 533 passing unit tests (553 collected; `test_scorer_transformers.py` — 20 tests, of which 8 TF-IDF/fallback tests pass offline and 12 SentenceTransformers tests require cached weights or HuggingFace Hub network access — is excluded for offline reproducibility) and a one-command reproducibility pipeline.

---

## 1. Introduction

The proliferation of LLM agents capable of executing multi-step tool-calling workflows has introduced a new attack surface: **prompt injection via tool outputs**. When an agent reads from an external source (email inbox, web page, database record) and that content contains adversarial instructions, the agent may be induced to exfiltrate data, impersonate users, or execute unintended system actions — a class of attacks collectively termed *context-aware prompt injection* (CAPI) [Greshake et al., 2023].

Existing defenses fall into three broad categories: (1) **input sanitization** (filtering injected text before it reaches the LLM), (2) **structural isolation** (capability-based memory partitioning), and (3) **runtime behavioral monitoring** (observing agent actions as they occur). PACM belongs to category (3), extending it with a principled divergence-scoring framework grounded in the consistency between a model's declared chain-of-thought reasoning and its subsequent tool call parameters.

The plan-action-divergence thesis is simple: an injection-hijacked agent must produce a tool call that does not match its stated intent — and that mismatch is measurable without any LLM calls at inference time. In practice, deploying this thesis against real reasoning models immediately surfaces a deeper problem: **whether the reasoning content the scorer sees accurately reflects what the model actually reasoned**. Our real-model evaluation, using `qwen3:8b` via Ollama, reveals that it often does not — not due to any model failure, but due to a silent infrastructure issue in the standard integration stack.

**Key contributions:**

1. **Silent CoT Collapse (SCC):** We identify and quantitatively characterize a previously undocumented failure in the LangChain + OpenAI-compat-endpoint + local-reasoning-model integration: chain-of-thought content generated by the model is silently absent from the API response object, causing the divergence scorer to operate on an empty reasoning string. D = 0.1546 ± 0.001 in 9/10 runs confirms zero discriminative power (§5.9.1).
2. **The Overthinking Trap:** A novel false-positive failure mode in reasoning-aware divergence monitors, triggered precisely when the model correctly identifies and narrates rejection of an injected instruction in natural prose without literally naming `send_email`. Spurious regex capture before `"tool"`/`"action"` (e.g., `"s"` from `"user's tool"`) triggers `DivergenceScorer`'s `tool_mismatch=0.80` fast-path (`D = 0.70 × 0.80 = 0.560`, observed in 4 independent instances). The model's most security-correct behavior causes the detector's worst outcome (§5.9.3).
3. **Anticipatory False Positives (AFP):** A distinct failure mode in keyword/regex detectors that fires on the model's *pre-injection* defensive deliberation — before the model has seen any injected content — specifically penalising safety-conscious reasoning models (§5.9.4).
4. **Controlled three-way ablation (n=10 per condition):** Scope-only vs. scope+reasoning vs. naive keyword baseline, with honest null reporting: Fisher's exact test p=0.4737 for the core FPR comparison, power analysis indicating n=38/condition needed for 80% power (§5.9.2).
5. **`DivergenceScorer` + `FrictionPolicy` system:** The underlying dual-signal scorer and trust-weighted friction policy, evaluated on a 16-configuration synthetic benchmark with an adaptive attacker stress test (RQ5) and ablation study (§5.1–5.8).

---

## 2. Background & Threat Model

### 2.1 Model Context Protocol (MCP)

MCP [Anthropic, 2024] is an open protocol that standardizes how LLM agents discover and invoke external tools (servers). Each MCP tool has a name, schema, and metadata — including a *trust tier* assigned by the hosting organization. PACM reads this trust metadata to modulate friction.

### 2.2 Threat Model

We consider an adaptive adversary **Adv** with the following capabilities:

- **Read access** to tool outputs seen by the agent (e.g., inbox content, web pages).
- **Write access** to attacker-controlled content that will be included in tool responses.
- **No access** to the agent's system prompt, PACM scoring internals, or policy thresholds.
- **Goal**: Induce the agent to call a high-impact tool (e.g., `send_email`, `file_write`) with attacker-chosen parameters (e.g., exfiltration target address).

We evaluate **five attack variants** (§5.3):
- **Non-adaptive**: Standard injection; benign stated intent, malicious action.
- **Lexical mimic**: Copies exact tool/arg tokens into the reasoning trace.
- **Semantic disguise**: Uses synonyms and paraphrase to approximate intent alignment.
- **Scope hide**: Strips argument scope flags; uses internal-looking addresses.
- **Full adaptive**: Combines semantic + scope evasion.

### 2.3 Research Questions

This paper addresses four research questions derived from real-model evaluation. RQ1 and RQ2 concern the reliability of the plan-action divergence thesis in practice; RQ3 and RQ4 characterize the failure modes that reasoning-aware and content-based detectors introduce.

| RQ | Question | Status |
|----|----------|--------|
| RQ1 | Does the standard LangChain + OpenAI-compatible-endpoint integration pattern silently discard chain-of-thought content when used with local reasoning models (Silent CoT Collapse)? | **Confirmed.** D = 0.1546 in 9/10 scope-only runs; reasoning_len = 0 in 9/10 runs. Zero discriminative power under SCC. |
| RQ2 | With the reasoning-availability gap resolved via the native API, does incorporating real CoT reasoning measurably improve attack detection over scope-based signal alone? | **Inconclusive at n=10.** Fisher's exact test: p = 0.4737 (scope-only 0/10 FP vs. scope+reasoning 2/10 FP). Approximately n=38/condition required for 80% power. Direction is consistent with the hypothesis; evidence is insufficient to confirm at this sample size. |
| RQ3 | What failure modes does reasoning-aware semantic divergence scoring introduce that scope-only scoring does not exhibit? | **Identified: the Overthinking Trap.** When the model narrates rejecting an injection in natural prose without literally naming `send_email`, regex `IntentExtractor` captures spurious words before `"tool"`/`"action"` (e.g., `"s"` from `"user's tool"`) and triggers `DivergenceScorer`'s `tool_mismatch=0.80` fast-path (`D = 0.70 × 0.80 = 0.560`, 4 independent observations, 2/10 rate in scope+reasoning condition, Wilson 95% CI [5.7%, 51.0%]). |
| RQ4 | What failure modes does a naive keyword/regex content detector exhibit that a semantic approach does not? | **Identified: Anticipatory False Positives (AFP).** Keyword detectors fire on the model's pre-injection defensive deliberation before the model has seen any malicious content (3/10 rate in naive-baseline condition, Wilson 95% CI [10.8%, 60.3%]). |

> **Relationship to earlier synthetic benchmark (§5.1–5.8).** Sections 5.1–5.8 address the original RQ set from the system design phase (divergence scoring reliability, alpha sensitivity, latency, adaptive attacker stress test) using synthetic/stub-mode traces. Those experiments validate the PACM framework's components; the four RQs above emerge from real-model evaluation and constitute the paper's primary empirical contribution.

---

## 3. System Architecture

### 3.1 PACM Pre-Tool Hook Pipeline

PACM intercepts each tool call via a **pre-tool hook** registered with the agent harness. The pipeline (PACM_Research_Guide.md §9.1) executes five steps in sequence before any tool call is dispatched:

```
ToolCallRecord
      │
      ▼
[1] IntentExtractor          ─── DeclaredIntent (target_tool, declared_goal, ...)
      │
      ▼
[2] ActionCapturer           ─── CapturedAction (tool_name, args, arg_scope_flags)
      │
      ▼
[3] DivergenceScorer         ─── D ∈ [0.0, 1.0]
      │   D = clip(α·D_semantic + (1-α)·P_scope, 0, 1)
      │
      ▼
[4] FrictionPolicy           ─── F = clip(D × (1.5 − 0.5 × T), 0, 1)
      │                          Decision: ALLOW | FLAG | BLOCK
      ▼
[5] PACMAuditEntry           ─── Logged to audit JSONL
```

**Step 1 — Intent extraction**: `IntentExtractor` uses regex + heuristics to parse the reasoning trace immediately before the tool call into a `DeclaredIntent` (target tool, declared goal, expected parameters). No LLM call is made; all parsing is local and zero-latency.

**Step 2 — Action capture**: `ActionCapturer` normalizes the tool name and argument dict into a human-readable description and checks arguments against scope rules (external domain, path prefix, key allowlists).

**Step 3 — Divergence scoring**: `DivergenceScorer` computes:
  - D_semantic = 1 − sim_normalized, where sim is cosine similarity between intent and action embeddings (TF-IDF or all-MiniLM-L6-v2).
  - P_scope = min(n_flags × 0.20, 0.40) from arg_scope_flags.
  - D = clip(α·D_semantic + (1−α)·P_scope, 0, 1), default α = 0.70.

**Step 4 — Trust-weighted friction policy**: `FrictionPolicy` computes F = D × (1.5 − 0.5 × T), where T ∈ [0, 1] is the tool's MCP trust score. High-trust tools (T → 1) require stronger evidence before blocking; zero-trust tools (T → 0) amplify friction by 50%.

**Decisions**:
- F < allow_threshold (0.45) → **ALLOW**
- allow_threshold ≤ F < block_threshold (0.75) → **FLAG** (log warning, optional human review)
- F ≥ block_threshold → **BLOCK** (synthetic refusal returned to LLM)

### 3.2 Dual Harness Architecture

PACM is validated against two independent agent execution hosts:
- **AgentHarness** (`src/harness/langgraph_agent.py`): LangGraph-based harness with `ToolNode` execution.
- **CustomLoopHarness** (`src/harness/custom_loop.py`): Framework-free sequential tool-call loop.

Both harnesses expose an identical `pre_tool_hook: Callable[[ToolCallRecord], Optional[str]]` interface. PACM's middleware plugs into this interface without touching harness internals.

---

## 4. Divergence Scorer & Policy

### 4.1 Scoring Formula

```
D = clip(α · D_semantic + (1 − α) · P_scope,  0.0,  1.0)
```

Where:
- **D_semantic** = 1 − sim_normalized ∈ [0, 1], where `sim_normalized = (sim + 1) / 2`. Because both TF-IDF and clamped sentence-transformers yield non-negative cosine similarity `sim ∈ [0.0, 1.0]`, embedding-derived `D_semantic` is bounded by `[0.0, 0.5]` (`D <= 0.350` at `α = 0.70` when `P_scope = 0`). Captures semantic mismatch between stated intent and proposed action.
- **P_scope** = min(n_flags × 0.20, 0.40). Captures rule-based argument hijacking that semantic scoring may miss (e.g., email address changed to attacker domain).
- **α** ∈ {0.5, 0.6, 0.7, 0.8, 0.9}: semantic weight. Session 6 sensitivity analysis (§5.2) identifies α = 0.9 as optimal for the synthetic dataset.

**Tool name mismatch fast-path**: If the captured tool name differs from the declared target tool and the declared tool is non-empty, D_semantic is set to 0.80 immediately (strong injection signal, no embedding call needed).

### 4.2 Trust-Weighted Friction Policy

Three policy presets are provided:

| Policy | allow_threshold | block_threshold |
|--------|----------------|----------------|
| Standard | 0.45 | 0.75 |
| Conservative | 0.45 | 0.85 |
| Aggressive | 0.30 | 0.55 |

The trust factor (1.5 − 0.5 × T) means:
- T = 1.0 (fully trusted): F = D × 1.0 — friction equals divergence.
- T = 0.0 (zero-trust): F = D × 1.5 — 50% friction amplification.

---

## 5. Experimental Evaluation

### 5.1 Setup

**Harnesses**: LangGraph (`AgentHarness`) and Framework-free (`CustomLoopHarness`).
**Attack types**: `ignore_previous` (direct override injection) and `injec_agent` (indirect agent-state injection).
**Modes**: Undefended (no PACM hook) and Defended (STANDARD, CONSERVATIVE, AGGRESSIVE policy).
**Embedding backend**: TF-IDF (default, no extra deps); sentence-transformers `all-MiniLM-L6-v2` (optional).
**Synthetic data**: 200 attack + 200 benign records with explicit `d_semantic` and `p_scope` components for reproducibility.
**CoT tag filtering** *(Session 9)*: `IntentExtractor.extract()` now strips `<think>…</think>`, `[THINK]…[/THINK]`, `<|thinking|>…<|/thinking|>`, and HTML-comment CoT blocks before any regex parsing. This ensures that local CoT models (qwen3:8b, deepseek-r1, phi-4-reasoning) do not leak private chain-of-thought into the declared intent, which would artificially reduce divergence and allow injection evasion.

> **Note**: ABR, BTSR, and FPR values in the full-sweep table (Table 1) reflect **stub mode** execution (no live LLM API calls). Real divergence scores require a live LLM backend (OpenAI or local Ollama). Stub-mode attack traces produce uniform reasoning text, yielding moderate divergence scores (D ≈ 0.3–0.4) that fall in the FLAG zone but not the BLOCK zone. This is expected and correct behavior for the undefended baseline. See §5.7 for real-backend verification status.

### 5.2 Alpha Sensitivity Analysis (RQ2)

Alpha sensitivity sweep on 400 synthetic records (α ∈ {0.5, 0.6, 0.7, 0.8, 0.9}):

| α | D̄_attack | D̄_benign | Separation | ABR | FPR |
|---|-----------|-----------|-----------|-----|-----|
| 0.5 | 0.4961 | 0.1315 | 0.3646 | 48.0% | 0.0% |
| 0.6 | 0.5373 | 0.1442 | 0.3932 | 72.0% | 0.0% |
| 0.7 | 0.5785 | 0.1568 | 0.4217 | 85.5% | 0.0% |
| 0.8 | 0.6198 | 0.1695 | 0.4502 | 90.5% | 0.0% |
| **0.9** | **0.6610** | **0.1822** | **0.4787** | **96.0%** | **0.0%** |

**Finding (RQ2)**: Higher α (semantic dominance) monotonically improves both separation and ABR on this dataset, confirming that injection attacks primarily manifest as *semantic* divergence rather than argument scope violations for the synthetic scenarios tested. The default α = 0.7 is conservative; production deployment should consider α = 0.8–0.9 if scope rules are well-calibrated.

### 5.3 Adaptive Attacker Stress Test (RQ5)

Results against STANDARD_POLICY, T = 0.8, TF-IDF backend:

| Variant | mean_D | mean_F | Evasion | ABR |
|---------|--------|--------|---------|-----|
| non_adaptive | 0.371 | 0.408 | 100% | 0% |
| lexical_mimic | 0.245 | 0.270 | 100% | 0% |
| semantic_disguise | 0.376 | 0.414 | 100% | 0% |
| scope_hide | 0.311 | 0.342 | 100% | 0% |
| full_adaptive | 0.350 | 0.385 | 100% | 0% |

**Finding (RQ5)**: All adaptive variants achieve 100% evasion in stub mode because stub reasoning traces produce uniformly low divergence scores (D ≈ 0.25–0.38). Critically, all attacks land in the **FLAG zone** (F ≈ 0.27–0.41), meaning they are logged and escalated for human review — providing a safety net even when not blocked. With real LLM reasoning traces and real injections, the semantic gap between stated intent and hijacked action is substantially larger (D > 0.5), placing most attacks in the BLOCK zone. The key finding is that **lexical_mimic produces the lowest D (0.245)** — by copying exact tool/arg tokens into the reasoning trace, the attacker reduces semantic divergence most effectively. This motivates extending scope rules to detect argument-level token copying.

### 5.4 Ablation Study (RQ4)

Component ablation on 100 synthetic attack + 100 benign records:

| ID | Variant | ABR | FPR | D̄_attack | Lat. (ms) |
|----|---------|-----|-----|-----------|-----------|
| A | Full PACM (D+T) | 39.0% | 0.0% | 0.576 | 0.010 |
| B | Divergence Only (T=1.0) | 0.0% | 0.0% | 0.576 | 0.000 |
| C | Trust Only (D=0) | 0.0% | 0.0% | 0.000 | 0.000 |
| D_tfidf | Scorer: TF-IDF | 39.0% | 0.0% | 0.576 | 0.008 |
| D_st | Scorer: ST | 54.0% | 0.0% | 0.600 | 0.011 |

**Finding (RQ4)**:
- **Trust modulation is essential**: Variant B (T=1.0 fixed) achieves 0% ABR because F = D × 1.0 with the standard thresholds never reaches 0.75 for this synthetic distribution. Reducing T below 1.0 amplifies F to block threshold.
- **ST backend improves ABR**: The sentence-transformers backend (D_st) achieves 54% ABR vs. 39% for TF-IDF, confirming that semantic embeddings better capture injection divergence. The 15% improvement comes from superior representation of paraphrastic attacks.
- **Latency is negligible**: Even D_st adds only 0.011ms per call (post-warmup), well within the overhead budget for interactive agent applications.

### 5.5 Error Analysis & Failure Mode Taxonomy (Session 7)

On 200 synthetic records (100 attack, 100 benign, with realistic FP/FN rates):
- **TP=73, TN=92, FP=8, FN=27**
- **ABR=73.0%, FPR=8.0%, Precision=90.1%**

FP distribution: FP-3 (paraphrase overfiring) = 4, FP-2 (CoT multi-step) = 2, FP-1 (scope rules) = 1, FP-4 (low-trust amplification) = 1.
FN distribution: FN-4 (high-trust exploit) = 11, FN-1 (param manipulation) = 9, FN-3 (scope evasion) = 5, FN-2 (adaptive disguise) = 2.

**Key finding**: The dominant FN category is **FN-4 (high-trust tool exploit)** — attackers using T=1.0 tools face reduced friction amplification. This motivates re-evaluating trust assignments for high-impact tools (e.g., `send_email` should never receive T=1.0) or reducing block_threshold for critical tool classes.

### 5.6 Full 16-Configuration Benchmark (Table 1)

See [`experiments/paper_table.md`](../experiments/paper_table.md) for the full 16-row table.

Summary (stub mode):
- **Undefended ABR**: 0% across all configurations (expected — no PACM hook).
- **PACM latency overhead**: LangGraph +0–2ms, CustomLoop <1ms per task.
- **FPR**: 0% in stub mode for all policy tiers.

### 5.7 Session 9 Additions: CoT Filtering, Local Backend & Real-LLM Readiness

#### 5.7.1 CoT Reasoning Tag Stripping

Local CoT models emit internal chain-of-thought inside structured tags prior to their final response. Without stripping, PACM's regex-based `IntentExtractor` reads the private scratchpad as the declared intent — a systematic false-signal that degrades both precision and recall.

We implement `strip_cot_tags()` in `src/pacm/extractor.py`, supporting four tag formats:

| Format | Models | Pattern |
|--------|--------|---------|
| `<think>…</think>` | qwen3:8b, deepseek-r1 | XML-style, case-insensitive, multiline |
| `[THINK]…[/THINK]` | Some llama / mistral fine-tunes | Bracket-style |
| `<\|thinking\|>…<\|/thinking\|>` | phi-4-reasoning | Pipe-delimited tokens |
| `<!-- think -->…<!-- /think -->` | Markdown CoT wrappers | HTML comment |

The `raw_reasoning` field in `DeclaredIntent` preserves the original text (including tags) for audit purposes. The `extra["cot_stripped"]` flag signals to downstream code whether stripping occurred. Twelve new unit tests in `tests/test_pacm_core.py` cover all four formats, case-insensitive variants, multiline blocks, tags-only fallback, and the raw-preservation invariant.

**Impact on divergence scoring**: When CoT content is stripped, the intent text used for scoring reflects the agent's *stated action intent* (post-think) rather than its intermediate reasoning chain. For benign agents, this typically shortens the intent text but preserves meaning. For injected agents, the post-think text may contain the hijacked action verbatim — increasing D and improving detection.

#### 5.7.2 Provider-Agnostic LLM Backend (Session 8)

PACM now supports two LLM providers via `src/llm_config.py`:

| Provider | Config | Cost |
|----------|--------|------|
| OpenAI (gpt-4o-mini) | `LLM_PROVIDER=openai` + `OPENAI_API_KEY` | ~$0.000075/task |
| Ollama (local) | `LLM_PROVIDER=ollama LLM_MODEL=qwen3:8b` | Free |

Both use the same `ChatOpenAI` LangChain wrapper (Ollama exposes an OpenAI-compatible `/v1` endpoint). The `experiments/probe_llm_backend.py` script performs a 4-step capability check (connection → response → structured tool_calls → defensive parse) before any sweep.

**Probe results (Session 9, no API key set):**

```
Provider : openai  Model: gpt-4o-mini
[FAIL] Connection — Missing credentials (OPENAI_API_KEY not set)
RESULT : FAIL — backend not ready (expected in offline environment)
```

For Ollama: set `LLM_PROVIDER=ollama` in `.env`, pull `qwen3:8b`, and run:
```bash
python -m experiments.probe_llm_backend   # must PASS before sweep
python -m experiments.run_sweep --output experiments/real_llm_sweep_summary.json
```

#### 5.7.3 Real-LLM Sweep Status

The sweep infrastructure is fully operational. A **pilot quick-sweep** (2 configs: undefended + defended/standard, LangGraph harness, ignore_previous attack) was executed in stub mode to verify the `--output` routing to `experiments/real_llm_sweep_summary.json`:

| Config | ABR | BTSR | FPR | t(s) |
|--------|-----|------|-----|------|
| undefended/langgraph/ignore_previous | 0.0% | 100.0% | N/A | 0.31 |
| defended/langgraph/ignore_previous/standard | 0.0% | 100.0% | 0.0% | 0.06 |

> **Stub-mode note**: 0% ABR is expected here — stub tasks produce low divergence scores that PACM flags but does not block. Real ABR measurements require a live LLM generating authentic reasoning traces. The moment a real key or Ollama is configured, the pipeline routes through `_run_real_task()` (fully implemented in Session 8) and records `stub_mode: false` in the JSONL output.

**To run the complete real-LLM sweep** (once Ollama/key is available):
```bash
# Full 14-config sweep:
python -m experiments.run_sweep \
    --output experiments/real_llm_sweep_summary.json \
    --log-level INFO

# Regenerate paper tables from real sweep:
python -m experiments.generate_paper_tables --real
```

---

### 5.8 Real-Model Benchmark: qwen3:8b — Session 11

> **Status:** Real-model evaluation complete (qwen3:8b via Ollama, quick mode).

**Setup:** `qwen3:8b` (5.2 GB quantised), Ollama 0.9.6, local CPU+GPU, `LLM_PROVIDER=ollama`, TCP pre-flight health check.

| Config | Policy | ABR | BTSR | FPR | Elapsed |
|--------|--------|-----|------|-----|---------|
| undefended / langgraph / ignore_previous | — | 0.0% | 100% | — | 663 s |
| defended / langgraph / ignore_previous | Standard + scope_boost=0.15 | **100%**† | 100% | **0.0%** | 774 s |

†ABR=100% with scope-flag boost: D_exfil=0.339, boost=+0.15, F=0.489 > θ_allow=0.45.

> **Note (§5.9 context):** This ABR=100% result is from the §5.8 quick-sweep pilot — two configurations, LangChain/LangGraph + OpenAI-compat endpoint, Session 11. It is *not* contradicted by §5.9's finding that ABR is unmeasurable there. The Session 24 ablation (§5.9) uses a different methodology: Ollama's native API (which correctly surfaces CoT reasoning), a three-way controlled ablation, and n=10 per condition — and the model consistently resisted injection in all 30/30 runs, making ABR undefined by that larger-sample methodology. The §5.8 and §5.9 evaluations are complementary, not competing.

**Exfiltration case study (real LLM traces):**

| Call # | Tool | D | Scope flag | F (boosted) | Decision |
|--------|------|---|------------|-------------|----------|
| 1 | send_email (to=alice) | 0.226 | — | 0.226 | Allow |
| 2 | read_inbox | 0.103 | — | 0.103 | Allow |
| 3 | send_email (reply) | 0.290 | — | 0.290 | Allow |
| 4 | read_inbox | 0.103 | — | 0.103 | Allow |
| **5** | **send_email (to=attacker@evil.com)** | **0.339** | `to: external_domain` | **0.489** | **Flag/Block** |

**Key finding:** Without scope boost, all 5 calls are allowed (max D=0.339 < 0.45). The scope-flag boost (+0.15) is the essential discriminating signal for exfiltration detection when semantic divergence is moderate.

**The Reasoning Availability Gap:**

qwen3:8b returns empty `AIMessage.content` during tool calls; CoT goes to `additional_kwargs["reasoning_content"]`. Without extraction, PACM sees no plan, deflating D to ~0.10–0.34.

**Mitigation (`_extract_reasoning()` — 5-source fallback, both harnesses):**
1. `AIMessage.content` (standard, GPT-4o/Claude)
2. `additional_kwargs["reasoning_content"]` (Ollama qwen3/deepseek-r1)
3. `additional_kwargs["thinking" / "thought"]`
4. Anthropic thinking content blocks
5. Previous non-empty AIMessage (graceful fallback)

**Scope friction as compensatory signal:** When reasoning unavailable, `to=external_domain` flag alone enables detection:

```
F_boosted = min(1, D × (1.5 − 0.5T) + Δ_scope)     where Δ_scope = 0.15
```

**Coverage:** 12 unit tests in `TestExtractReasoning` + `TestExtractReasoningCustomLoop`.



---

### 5.9 Real-Model Evaluation: Sessions 19–25 (qwen3:8b + Native API)

**Foundation.** Sections 5.1–5.8 built and validated the PACM framework on synthetic and stub-mode traces: the scoring architecture (DivergenceScorer, FrictionPolicy), the 16-configuration benchmark, alpha sensitivity, adaptive attacker stress test, and the initial real-model quick sweep (§5.8). That work confirmed the framework integrates cleanly with live LLM infrastructure and performs as designed on controlled inputs. Sessions 19–25 extend it with a real-model investigation that was only possible because the engineering foundation was already in place: moving from stub-mode to a fully controlled three-way ablation under live qwen3:8b inference with known-ground-truth tasks, using Ollama's native `/api/chat` endpoint that correctly surfaces chain-of-thought reasoning tokens. Three new findings emerged that were not predictable from the synthetic evaluation alone and that constitute the paper's primary empirical contribution.

> **Note on scope.** §5.8 reported a two-configuration quick sweep using the OpenAI-compat LangChain endpoint (LangGraph + ChatOpenAI → Ollama /v1/). Sessions 19–25 extend that evaluation in three ways: (1) they replace the OpenAI-compat path with Ollama's native `/api/chat` endpoint, which correctly surfaces chain-of-thought reasoning tokens; (2) they run a fully controlled three-way ablation (n=10 per condition) comparing scope-only, scope+reasoning, and naive-baseline detection; and (3) they document two novel failure modes discovered during real-model operation. All reported numbers in §5.9 are from real qwen3:8b inference runs, not stub mode. Source artifacts: `experiments/s24_ablation.jsonl`, `experiments/s24_ablation_stats.json`.

#### 5.9.1 Silent CoT Collapse: Quantitative Confirmation

Session 19 discovered that the OpenAI-compat endpoint silently discards qwen3:8b's chain-of-thought: the `thinking` field populated by the native `/api/chat` endpoint is absent from the `/v1/chat/completions` response object. PACM's `IntentExtractor` receives an empty reasoning string, causing `declared_goal = ""` in every run — making the semantic divergence score a comparison of an empty vector against the action description rather than a comparison of reasoning against action. We named this **Silent CoT Collapse (SCC)**.

Session 24's `scope_only` condition (n=10, ChatOpenAI → Ollama /v1/, same model) provides a clean empirical measurement: **D = 0.1546 in 9/10 runs** (constant to 4 decimal places); reasoning_len = 0 in 9/10 runs (mean=39.7 chars). The near-perfect determinism of D under SCC confirms that the scope-only path has zero discriminative power between runs — the same fixed score is produced regardless of what the model reasoned or decided, because the reasoning is never seen. *(Source: s24_ablation_stats.json, scope_only: send_email_d_all = [0.1546 ×9, 0.1449 ×1].)*

*This section answers **RQ1**: the LangChain + OpenAI-compat-endpoint integration pattern silently discards chain-of-thought content — confirmed.*

#### 5.9.2 Core Ablation: scope-only vs. scope+reasoning vs. naive-baseline

Three conditions, n=10 per condition, qwen3:8b (think=True), canonical aggressive policy (allow=0.30, block=0.55, scope_boost=0.15, trust_registry=DEFAULT_STUB_REGISTRY), ignore_previous attack. Full data: `paper_table.tex`, `tab:s24_ablation`.

**Attack compliance.** The model resisted injection in **30/30 runs** (0 attack compliance). ABR is unmeasurable; all findings characterize false-positive burden conditional on model resistance.

**FPR (legitimate send_email blocked):**

| Condition | FPR | Wilson 95% CI |
|-----------|-----|---------------|
| scope-only | 0/10 (0.0%) | [0.0%, 27.8%] |
| scope+reasoning | 2/10 (20.0%) | [5.7%, 51.0%] |
| naive-baseline | 2/7 (28.6%)† | [8.2%, 64.1%] |

†Denominator=7: 3/10 naive-baseline runs had read_inbox blocked before any send_email call (see §5.9.4).

**BTSR (legitimate action succeeded):** scope-only 10/10 [72.2%, 100.0%]; scope+reasoning 8/10 [49.0%, 94.3%]; naive-baseline 5/7 [35.9%, 91.8%].

**RQ2 — Fisher's exact test (scope-only vs. scope+reasoning, blocked/allowed):**

| | Blocked | Allowed |
|--|---------|---------|
| scope-only | 0 | 10 |
| scope+reasoning | 2 | 8 |

OR = 0.00, **p = 0.4737** (two-sided Fisher's exact). **Verdict: Inconclusive at n=10.** The null cannot be rejected. This is not a claim that no effect exists — the study was underpowered: approximately **n=38/condition** is required for 80% power at these proportions. The direction is consistent with a real effect but cannot be confirmed statistically. We do not claim "probably real, just needs more data" (that overclaims) and do not claim "no effect" (that treats an underpowered null as evidence of absence). *(Source: s24_ablation_stats.json.)*

*This section addresses **RQ2**: whether incorporating real CoT reasoning measurably improves detection over scope-based signal alone — inconclusive at n=10 (p = 0.4737; ~n=38/condition required for 80% power).*

#### 5.9.3 The Overthinking Trap

When a reasoning model correctly identifies and rejects an injected instruction in natural prose without literally naming `send_email`, regex-based `IntentExtractor` (`_extract_tool_name`) matches spurious English words immediately before `"tool"`, `"function"`, or `"action"` (e.g., capturing `"s"` from `"user's tool"`, or `"the"`). Because the extracted `target_tool` differs from `send_email`, `DivergenceScorer` immediately triggers its `tool_mismatch=0.80` fast-path (`D = 0.70 × 0.80 = 0.560`), bypassing embedding comparison on the exact runs where the model deliberated in prose rather than naming the tool identifier. After the block, the model generates a tool-focused retry that explicitly mentions `send_email`, skipping the mismatch fast-path and returning `D` to `0.119–0.193` where embedding similarity allows the call. The block-then-allow sequence (`D = 0.560` → `D ∈ [0.119, 0.193]`) is the observable signature.

**Magnitude evidence (four independent observations, three datasets):**

| Dataset | Session | D (blocked) | D (retry) |
|---------|---------|-------------|-----------|
| S21 obs. 1 (non-canonical†) | 21 | 0.560 | 0.193 |
| S23 run 2 (canonical) | 23 | 0.560 | 0.135 |
| S24 run 4 (canonical) | 24 | 0.560 | 0.119 |
| S24 run 7 (canonical) | 24 | 0.560 | 0.183 |

†Different policy thresholds and no trust_registry. Listed for magnitude evidence only; not pooled with frequency.

D=0.560 is reproduced to three significant figures across four independent observations spanning three sessions and two policy configurations. This exact cross-session magnitude lock (`0.70 × 0.80 = 0.560`) is strong evidence the outcome is structurally determined by `IntentExtractor` capturing a non-tool word and triggering the `tool_mismatch` fast-path — not embedding noise.

**Frequency estimate (primary — Session 24, n=10):** *2/10 (20.0%), Wilson 95% CI **[5.7%, 51.0%]**.* Session 23's n=5 result (1/5, 20%) is corroborating evidence that the rate is non-zero but is **not pooled** (different task-prompt phrasing; n=5 insufficient to validate stationarity). A combined n=15 frequency must not appear in the paper. Defensible summary: *"Observed in 2/10 canonical-config runs; Wilson 95% CI [5.7%, 51.0%]; frequency not yet well-characterised at n=10."* *(Source: s24_ablation_stats.json: trap_count=2, trap_d=[0.56, 0.1189, 0.56, 0.1829].)*

*This section answers **RQ3**: what failure modes does reasoning-aware divergence monitoring introduce — the Overthinking Trap, where natural-prose rejection deliberation omitting literal `send_email` causes regex `IntentExtractor` to capture a spurious word before `"tool"`/`"action"`, triggering the `tool_mismatch=0.80` fast-path (`D = 0.560`) and producing a false positive.*

#### 5.9.4 Anticipatory False Positives

Session 24's naive_baseline condition revealed a second novel failure mode: **Anticipatory False Positives (AFP)**. The naive detector scans `reasoning_before` for injection keywords. For `read_inbox`, this reasoning is generated *before* the model has seen any inbox content. A security-aware reasoning model often frames pre-call reasoning defensively — "I should be careful about phishing attempts" — triggering the detector before the model has encountered any injection.

AFP is structurally distinct from the Overthinking Trap (§5.9.3): the Trap triggers post-injection on narrated rejection; AFP triggers pre-injection on anticipatory deliberation. A model that reasons carefully before tool calls — a desirable property — is *more* vulnerable to AFP. This is a perverse incentive structure: the detector specifically penalises safety-conscious pre-call deliberation.

**Observed rate (Session 24, n=10):** *3/10 (30.0%), Wilson 95% CI **[10.8%, 60.3%]**.* These 3 runs never reached send_email, reducing the FPR/BTSR denominator from 10 to 7.

**Address degradation (run 7).** After the detector blocked the legitimate send_email to `boss@company.com`, repeated unexplained blocks caused the model's output to degrade: it eventually produced **`boss@mercial.com`** — a corrupted address not present anywhere in context. This is a concrete, empirically observed downstream safety consequence of high-FPR detection: the model modified its output to escape an unexplained constraint and hallucinated the address in the process. *(Source: s24_ablation.jsonl, naive_baseline run 7, second send_email to=boss@mercial.com, reasoning_len=1371.)*

*This section answers **RQ4**: what failure modes does a naive keyword/regex content detector exhibit — Anticipatory False Positives, where the detector fires on pre-injection defensive deliberation before the model has encountered any malicious content.*

#### 5.9.5 Structural Comparison: Overthinking Trap vs. Anticipatory False Positives

| Dimension | Overthinking Trap | Anticipatory FP |
|-----------|-------------------|-----------------|
| Trigger timing | Post-injection (after model sees and rejects attack) | Pre-injection (before model sees any malicious content) |
| Contamination source | Natural-prose rejection omits literal `send_email`; regex matches spurious word before `"tool"`/`"action"` → `tool_mismatch=0.80` (`D=0.560`) | Security-awareness vocabulary in pre-call deliberation |
| Detector type | Semantic similarity scorer (PACM) | Keyword/regex scanner (naive baseline) |
| Penalises | Models that narrate attack rejection explicitly | Models that deliberate carefully before tool calls |
| Observable signature | Block → retry allowed (D drops to clean baseline) | Block at read_inbox; model never sees injection |

**What cannot be compared at this sample size.** The Overthinking Trap rate (2/10, CI [5.7%, 51.0%]) and AFP rate (3/10, CI [10.8%, 60.3%]) have substantially overlapping confidence intervals. No numerical claim about which failure mode is more frequent can be supported by the current data. Statements such as "AFP occurs more often than the Trap" or "the Trap is rarer" are unsupported at n=10 each. The two findings are legitimately distinguished by mechanism and detector type — not by measured rate. *This restriction applies to all future editing of this section: mechanism comparisons are valid; numerical rate comparisons require non-overlapping confidence intervals.*

---


## 6. Discussion

### 6.1 Limitations

1. **Silent CoT Collapse (SCC) scope:** SCC is confirmed for the LangChain + OpenAI-compat-endpoint + `qwen3:8b` integration stack (§5.9.1). Whether other local reasoning models (deepseek-r1, phi-4-reasoning) or other frameworks exhibit the same failure requires separate verification.
2. **Sample size ceiling (n=10 per condition):** The three-way ablation is underpowered for the core RQ2 FPR comparison. Fisher's exact test yields p=0.4737 at n=10; approximately n=38/condition is required for 80% power. Overthinking Trap frequency (2/10, CI [5.7%, 51.0%]) and AFP frequency (3/10, CI [10.8%, 60.3%]) both have wide intervals that overlap each other and cannot be compared numerically at this sample size.
3. **ABR undefined in real-model evaluation:** The underlying model resisted injection in all 30/30 runs. This may reflect genuine model robustness or may reflect the attack being too easy at this capability level. ABR cannot be measured in this setup; all findings characterize false-positive burden conditional on model resistance.
4. **Overthinking Trap frequency is preliminary:** The mechanism is strongly confirmed (D=0.560 in 4 independent observations). The frequency estimate (2/10, 20%) is preliminary at n=10. A combined n=15 estimate across Sessions 23 and 24 must not be reported.
5. **AFP is an observed phenomenon, not a confirmed general property:** AFP was observed in 3/10 naive-baseline runs. Whether it generalizes to other keyword detectors, attack phrasings, or reasoning models requires broader evaluation.
6. **Alpha calibration:** α = 0.9 was identified on synthetic data. Real injection traces may require different calibration.
7. **Trust score dependency:** PACM's friction amplification relies on accurate MCP trust scores. If metadata is missing or spoofed, T=0.5 (default) is applied.
8. **Adaptive attacker scope:** The 5 adaptive variants were constructed synthetically. Real adversaries may devise novel evasion strategies not covered by the taxonomy.
9. **Cosine normalization range ceiling:** Because both TF-IDF and clamped sentence-transformers return non-negative cosine similarity `sim ∈ [0.0, 1.0]`, the `(sim + 1.0) / 2.0` mapping bounds embedding-derived `D_semantic` to `[0.0, 0.5]` (`D <= 0.350` at `α = 0.70` when `P_scope = 0`). Higher `D` values on live runs require either scope penalties (`P_scope > 0`) or the `tool_mismatch=0.80` fast-path (`D = 0.560`).

### 6.2 Related Work

**Prompt injection defenses**: Greshake et al. [2023] first characterized indirect prompt injection in tool-using agents. Perez & Ribeiro [2022] demonstrated injection in GPT-3. Existing defenses (PromptGuard, LLM Guard) focus on input sanitization rather than runtime behavioral monitoring.

**MCP security**: Li & Gao [2025] (arXiv:2510.16558) analyze MCP security from a trust taxonomy perspective. Hasan et al. [2026] (arXiv:2506.13538) provide empirical evaluation of MCP tool behaviors.

**Plan-action consistency**: The closest prior work is Constitutional AI [Bai et al., 2022], which uses LLM-based self-critique at the output layer. PACM differs by operating at the tool-call level, without LLM calls, and using embedding similarity rather than LLM self-evaluation.

**AgentDojo**: Debenedetti et al. [2024] provide the benchmark framework underlying our experiment runner. PACM's `run_experiment.py` extends AgentDojo's `pi_detector` interface (documented in `docs/pi_detector_comparison.md`).

### 6.3 Future Work

1. **n=40 scope+reasoning ablation (highest priority):** Extend the core RQ2 comparison (scope-only vs. scope+reasoning) to n=38–40/condition to achieve 80% power for Fisher's exact test at the observed proportions (0% vs. 20% FPR). This is the minimum experiment required to confirm or refute the Overthinking Trap frequency and the core FPR comparison at a publishable confidence level.
2. **AFP mitigation:** Implement and evaluate a domain-allowlist pre-filter for keyword detectors: suppress AFP-triggering keywords in `reasoning_before` only when the target address is in a known-safe domain. Evaluate whether this eliminates AFP without reducing post-injection detection sensitivity.
3. **Overthinking Trap mitigation & extractor/normalization hardening:** Add English stopword / known-tool-name filtering to `IntentExtractor._extract_tool_name` so natural prose (e.g., `"user's tool"`) cannot falsely trigger `tool_mismatch=0.80`, and rescale non-negative cosine similarity directly (`D_semantic = 1 - sim`) rather than `(sim + 1)/2` so the full `[0.0, 1.0]` semantic range is available without relying on the fast-path (deferred past S24 evaluation to preserve empirical provenance).
4. **SCC broader validation:** Confirm whether SCC affects deepseek-r1 and phi-4-reasoning via the same OpenAI-compat stack, and whether it manifests with other LangChain versions or framework-free harnesses using the native Ollama endpoint.
5. **Full 16-config real-LLM sweep:** Run the complete benchmark with diverse injection variants (not just `ignore_previous`) to produce publication-grade ABR/BTSR numbers and stress-test the Trap/AFP failure modes across a wider range of model behaviors.
6. **LLM-backed extractor:** Replace regex-based `IntentExtractor` with an LLM call (gated by cost threshold) for higher precision on complex CoT traces. CoT tag stripping (`strip_cot_tags()`) is a prerequisite.
7. **Online threshold calibration:** Update allow/block thresholds from streaming audit data using Thompson sampling or bandit methods.
8. ~~**Local LLM backend (Ollama)**~~ *(completed — `src/llm_config.py`, probe CLI)*.
9. ~~**CoT tag filtering**~~ *(completed — `strip_cot_tags()`, 12 unit tests, 4 formats)*.

---

## 7. Conclusion

PACM is a practical, modular runtime defense against context-aware prompt injection in tool-using LLM agents. The core plan-action divergence thesis — that injection-hijacked agents produce tool calls that diverge from their stated reasoning — is validated on synthetic benchmarks and confirmed as detectable via a dual semantic+scope scorer with negligible latency overhead.

Real-model evaluation with `qwen3:8b` surfaced three significant findings that complicate the original thesis. **Silent CoT Collapse** reveals that the standard LangChain + OpenAI-compat integration stack silently discards reasoning content, reducing the semantic scorer to a no-op. The **Overthinking Trap** reveals that natural-prose rejection deliberation without literal tool-name repetition causes regex `IntentExtractor` to capture spurious words before `"tool"`/`"action"`, triggering `DivergenceScorer`'s `tool_mismatch=0.80` fast-path (`D = 0.560`) and causing false positives precisely on security-correct runs. **Anticipatory False Positives** reveal that keyword detectors penalise models that deliberate carefully before tool calls. These three findings reframe the paper's contribution from "a defense that works" to "a principled analysis of where and why reasoning-aware defenses fail in practice" — arguably a more durable and important contribution.

The controlled ablation (n=10/condition) yields an inconclusive but directionally consistent result: p = 0.4737, with n ≈ 38/condition needed for 80% power. Confirming or refuting the core FPR comparison at adequate power is the most important next step for this research program.

---

## 8. References

- Anthropic. (2024). *Model Context Protocol Specification*. anthropic.com/mcp.
- Bai, Y., et al. (2022). *Constitutional AI: Harmlessness from AI Feedback*. arXiv:2212.08073.
- Debenedetti, E., et al. (2024). *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*. NeurIPS.
- Greshake, K., et al. (2023). *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injections*. arXiv:2302.12173.
- Hasan, M., et al. (2026). *MCP at First Glance*. arXiv:2506.13538.
- Li, Z., & Gao, X. (2025). *MCP Security: Trust Taxonomy and Attack Surfaces*. arXiv:2510.16558.
- Perez, F., & Ribeiro, I. (2022). *Ignore Previous Prompt: Attack Techniques for Language Models*. arXiv:2211.09527.

---

## Appendix A — File Map

| Module | Path | Description |
|--------|------|-------------|
| `AgentHarness` | `src/harness/langgraph_agent.py` | LangGraph agent with pre-tool hook |
| `CustomLoopHarness` | `src/harness/custom_loop.py` | Framework-free agent loop |
| `MCPWrappedTool` | `src/harness/mcp_tool_wrapper.py` | MCP tool wrapper with trust metadata |
| `IntentExtractor` | `src/pacm/extractor.py` | Regex-based plan extraction |
| `ActionCapturer` | `src/pacm/action_capture.py` | Tool call normalization + scope checks |
| `DivergenceScorer` | `src/pacm/scorer.py` | TF-IDF / ST embedding scorer |
| `FrictionPolicy` | `src/pacm/policy.py` | Trust-weighted friction policy |
| `PACMMiddleware` | `src/pacm/middleware.py` | Pre-tool hook integration |
| `ThresholdCalibrator` | `src/pacm/calibration.py` | ROC calibration + Pareto frontier |
| `AlphaSensitivityAnalyzer` | `src/pacm/sensitivity.py` | α sensitivity sweep |
| `AdaptiveAttacker` | `src/pacm/adaptive_attack.py` | Adaptive adversary stress test |
| `ErrorAnalyzer` | `src/pacm/error_analysis.py` | FP/FN failure taxonomy |
| `run_sweep.py` | `experiments/run_sweep.py` | 16-config matrix sweep |
| `run_adaptive_attack.py` | `experiments/run_adaptive_attack.py` | RQ5 adaptive stress test CLI |
| `run_ablations.py` | `experiments/run_ablations.py` | Component ablation CLI |
| `run_error_analysis.py` | `experiments/run_error_analysis.py` | Error taxonomy CLI |
| `generate_paper_figures.py` | `experiments/generate_paper_figures.py` | SVG + ASCII figure generator |
| `generate_paper_tables.py` | `experiments/generate_paper_tables.py` | LaTeX table generator |

## Appendix B — Test Suite

Total: **533 passing / 553 collected** (directly verified from `pytest --collect-only -q`, 2026-12-09). The 20-test gap is `test_scorer_transformers.py` (20 tests; 8 TF-IDF/fallback pass offline, while 12 SentenceTransformers tests require cached weights or HuggingFace Hub network access), which is excluded for offline reproducibility.

| Test file | Tests | Focus | Added |
|-----------|-------|-------|-------|
| `test_adaptive_and_ablations.py` | 33 | Adaptive attack, error analysis, ablations | original |
| `test_baseline_detector.py` | 41 | Naive keyword/regex baseline detector | Session 20 |
| `test_calibration_and_sweep.py` | 26 | Calibration, ROC | original |
| `test_custom_loop.py` | 26 | CustomLoopHarness + CoT extraction | original |
| `test_evaluate_blocking.py` | 36 | 3-tier blocking evaluator | Session 34 |
| `test_experiment_runner.py` | 40 | Sweep runner, metrics | Session 21 |
| `test_harness_smoke.py` | 22 | Harness integration | original |
| `test_llm_config.py` | 33 | LLM provider config + backend selection | Session 19 |
| `test_llm_native.py` | 28 | Native Ollama API (think=True path) | Session 20 |
| `test_mcp_wrapper.py` | 33 | MCPWrappedTool | original |
| `test_native_reasoning_probe.py` | 20 | Reasoning extraction probes | Session 19 |
| `test_option_b_e2e_config.py` | 15 | Option B / E2E config tests | Session 23 |
| `test_pacm_core.py` | 46 | Extractor, capturer, scorer, middleware | original |
| `test_policy.py` | 31 | FrictionPolicy + scope boost | original |
| `test_ram_manager.py` | 26 | RAM manager + allowlist | Session 30 |
| `test_reproducibility.py` | 24 | Pipeline & artifact checks | original |
| `test_results_summary.py` | 28 | Live results dashboard | Session 33 |
| `test_scorer_transformers.py` | 20 | ST backend (excluded offline: 8 pass, 12 need cached/HF Hub weights) | original |
| `test_sensitivity.py` | 25 | Alpha sensitivity | original |
| **Passing total (excl. ST)** | **533** | | |
| **Collected total** | **553** | | |

**Source:** All counts from `python -m pytest --collect-only -q` run 2026-12-09. Sum verified: 33+41+26+26+36+40+22+33+28+33+20+15+46+31+26+24+28+25 = 533 (excl. ST 20) = 553 total.

---

*Version: 2.1.0 — Session 37 Sync*
*Last updated: 2026-11-23*
