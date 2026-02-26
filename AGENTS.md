# AGENTS.md — TESLA RAGNAROK Cognitive Map

## 1) System Identity
TESLA RAGNAROK is a governance-first financial multimodal RAG system for regulated document analysis (SEC filings, shareholder letters, financial tables, figures, and slides).

It is designed to produce auditable, financially coherent answers grounded in deterministic truth data plus retrieval evidence.

It is **not**:
- A generic chatbot.
- A vector-only semantic search demo.
- A free-form agent system that can override accounting truth rules.
- A playground where ingestion or arbitration invariants can be relaxed.

Primary objective: preserve financial correctness and lineage under production-like constraints.

## 2) Architectural Layers
### DocumentProcessor
- Ingests source documents and prepares parseable artifacts.
- Handles document-level metadata used later for governance and period attribution.

### DataRefinery
- Core intelligence layer for metric extraction and normalization.
- Applies regex + heuristic extraction, confidence estimation, deduplication, and batching.
- Must remain the canonical bridge between raw document chunks and truth metrics.

### TableProcessorFactory
- Specialized table parsing path for structured financial data.
- Activated for table-like chunks to improve numeric fidelity while preserving fallback behavior.

### Truth Store
- Authoritative structured metric store (SQLite-backed).
- Enforces arbitration and lineage (including supersession history).
- Serves deterministic financial facts used for KPI-grounded answers.

### Vector Store
- Embedding-based retrieval memory for narrative and contextual evidence.
- Supports evidence discovery, not truth arbitration.

### Query Engine
- Orchestrates routing across truth retrieval, vector retrieval, evidence assembly, and response generation.
- Produces runtime telemetry and structured response artifacts.

### FinancialAuditEngine
- Deterministic audit/validation layer for coherence checks and financial guardrails.
- Prevents unsupported narrative claims from bypassing structured constraints.

## 3) Financial Governance Principles
Governance arbitration is mandatory:
- Authority weight arbitrates before confidence.
- Confidence is a tie-breaker inside the same authority tier.
- Amendment-class documents are corrective and can override prior rows for the same metric key.
- Truth Store state reflects regulatory truth hierarchy, not ingestion order.

Lineage requirements:
- Superseded records are preserved in history.
- Replacements must remain traceable and explainable.

## 4) Non-Negotiable Rules for Agents
- Do not bypass DataRefinery for metric ingestion.
- Do not weaken or remove Truth Store arbitration behavior.
- Do not remove FinancialAuditEngine from answer validation paths.
- Do not convert the system into vector-only retrieval for financial facts.
- Do not treat LLM confidence as stronger than structured truth.
- Do not drop lineage/supersession tracking semantics.
- Do not introduce paths that allow ungrounded hallucinated KPI outputs.

## 5) Reasoning Expectations
When generating or evaluating answers:
- Structured Truth Store metrics are primary evidence for numeric claims.
- Vector chunks are secondary context for narrative explanation and source support.
- LLM outputs must remain bounded by deterministic validation and governance rules.
- If narrative conflicts with structured truth, truth-layer facts take precedence.
- Financial claims should always be source-attributable and period-consistent.

## 6) Performance & Safety Constraints
Operational behavior to preserve:
- Batch-oriented ingestion to reduce lock contention and improve throughput stability.
- Regex gating to avoid unnecessary heavy extraction work on non-numeric lines.
- Multimodal graceful degradation: if specialized extractors are unavailable, fallback paths must preserve ingestion continuity.
- Runtime safety over feature complexity: maintain deterministic behavior under concurrent query/ingestion load.

## 7) Solo-Project Tradeoffs (Observed, Intentional)
Current production-oriented tradeoffs include:
- Monolithic in-process orchestration (no service split).
- SQLite-backed truth persistence with governance-focused arbitration.
- Local/runtime telemetry state for parse/retrieve/generate observability.
- Background processing kept lightweight for founder-operable deployment.

These tradeoffs are part of the system operating model and should be respected during agent work.

## 8) How Future AI Agents Should Analyze This Repository
Execution order for reliable understanding:
1. Start from governance: identify arbitration and truth precedence rules first.
2. Read truth schema and persistence contracts before touching ingestion assumptions.
3. Trace ingestion flow end-to-end:
   DocumentProcessor -> DataRefinery -> TableProcessorFactory -> Truth Store + Vector Store.
4. Validate how Query Engine merges truth retrieval and vector evidence.
5. Confirm FinancialAuditEngine guardrails on final response behavior.
6. Treat this repository as production-oriented AI infrastructure with audit constraints, not a tutorial RAG template.

Agent posture:
- Preserve invariants first.
- Make decisions that maintain determinism, lineage, and financial correctness.
