# AetherMind-Sovereign (AMS)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=for-the-badge&logo=streamlit)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-purple?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Research%20Grade-gold?style=for-the-badge)

**A 1-Bit Recursive Large Action Model Framework for Autonomous Multi-Document Knowledge Synthesis**

*Designed for IEEE / ACM publication-grade research reproducibility*

</div>

---

## 🌌 Overview

**AetherMind-Sovereign (AMS)** is a research-grade autonomous reasoning framework that deploys a **Recursive Large Action Model (LAM)** loop on severely constrained hardware (<8 GB RAM) by leveraging 1-bit quantised LLMs (BitNet b1.58 / llama.cpp GGUF). The system autonomously plans, searches, reads, verifies, resolves conflicts, generates hypotheses, self-reflects, and synthesises structured knowledge reports — without human intervention.

### Key Innovations

| Feature | Description |
|---|---|
| **9-Action LAM Loop** | PLAN → SEARCH → READ → VERIFY → HYPOTHESIZE → RESOLVE_CONFLICT → REFLECT → SYNTHESIZE |
| **4-Layer Sovereign Watchdog** | Pydantic v2 schema → allow-list → query bounds → rate-limit hooks |
| **Dual-Strategy Verification** | Stop-word-filtered lexical overlap + SentenceTransformer cosine similarity |
| **Borda-Count Conflict Resolution** | Credibility × recency ranking with polarity-aware conflict detection |
| **Self-Reflection Pass** | Autonomous meta-critique of generated syntheses |
| **Hypothesis Generation** | Produces testable scientific hypotheses from research context |
| **NetworkX Reasoning DAG** | Critical-path detection, Mermaid export, provenance chain, Cytoscape JSON |
| **Graceful Degradation** | Full mock pipeline operates without any GPU or GGUF model |

---

## 🏗️ Architecture

```
AetherMind-Sovereign/
├── core/
│   ├── config.py          # Pydantic-Settings v2 centralised config
│   ├── models.py          # Domain models (ActionType enum, AgentState, SynthesisReport)
│   ├── inference.py       # LlamaInference wrapper + MockLLM + prompt templates
│   ├── watchdog.py        # 4-layer SovereignWatchdog security layer
│   └── telemetry.py       # Structured JSON logging + rotating file handler
├── agents/
│   ├── controller.py      # RecursiveLAM orchestrator with streaming callback
│   └── actions.py         # ActionExecutor (all 9 action types)
├── memory/
│   ├── vector_db.py       # ChromaDB + SentenceTransformer memory layer
│   └── reasoning_graph.py # NetworkX DAG with Mermaid & provenance export
├── verification/
│   ├── engine.py          # VerificationEngine (lexical + semantic)
│   └── conflict_resolution.py  # ConflictResolutionEngine (Borda count)
├── ui/
│   └── app.py             # 4-page premium Streamlit dashboard
├── experiments/
│   └── benchmark.py       # Benchmark suite with JSON report output
├── main.py                # Entry point
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/bnssaanirudh/Athermind-Soverign.git
cd Athermind-Soverign
pip install -r requirements.txt
```

### 2. Configure (Optional)

```bash
cp .env.example .env
# Edit .env — at minimum set MODEL_PATH if you have a GGUF model
```

> **No model?** AMS runs a fully functional **MockLLM** pipeline out of the box — zero GPU required.

### 3. Launch Dashboard

```bash
python main.py
# → Opens at http://localhost:8503
```

### 4. Run Benchmarks

```bash
python experiments/benchmark.py
```

---

## 🧠 Using a Real GGUF Model

Download any GGUF model and point AMS at it:

```bash
# Example: LLaMA-3 8B Q4
wget https://huggingface.co/.../Meta-Llama-3-8B-Instruct.Q4_K_M.gguf -O models/model.gguf

# Set in .env:
MODEL_PATH=./models/model.gguf
N_GPU_LAYERS=-1   # Full GPU offload on CUDA
```

Compatible models: **BitNet b1.58**, **LLaMA-3**, **Mistral**, **Phi-3**, any GGUF.

---

## 📊 Action Type Reference

| Action | Purpose |
|---|---|
| `PLAN` | Decompose goal into ordered sub-tasks |
| `SEARCH` | Semantic nearest-neighbour search in ChromaDB |
| `READ` | Ingest document fragment into vector store + extract claim |
| `VERIFY` | Dual-strategy claim verification against source pool |
| `HYPOTHESIZE` | Generate 3 testable scientific hypotheses |
| `RESOLVE_CONFLICT` | Borda-count conflict resolution across claims |
| `REFLECT` | Self-critique of current synthesis quality |
| `RETRIEVE` | Targeted single-document fetch |
| `SYNTHESIZE` | Produce structured SynthesisReport (terminal action) |

---

## 🔒 Security Model (Sovereign Watchdog)

```
User Input → LLM Response → [Layer 1: Pydantic v2 Schema]
                          → [Layer 2: ActionType Allow-list]
                          → [Layer 3: Query Length Bounds (1–2048 chars)]
                          → [Layer 4: Rate-Limit Hook]
                          → ActionExecutor
```

Prevents prompt-injection attacks from causing arbitrary or undefined action execution.

---

## 📐 Verification Engine

**Lexical Overlap** (always active):
```
score_lex = |tokens(claim) ∩ tokens(source)| / |tokens(claim)|
            (stop-words excluded via 50-word list)
```

**Semantic Similarity** (when `ENABLE_SEMANTIC_VERIFY=true`):
```
score_sem = cosine(encode(claim), encode(source))
```

**Combined Score**:
```
score = 0.4 × score_lex + 0.6 × score_sem
```

Claims with `score ≥ SEMANTIC_VERIFY_THRESHOLD (0.60)` → `VERIFIED`  
Claims with `score ≥ CLAIM_VERIFY_THRESHOLD (0.30)` → `UNVERIFIED`  
Below threshold → `REJECTED`

---

## 🗂️ Research Context

This framework addresses the challenge of **autonomous multi-document reasoning under hardware constraints** — a critical gap identified in:
- Retrieval-Augmented Generation (RAG) literature
- LLM quantisation research (1-bit / BitNet)
- Autonomous agent planning (ReAct, Toolformer, ALFWorld)
- Scientific claim verification (FactCC, SummaC)

AMS contributes a unified architecture combining all four domains with a novel **Recursive LAM loop** and **Sovereign security layer** — suitable for submission to IEEE Transactions on Neural Networks, ACM SIGKDD, or EMNLP.

---

## 📋 Requirements

- Python 3.10+
- `pydantic>=2.0`, `pydantic-settings>=2.0`
- `chromadb>=0.4.0`, `sentence-transformers>=2.2.0`
- `streamlit>=1.32.0`, `plotly>=5.0`
- `networkx>=3.0`
- `llama-cpp-python` *(optional — for real GGUF inference)*

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built for IEEE/ACM research publication · AetherMind-Sovereign © 2025
</div>
