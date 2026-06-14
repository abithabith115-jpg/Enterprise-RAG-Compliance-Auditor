# 🚀 Enterprise RAG Automation Platform

> **Production-grade, process-driven RAG system** — NOT a chatbot.  
> Designed for document corpus analysis at 5,000+ page scale with enterprise security, sub-3s latency targets, and graceful degradation.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **Dynamic Document Indexing** | CRUD operations on 5,000+ page corpora with page-level granularity |
| 🔍 **2-Stage Retrieval Pipeline** | Vector search (50–100 candidates) → Cross-encoder reranking (top 5) |
| 🧠 **3 Workflow Modes** | Compliance Auditor · Research Assistant · Support Router |
| 🤔 **3 Reasoning Frameworks** | Chain of Thought · Tree of Thoughts · ReAct |
| 🛡️ **Graceful Degradation** | 4-provider LLM failover (Gemini → OpenAI → Anthropic → Ollama) |
| ⚡ **Circuit Breaker** | Auto-isolates failing providers, auto-recovers after 5 min |
| 🔒 **Enterprise Security** | Input sanitization, output guardrails, full audit trail (SQLite) |
| 📊 **Real-Time Monitoring** | WebSocket progress streaming, Prometheus `/metrics` endpoint |
| 🖥️ **SPA Frontend** | Dark-mode dashboard with live API connection indicator |

---

## 🏗️ Architecture

```
Browser (SPA — HTML/CSS/JS)
    ↕ REST API + WebSocket
FastAPI Backend (Python 3.10+)
    ├── Document Index Manager    ← FAISS + Semantic Chunker (512-1024 tok, 20% overlap)
    ├── Retrieval Pipeline        ← Vector Search → Cohere/FlashRank Reranker → Compressor
    ├── Workflow Engine           ← CoT / ToT / ReAct prompts per workflow mode
    ├── LLM Manager               ← Gemini 2.5-flash → GPT-4o-mini → Claude → Ollama
    ├── Guardrails                ← Input scan + output hallucination check
    ├── Audit Logger              ← Every query logged to SQLite with full trace
    └── Monitoring                ← System health, circuit breaker state, latency metrics
```

---

## 🚀 How to Run (Quick Reference)

### Step 1 — Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 2 — Configure API Keys

Add **at least one** LLM key to your `.env` file:

| Provider | Variable | Free? | Where to get |
|---|---|---|---|
| **Google Gemini** ⭐ | `GOOGLE_API_KEY` | ✅ Free | [ai.google.dev](https://ai.google.dev) |
| OpenAI | `OPENAI_API_KEY` | ❌ Paid | [platform.openai.com](https://platform.openai.com) |
| Anthropic | `ANTHROPIC_API_KEY` | ❌ Paid | [console.anthropic.com](https://console.anthropic.com) |
| Ollama (Local) | *(none needed)* | ✅ Free | Run `ollama run llama3.1:8b` |

> **Recommended for getting started:** Google Gemini — free API key from [Google AI Studio](https://ai.google.dev).  
> The system uses **automatic failover**: Gemini → OpenAI → Anthropic → Ollama.

Minimum `.env` entry:
```env
GOOGLE_API_KEY=your-google-ai-studio-key     # ← Recommended (free tier available)
# OR
OPENAI_API_KEY=your-openai-key
# OR
ANTHROPIC_API_KEY=your-anthropic-key
```

### Step 3 — Start the Backend *(Terminal 1)*
```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

### Step 4 — Start the Frontend *(Terminal 2)*
```powershell
cd frontend
python -m http.server 8080
```

### Step 5 — Open in Browser

Navigate to **http://localhost:8080**

✅ The `API Connected: LIVE` badge should appear at the bottom-left.

### Live URLs

| Service | URL | Description |
|---|---|---|
| Frontend Dashboard | http://localhost:8080 | Main UI |
| Backend API | http://localhost:8000 | REST API root |
| Swagger UI | http://localhost:8000/docs | Interactive API explorer |
| Health Check | http://localhost:8000/api/health | Provider health status |
| Metrics | http://localhost:8000/metrics | Prometheus metrics |

> **Tip:** Visit http://localhost:8000/docs for the full interactive Swagger UI — test every endpoint directly from the browser without writing any code.

---

## 📁 Project Structure

```
RAG_SYSTEM/
├── backend/
│   ├── main.py              ← FastAPI app, routes, WebSocket
│   ├── config.py            ← Pydantic settings (reads .env)
│   ├── models.py            ← All Pydantic data models
│   ├── document_index.py    ← Chunker, EmbeddingProvider, VectorStore, IndexManager
│   ├── retrieval_pipeline.py ← 2-stage Retrieve & Rerank
│   ├── workflow_engine.py   ← CoT/ToT/ReAct workflow implementations
│   ├── llm_manager.py       ← Multi-provider LLM with circuit breakers
│   ├── guardrails.py        ← Input/output security checks
│   ├── audit_logger.py      ← SQLite audit trail
│   └── monitoring.py        ← Health checks and metrics
├── frontend/
│   ├── index.html           ← Single-page application shell
│   ├── app.js               ← All UI logic, API calls, WebSocket
│   └── styles.css           ← Complete dark-mode design system
├── data/                    ← Runtime data (gitignored)
│   ├── uploads/             ← Uploaded document files
│   ├── faiss_index/         ← Persisted FAISS vector index
│   ├── audit.db             ← SQLite audit database
│   └── reports/             ← Generated analysis exports
├── .env                     ← Your credentials (gitignored)
├── .env.example             ← Template (safe to commit)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 🔑 LLM Provider Setup

| Provider | Key Variable | Free Tier | Notes |
|----------|-------------|-----------|-------|
| **Google Gemini** | `GOOGLE_API_KEY` | ✅ Yes | Get from [ai.google.dev](https://ai.google.dev) · Use `gemini-2.5-flash` |
| OpenAI | `OPENAI_API_KEY` | ❌ Paid | `gpt-4o-mini` recommended |
| Anthropic | `ANTHROPIC_API_KEY` | ❌ Paid | `claude-3-5-sonnet-20241022` |
| Ollama (Local) | None needed | ✅ Free | Run `ollama run llama3.1:8b` |

**Recommended for getting started:** Google Gemini (free API key from Google AI Studio).

---

## 📖 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Platform info |
| `/api/health` | GET | System health + provider status |
| `/api/documents` | GET | List all indexed documents |
| `/api/documents/upload` | POST | Upload and index documents (multipart) |
| `/api/documents/{id}` | DELETE | Remove a document and its chunks |
| `/api/documents/{id}/page/{n}` | PUT | Update a single page without full reindex |
| `/api/query` | POST | Execute a RAG workflow query |
| `/api/audit` | GET | Retrieve audit log entries |
| `/ws/progress/{doc_id}` | WS | Real-time indexing progress stream |
| `/metrics` | GET | Prometheus metrics |

### Query Request Body
```json
{
  "query": "What are the GDPR data retention requirements?",
  "workflow_mode": "research_assistant",    // compliance_auditor | research_assistant | support_router
  "reasoning_mode": "chain_of_thought",    // chain_of_thought | tree_of_thoughts | react
  "session_id": "optional-session-id",
  "doc_ids": ["optional", "filter", "list"]
}
```

---

## 🐳 Docker Deployment

```bash
docker-compose up --build
```

---

## ⚙️ Configuration Reference (`.env`)

```env
# LLM Providers
GOOGLE_API_KEY=...         GEMINI_MODEL=gemini-2.5-flash
OPENAI_API_KEY=...         OPENAI_MODEL=gpt-4o-mini
ANTHROPIC_API_KEY=...      ANTHROPIC_MODEL=claude-3-5-sonnet-20241022

# Retrieval Settings
RETRIEVAL_TOP_K=75         # Stage 1 candidates
RERANK_TOP_N=5             # Final results after reranking
RERANK_THRESHOLD=0.7       # Minimum relevance score
CHUNK_SIZE=768             # Tokens per chunk (512–1024)
CHUNK_OVERLAP=0.2          # 20% overlap between chunks

# Circuit Breaker
CB_FAILURE_THRESHOLD=3     # Failures before provider isolation
CB_RECOVERY_TIMEOUT=300    # Seconds before auto-recovery
```

---

## 🔧 Troubleshooting

**`FAISS dimension mismatch`** — Delete `data/faiss_index/` and restart. This happens when switching between embedding providers.

**`DLL load failed` (PyMuPDF/fitz)** — Known Windows issue. The system automatically uses `unstructured` → `pypdf` fallback for PDF parsing.

**`Provider: DEGRADED`** — All LLM API keys are invalid/quota-exhausted. Check your `.env` credentials. The system still returns retrieved source documents.

**`API Connected: DEMO`** — Backend is not reachable. Ensure `uvicorn` is running on port 8000.

---

## 📊 Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| Retrieval latency | < 500ms | Vector search + reranking |
| End-to-end latency | < 3s | With fast LLM (Gemini Flash) |
| Document corpus | 5,000+ pages | FAISS scales linearly |
| Concurrent requests | 50+ | Async FastAPI + asyncio |
| Chunk granularity | Page-level | No cross-page boundaries |
