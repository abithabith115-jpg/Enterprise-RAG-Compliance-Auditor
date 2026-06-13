"""
backend/models.py — Pydantic Data Models
All request/response schemas and internal data structures.
"""
from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field
import uuid


# ══════════════════════════════════════════════════════════════
#  Enums
# ══════════════════════════════════════════════════════════════

class WorkflowMode(str, Enum):
    COMPLIANCE_AUDITOR = "compliance_auditor"
    RESEARCH_ASSISTANT = "research_assistant"
    SUPPORT_ROUTER = "support_router"


class ReasoningMode(str, Enum):
    COT = "chain_of_thought"
    TOT = "tree_of_thoughts"
    REACT = "react"


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    VECTORIZING = "vectorizing"
    INDEXED = "indexed"
    ERROR = "error"


class ProviderStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    CIRCUIT_OPEN = "circuit_open"


class SecurityCheckResult(str, Enum):
    CLEAN = "clean"
    FLAGGED = "flagged"
    BLOCKED = "blocked"


# ══════════════════════════════════════════════════════════════
#  Document Models
# ══════════════════════════════════════════════════════════════

class DocumentChunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str
    filename: str = ""            # Original filename for citation display
    page_num: int
    content: str
    token_count: int = 0
    embedding: Optional[list[float]] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexEntry(BaseModel):
    doc_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    total_pages: int = 0
    total_chunks: int = 0
    status: DocumentStatus = DocumentStatus.PENDING
    version: int = 1
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    last_modified: datetime = Field(default_factory=datetime.utcnow)
    file_size_bytes: int = 0
    error_message: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentPage(BaseModel):
    doc_id: str
    page_num: int
    content: str
    chunk_ids: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: int = 1


class IndexingProgress(BaseModel):
    doc_id: str
    filename: str
    stage: DocumentStatus
    progress_pct: float = 0.0
    pages_processed: int = 0
    total_pages: int = 0
    chunks_created: int = 0
    message: str = ""


# ══════════════════════════════════════════════════════════════
#  Retrieval Models
# ══════════════════════════════════════════════════════════════

class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_num: int
    content: str
    vector_score: float           # Stage 1 cosine similarity
    rerank_score: Optional[float] = None   # Stage 2 cross-encoder score
    is_relevant: bool = True


class RetrievalResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    latency_ms: float
    stage1_count: int             # candidates before reranking
    stage2_count: int             # results after reranking
    compressed: bool = False      # whether context was compressed


# ══════════════════════════════════════════════════════════════
#  Query / Workflow Models
# ══════════════════════════════════════════════════════════════

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10000)
    workflow_mode: WorkflowMode = WorkflowMode.RESEARCH_ASSISTANT
    reasoning_mode: ReasoningMode = ReasoningMode.COT
    doc_ids: Optional[list[str]] = None       # filter to specific docs
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    max_results: int = Field(default=5, ge=1, le=20)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    filename: str
    page_num: int
    excerpt: str
    rerank_score: float


class WorkflowResult(BaseModel):
    session_id: str
    query: str
    workflow_mode: WorkflowMode
    reasoning_mode: ReasoningMode
    output: str                           # Markdown-formatted result
    citations: list[Citation]
    retrieval_result: RetrievalResult
    confidence_score: float               # 0.0 – 1.0
    reasoning_trace: Optional[list[str]] = None   # CoT/ToT steps
    tot_tree: Optional[dict[str, Any]] = None     # ToT branch data
    token_budget_used: int = 0
    token_budget_total: int = 8000
    provider_used: str = ""
    latency_ms: float = 0.0
    degraded_mode: bool = False           # True if AI generation failed
    degradation_message: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ══════════════════════════════════════════════════════════════
#  Security Models
# ══════════════════════════════════════════════════════════════

class InputScanResult(BaseModel):
    result: SecurityCheckResult
    injections_found: list[str] = Field(default_factory=list)
    out_of_scope: bool = False
    sanitized_query: str = ""
    reason: Optional[str] = None


class OutputVerification(BaseModel):
    citations_verified: bool
    no_hallucinations: bool
    format_valid: bool
    hallucination_phrases: list[str] = Field(default_factory=list)
    uncited_claims: list[str] = Field(default_factory=list)


# ══════════════════════════════════════════════════════════════
#  Health / Monitoring Models
# ══════════════════════════════════════════════════════════════

class ProviderHealth(BaseModel):
    name: str
    status: ProviderStatus
    failure_count: int = 0
    last_failure: Optional[datetime] = None
    last_success: Optional[datetime] = None
    avg_latency_ms: float = 0.0
    circuit_opens_at: Optional[datetime] = None


class SystemHealth(BaseModel):
    status: str                           # "healthy" | "degraded" | "offline"
    providers: list[ProviderHealth]
    vector_db_healthy: bool
    reranker_healthy: bool
    documents_indexed: int
    avg_retrieval_ms: float
    avg_generation_ms: float
    avg_total_ms: float
    uptime_seconds: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ══════════════════════════════════════════════════════════════
#  Audit Models
# ══════════════════════════════════════════════════════════════

class AuditEntry(BaseModel):
    entry_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    query: str
    workflow_mode: str
    input_scan: InputScanResult
    output_verification: Optional[OutputVerification] = None
    provider_used: str = ""
    latency_ms: float = 0.0
    success: bool = True
    error_message: Optional[str] = None


# ══════════════════════════════════════════════════════════════
#  API Response Wrappers
# ══════════════════════════════════════════════════════════════

class APIResponse(BaseModel):
    success: bool = True
    data: Optional[Any] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
