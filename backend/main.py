"""
backend/main.py — FastAPI Application
All REST endpoints + WebSocket for real-time indexing progress.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import (
    FastAPI, File, Form, HTTPException, Query,
    UploadFile, WebSocket, WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from backend.audit_logger import AuditEntry, get_audit_logger
from backend.config import get_settings
from backend.document_index import get_index_manager
from backend.guardrails import get_input_guardrail
from backend.llm_manager import get_llm_manager
from backend.models import (
    APIResponse, DocumentStatus, QueryRequest,
    SecurityCheckResult, SystemHealth,
)
from backend.monitoring import (
    ACTIVE_QUERIES, DOCUMENTS_INDEXED, GENERATION_LATENCY,
    HALLUCINATION_FLAGS, INDEXED_DOCS, INJECTION_BLOCKS,
    PROVIDER_FAILURES, PROVIDER_HEALTH, QUERY_COUNT,
    QUERY_ERRORS, RETRIEVAL_LATENCY, TOTAL_LATENCY,
    VECTOR_COUNT, get_latency_tracker, get_metrics_output,
    setup_langsmith,
)
from backend.retrieval_pipeline import get_retrieval_pipeline
from backend.workflow_engine import get_workflow_engine

logger = logging.getLogger(__name__)
settings = get_settings()

# ── WebSocket connection manager ───────────────────────────────

class ConnectionManager:
    def __init__(self):
        self._connections: dict[str, list[WebSocket]] = {}

    async def connect(self, doc_id: str, ws: WebSocket):
        await ws.accept()
        self._connections.setdefault(doc_id, []).append(ws)

    def disconnect(self, doc_id: str, ws: WebSocket):
        if doc_id in self._connections:
            self._connections[doc_id].discard(ws) if hasattr(
                self._connections[doc_id], 'discard') else None
            try:
                self._connections[doc_id].remove(ws)
            except ValueError:
                pass

    async def broadcast(self, doc_id: str, data: dict):
        dead = []
        for ws in self._connections.get(doc_id, []):
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(doc_id, ws)

    async def broadcast_all(self, data: dict):
        for doc_id in list(self._connections.keys()):
            await self.broadcast(doc_id, data)


ws_manager = ConnectionManager()


# ── Application Lifespan ───────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    settings.ensure_dirs()
    setup_langsmith()
    index_manager = get_index_manager()
    await index_manager.initialize()

    # Register WebSocket progress callback
    async def progress_cb(progress):
        data = progress.model_dump(mode="json")
        await ws_manager.broadcast(progress.doc_id, data)
        await ws_manager.broadcast("__all__", data)

    index_manager.register_progress_callback(progress_cb)
    logger.info("RAG Platform started successfully")
    yield
    # Shutdown
    logger.info("RAG Platform shutting down")


# ── FastAPI App ────────────────────────────────────────────────

app = FastAPI(
    title="Enterprise RAG Automation Platform",
    description="Process-driven RAG platform with CRUD indexing, multi-provider LLM failover, and workflow automation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════════════════════
#  Document Endpoints
# ══════════════════════════════════════════════════════════════

@app.post("/api/documents/upload", tags=["Documents"])
async def upload_documents(files: list[UploadFile] = File(...)):
    """Batch ingest documents. Streams progress via WebSocket."""
    index_manager = get_index_manager()
    results = []

    for file in files:
        if not file.filename:
            continue

        doc_id = str(uuid.uuid4())
        # Save upload to disk
        upload_path = Path(settings.upload_dir) / f"{uuid.uuid4()}_{file.filename}"
        content = await file.read()
        upload_path.write_bytes(content)

        # Start indexing in background
        async def _index(path=upload_path, name=file.filename, d_id=doc_id):
            async for progress in index_manager.add_document(path, name, doc_id=d_id):
                pass  # WebSocket callbacks handle broadcasting

        asyncio.create_task(_index())
        DOCUMENTS_INDEXED.inc()

        results.append({"filename": file.filename, "doc_id": doc_id, "status": "indexing_started"})

    return APIResponse(success=True, data=results)


@app.get("/api/documents", tags=["Documents"])
async def list_documents():
    """List all documents with their metadata and indexing status."""
    index_manager = get_index_manager()
    docs = index_manager.get_all_documents()
    INDEXED_DOCS.set(index_manager.total_indexed_documents)
    VECTOR_COUNT.set(index_manager.total_vectors)
    return APIResponse(success=True, data=[d.model_dump(mode="json") for d in docs])


@app.get("/api/documents/{doc_id}", tags=["Documents"])
async def get_document(doc_id: str):
    """Get metadata for a specific document."""
    index_manager = get_index_manager()
    doc = index_manager.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return APIResponse(success=True, data=doc.model_dump(mode="json"))


@app.delete("/api/documents/{doc_id}", tags=["Documents"])
async def delete_document(doc_id: str):
    """Remove an entire document from the index."""
    index_manager = get_index_manager()
    success = await index_manager.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return APIResponse(success=True, data={"message": f"Document {doc_id} deleted"})


@app.patch("/api/documents/{doc_id}/pages/{page_num}", tags=["Documents"])
async def update_page(doc_id: str, page_num: int, content: str = Form(...)):
    """Update a single page without rebuilding the entire index."""
    index_manager = get_index_manager()
    success = await index_manager.update_page(doc_id, page_num, content)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return APIResponse(success=True, data={"message": f"Page {page_num} updated"})


@app.delete("/api/documents/{doc_id}/pages/{page_num}", tags=["Documents"])
async def delete_page(doc_id: str, page_num: int):
    """Remove a single page from the index."""
    index_manager = get_index_manager()
    success = await index_manager.delete_page(doc_id, page_num)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return APIResponse(success=True, data={"message": f"Page {page_num} deleted"})


# ══════════════════════════════════════════════════════════════
#  Query / Workflow Endpoint
# ══════════════════════════════════════════════════════════════

@app.post("/api/query", tags=["Query"])
async def execute_query(request: QueryRequest):
    """
    Execute a workflow query (Compliance Auditor / Research Assistant / Support Router).
    Full pipeline: Input scan → Retrieve → Rerank → LLM → Output verification → Audit.
    """
    t_start = time.perf_counter()
    ACTIVE_QUERIES.inc()
    audit_logger = get_audit_logger()

    # ── Input Guardrail ────────────────────────────────────
    input_guard = get_input_guardrail()
    scan = input_guard.scan(request.query)

    if scan.result == SecurityCheckResult.BLOCKED:
        INJECTION_BLOCKS.inc()
        entry = AuditEntry(
            session_id=request.session_id,
            query=request.query,
            workflow_mode=request.workflow_mode,
            input_scan=scan,
            success=False,
            error_message="Blocked: prompt injection",
            latency_ms=(time.perf_counter() - t_start) * 1000,
        )
        asyncio.create_task(audit_logger.log(entry))
        ACTIVE_QUERIES.dec()
        raise HTTPException(
            status_code=400,
            detail={"error": "Input blocked", "reason": scan.reason, "scan": scan.model_dump()},
        )

    # Use sanitized query going forward
    request.query = scan.sanitized_query or request.query

    try:
        # ── Workflow Execution ─────────────────────────────
        engine = get_workflow_engine()
        result = await engine.execute(request)

        # ── Metrics ────────────────────────────────────────
        retrieval_s = result.retrieval_result.latency_ms / 1000
        generation_s = (result.latency_ms - result.retrieval_result.latency_ms) / 1000
        total_s = result.latency_ms / 1000

        RETRIEVAL_LATENCY.observe(retrieval_s)
        GENERATION_LATENCY.observe(generation_s)
        TOTAL_LATENCY.observe(total_s)
        QUERY_COUNT.labels(
            workflow_mode=request.workflow_mode,
            reasoning_mode=request.reasoning_mode,
            provider=result.provider_used,
        ).inc()

        latency_tracker = get_latency_tracker()
        latency_tracker.record(
            result.retrieval_result.latency_ms,
            result.latency_ms - result.retrieval_result.latency_ms,
            result.latency_ms,
        )

        if result.degraded_mode:
            PROVIDER_FAILURES.labels(provider="all").inc()

        # ── Hallucination tracking ─────────────────────────
        if result.degraded_mode is False:
            # Check if output verification has hallucinations
            pass  # Already tracked in workflow

        # ── Audit Log ─────────────────────────────────────
        from backend.guardrails import get_output_guardrail
        out_guard = get_output_guardrail()
        verification = out_guard.verify(result.output, result.citations)
        if not verification.no_hallucinations:
            HALLUCINATION_FLAGS.inc()

        audit_entry = AuditEntry(
            session_id=request.session_id,
            query=request.query,
            workflow_mode=request.workflow_mode,
            input_scan=scan,
            output_verification=verification,
            provider_used=result.provider_used,
            latency_ms=result.latency_ms,
            success=True,
        )
        asyncio.create_task(audit_logger.log(audit_entry))

        ACTIVE_QUERIES.dec()
        return APIResponse(success=True, data=result.model_dump(mode="json"))

    except Exception as e:
        QUERY_ERRORS.labels(
            workflow_mode=request.workflow_mode, error_type=type(e).__name__
        ).inc()
        ACTIVE_QUERIES.dec()
        logger.exception("Query execution failed")
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════
#  Health Endpoint
# ══════════════════════════════════════════════════════════════

@app.get("/api/health", tags=["Health"])
async def get_health():
    """System health: provider status, latency averages, index stats."""
    llm = get_llm_manager()
    index = get_index_manager()
    tracker = get_latency_tracker()

    provider_health = llm.get_health()
    latencies = tracker.averages()

    # Update Prometheus gauges
    for ph in provider_health:
        PROVIDER_HEALTH.labels(provider=ph.name).set(
            1 if ph.status.value == "healthy" else 0
        )

    overall_status = "healthy"
    if all(ph.status.value in ("circuit_open", "unhealthy") for ph in provider_health):
        overall_status = "offline"
    elif any(ph.status.value in ("degraded", "circuit_open") for ph in provider_health):
        overall_status = "degraded"

    health = SystemHealth(
        status=overall_status,
        providers=provider_health,
        vector_db_healthy=index.total_vectors >= 0,
        reranker_healthy=True,
        documents_indexed=index.total_indexed_documents,
        avg_retrieval_ms=latencies["avg_retrieval_ms"],
        avg_generation_ms=latencies["avg_generation_ms"],
        avg_total_ms=latencies["avg_total_ms"],
        uptime_seconds=time.time(),
    )
    return APIResponse(success=True, data=health.model_dump(mode="json"))


# ══════════════════════════════════════════════════════════════
#  Audit Endpoint
# ══════════════════════════════════════════════════════════════

@app.get("/api/audit", tags=["Audit"])
async def get_audit_log(
    limit: int = Query(default=50, le=500),
    offset: int = Query(default=0, ge=0),
    session_id: Optional[str] = None,
):
    """Retrieve paginated audit log entries."""
    logger_svc = get_audit_logger()
    entries = await logger_svc.get_entries(limit=limit, offset=offset, session_id=session_id)
    return APIResponse(success=True, data=entries)


@app.get("/api/audit/integrity", tags=["Audit"])
async def check_audit_integrity():
    """Verify audit log hasn't been tampered with."""
    logger_svc = get_audit_logger()
    result = await logger_svc.verify_integrity()
    return APIResponse(success=True, data=result)


# ══════════════════════════════════════════════════════════════
#  Metrics Endpoint (Prometheus)
# ══════════════════════════════════════════════════════════════

@app.get("/metrics", tags=["Monitoring"])
async def prometheus_metrics():
    """Prometheus-compatible metrics scrape endpoint."""
    return Response(content=get_metrics_output(), media_type="text/plain")


# ══════════════════════════════════════════════════════════════
#  WebSocket: Real-Time Indexing Progress
# ══════════════════════════════════════════════════════════════

@app.websocket("/ws/progress/{doc_id}")
async def ws_progress(websocket: WebSocket, doc_id: str):
    """Stream real-time indexing progress for a specific document."""
    await ws_manager.connect(doc_id, websocket)
    try:
        while True:
            # Keep alive — client can send pings
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(doc_id, websocket)


@app.websocket("/ws/progress")
async def ws_progress_all(websocket: WebSocket):
    """Stream real-time indexing progress for all documents."""
    await ws_manager.connect("__all__", websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect("__all__", websocket)


# ══════════════════════════════════════════════════════════════
#  Root
# ══════════════════════════════════════════════════════════════

@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "Enterprise RAG Automation Platform",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=settings.log_level)
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
