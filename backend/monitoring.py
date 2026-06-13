"""
backend/monitoring.py — Prometheus Metrics & LangSmith Tracing
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from functools import wraps
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry, generate_latest
    REGISTRY = CollectorRegistry()

    # ── Counters ────────────────────────────────────────────
    QUERY_COUNT = Counter(
        "rag_queries_total", "Total queries processed",
        ["workflow_mode", "reasoning_mode", "provider"],
        registry=REGISTRY,
    )
    QUERY_ERRORS = Counter(
        "rag_query_errors_total", "Total query errors",
        ["workflow_mode", "error_type"],
        registry=REGISTRY,
    )
    INJECTION_BLOCKS = Counter(
        "rag_injection_blocks_total", "Blocked prompt injection attempts",
        registry=REGISTRY,
    )
    HALLUCINATION_FLAGS = Counter(
        "rag_hallucination_flags_total", "Hallucination flags in output",
        registry=REGISTRY,
    )
    PROVIDER_FAILURES = Counter(
        "rag_provider_failures_total", "LLM provider failures",
        ["provider"],
        registry=REGISTRY,
    )
    DOCUMENTS_INDEXED = Counter(
        "rag_documents_indexed_total", "Documents indexed",
        registry=REGISTRY,
    )

    # ── Histograms ──────────────────────────────────────────
    RETRIEVAL_LATENCY = Histogram(
        "rag_retrieval_latency_seconds",
        "Retrieval pipeline latency",
        buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
        registry=REGISTRY,
    )
    GENERATION_LATENCY = Histogram(
        "rag_generation_latency_seconds",
        "LLM generation latency",
        buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        registry=REGISTRY,
    )
    TOTAL_LATENCY = Histogram(
        "rag_total_latency_seconds",
        "End-to-end query latency",
        buckets=[0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        registry=REGISTRY,
    )

    # ── Gauges ──────────────────────────────────────────────
    ACTIVE_QUERIES = Gauge(
        "rag_active_queries", "Currently processing queries",
        registry=REGISTRY,
    )
    INDEXED_DOCS = Gauge(
        "rag_indexed_documents", "Total documents in index",
        registry=REGISTRY,
    )
    VECTOR_COUNT = Gauge(
        "rag_vector_count", "Total vectors in store",
        registry=REGISTRY,
    )
    PROVIDER_HEALTH = Gauge(
        "rag_provider_health", "LLM provider health (1=healthy, 0=unhealthy)",
        ["provider"],
        registry=REGISTRY,
    )

    PROMETHEUS_AVAILABLE = True
    logger.info("Prometheus metrics initialized")

except ImportError:
    PROMETHEUS_AVAILABLE = False
    REGISTRY = None
    logger.warning("prometheus_client not installed — metrics disabled")

    # Stub out all metrics so code won't crash
    class _Stub:
        def labels(self, **_): return self
        def inc(self, *a, **k): pass
        def observe(self, *a, **k): pass
        def set(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

    QUERY_COUNT = QUERY_ERRORS = INJECTION_BLOCKS = HALLUCINATION_FLAGS = _Stub()
    PROVIDER_FAILURES = DOCUMENTS_INDEXED = _Stub()
    RETRIEVAL_LATENCY = GENERATION_LATENCY = TOTAL_LATENCY = _Stub()
    ACTIVE_QUERIES = INDEXED_DOCS = VECTOR_COUNT = PROVIDER_HEALTH = _Stub()


def get_metrics_output() -> bytes:
    if PROMETHEUS_AVAILABLE:
        from prometheus_client import generate_latest
        return generate_latest(REGISTRY)
    return b"# Prometheus not available\n"


# ── LangSmith Tracing ──────────────────────────────────────────

def setup_langsmith() -> bool:
    from backend.config import get_settings
    s = get_settings()
    if not s.langsmith_api_key:
        return False
    try:
        import os
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = s.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"] = s.langsmith_project
        logger.info(f"LangSmith tracing enabled for project: {s.langsmith_project}")
        return True
    except Exception as e:
        logger.warning(f"LangSmith setup failed: {e}")
        return False


# ── In-Memory Latency Tracker (for /api/health) ─────────────────

class LatencyTracker:
    """Rolling window latency tracker for the health endpoint."""
    _WINDOW = 100

    def __init__(self):
        self._retrieval: list[float] = []
        self._generation: list[float] = []
        self._total: list[float] = []

    def record(self, retrieval_ms: float, generation_ms: float, total_ms: float):
        for lst, val in [
            (self._retrieval, retrieval_ms),
            (self._generation, generation_ms),
            (self._total, total_ms),
        ]:
            lst.append(val)
            if len(lst) > self._WINDOW:
                lst.pop(0)

    def averages(self) -> dict[str, float]:
        def avg(lst): return sum(lst) / max(len(lst), 1)
        return {
            "avg_retrieval_ms": round(avg(self._retrieval), 1),
            "avg_generation_ms": round(avg(self._generation), 1),
            "avg_total_ms": round(avg(self._total), 1),
        }


_latency_tracker = LatencyTracker()


def get_latency_tracker() -> LatencyTracker:
    return _latency_tracker
