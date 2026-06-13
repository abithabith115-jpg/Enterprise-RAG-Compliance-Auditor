"""
backend/retrieval_pipeline.py — Retrieve & Rerank Pipeline
Stage 1: Vector search (50-100 candidates)
Stage 2: Cross-encoder reranking → top 5, relevance > 0.7
Contextual compression: strip noise, deduplicate, token-budget management.
Target latency: <500ms
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Optional

from backend.config import get_settings
from backend.models import QueryRequest, RetrievalResult, RetrievedChunk

logger = logging.getLogger(__name__)
settings = get_settings()


# ══════════════════════════════════════════════════════════════
#  Cross-Encoder Reranker
# ══════════════════════════════════════════════════════════════

class Reranker:
    """Cohere Rerank v3 with FlashRank local fallback."""

    def __init__(self):
        self._cohere = None
        self._flashrank = None
        self._use_cohere = bool(settings.cohere_api_key)

    def _get_cohere(self):
        if self._cohere is None and self._use_cohere:
            try:
                import cohere
                self._cohere = cohere.Client(settings.cohere_api_key)
            except ImportError:
                logger.warning("cohere package not installed")
        return self._cohere

    def _get_flashrank(self):
        if self._flashrank is None:
            try:
                from flashrank import Ranker
                self._flashrank = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
            except ImportError:
                logger.warning("flashrank not installed, using score passthrough")
        return self._flashrank

    async def rerank(
        self, query: str, candidates: list[dict], top_n: int = 5
    ) -> list[dict]:
        """
        Rerank candidates using cross-encoder.
        Each candidate dict must have 'content' and 'chunk_id'.
        Returns top_n results with 'rerank_score' added.
        """
        if not candidates:
            return []

        client = self._get_cohere()
        if client:
            return await self._cohere_rerank(query, candidates, top_n, client)

        flashrank = self._get_flashrank()
        if flashrank:
            return await self._flashrank_rerank(query, candidates, top_n, flashrank)

        # Fallback: use vector score as rerank score
        logger.warning("No reranker available — using vector scores")
        for c in candidates:
            c["rerank_score"] = c.get("score", 0.0)
        sorted_cands = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return sorted_cands[:top_n]

    async def _cohere_rerank(self, query: str, candidates: list[dict],
                              top_n: int, client) -> list[dict]:
        try:
            docs = [c["content"][:2000] for c in candidates]  # Cohere has a char limit
            response = await asyncio.to_thread(
                client.rerank,
                query=query,
                documents=docs,
                model=settings.cohere_rerank_model,
                top_n=top_n,
            )
            results = []
            for result in response.results:
                cand = candidates[result.index].copy()
                cand["rerank_score"] = result.relevance_score
                results.append(cand)
            return results
        except Exception as e:
            logger.warning(f"Cohere rerank failed: {e}. Falling back to FlashRank.")
            flashrank = self._get_flashrank()
            if flashrank:
                return await self._flashrank_rerank(query, candidates, top_n, flashrank)
            return candidates[:top_n]

    async def _flashrank_rerank(self, query: str, candidates: list[dict],
                                 top_n: int, ranker) -> list[dict]:
        try:
            from flashrank import RerankRequest
            passages = [{"id": i, "text": c["content"][:2000]}
                        for i, c in enumerate(candidates)]
            request = RerankRequest(query=query, passages=passages)
            ranked = await asyncio.to_thread(ranker.rerank, request)
            results = []
            for item in ranked[:top_n]:
                # FlashRank may return dicts or objects depending on version
                if isinstance(item, dict):
                    idx = item.get("id", item.get("index", 0))
                    score = item.get("score", 0.0)
                else:
                    idx = getattr(item, "id", getattr(item, "index", 0))
                    score = float(getattr(item, "score", 0.0))
                cand = candidates[idx].copy()
                cand["rerank_score"] = float(score)
                results.append(cand)
            return results
        except Exception as e:
            logger.warning(f"FlashRank failed: {e}")
            for c in candidates:
                c["rerank_score"] = c.get("score", 0.0)
            return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_n]


# ══════════════════════════════════════════════════════════════
#  Contextual Compressor
# ══════════════════════════════════════════════════════════════

# Patterns to identify and remove headers/footers/noise
HEADER_FOOTER_PATTERNS = [
    r"^\s*Page\s+\d+\s*(of\s+\d+)?\s*$",
    r"^\s*\d+\s*$",                                      # page numbers
    r"^[-=_*]{3,}\s*$",                                  # dividers
    r"(?i)^\s*(confidential|proprietary|internal use)\s*$",
    r"(?i)^\s*copyright\s+©?\s*\d{4}.*$",
    r"(?i)^\s*all rights reserved.*$",
]

COMPILED_NOISE = [re.compile(p, re.MULTILINE) for p in HEADER_FOOTER_PATTERNS]


class ContextualCompressor:
    """
    Strips headers/footers, deduplicates, and summarizes
    chunks exceeding the token budget.
    """

    def _clean_chunk(self, text: str) -> str:
        lines = text.split("\n")
        clean_lines = []
        for line in lines:
            if any(p.match(line) for p in COMPILED_NOISE):
                continue
            clean_lines.append(line)
        return "\n".join(clean_lines).strip()

    def _count_tokens(self, text: str) -> int:
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            return len(text.split())

    def _deduplicate(self, chunks: list[dict]) -> list[dict]:
        """Remove near-duplicate chunks using simple overlap detection."""
        seen_fingerprints = set()
        unique = []
        for chunk in chunks:
            # Fingerprint: first 100 chars normalized
            fp = re.sub(r"\s+", " ", chunk["content"][:100]).lower().strip()
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
            unique.append(chunk)
        return unique

    def compress(
        self, chunks: list[dict], max_tokens: int = 8000
    ) -> tuple[list[dict], bool]:
        """
        Returns (compressed_chunks, was_compressed).
        Strips noise, deduplicates, and truncates to token budget.
        """
        # Clean each chunk
        for chunk in chunks:
            chunk["content"] = self._clean_chunk(chunk["content"])

        # Deduplicate
        unique_chunks = self._deduplicate(chunks)
        compressed = len(unique_chunks) < len(chunks)

        # Token budget enforcement
        total_tokens = 0
        final_chunks = []
        for chunk in unique_chunks:
            tok = self._count_tokens(chunk["content"])
            if total_tokens + tok > max_tokens:
                # Truncate this chunk to fit remaining budget
                remaining = max_tokens - total_tokens
                if remaining < 50:
                    break
                words = chunk["content"].split()
                # Approximate: 1 token ≈ 0.75 words
                word_limit = int(remaining * 0.75)
                chunk = chunk.copy()
                chunk["content"] = " ".join(words[:word_limit]) + "..."
                final_chunks.append(chunk)
                compressed = True
                break
            final_chunks.append(chunk)
            total_tokens += tok

        return final_chunks, compressed


# ══════════════════════════════════════════════════════════════
#  Main Retrieval Pipeline
# ══════════════════════════════════════════════════════════════

class RetrievalPipeline:
    """
    2-stage retrieval pipeline:
    Stage 1: Vector search (50-100 candidates)
    Stage 2: Cross-encoder rerank → top 5
    + Contextual compression
    """

    def __init__(self, index_manager):
        self._index = index_manager
        self._reranker = Reranker()
        self._compressor = ContextualCompressor()

    async def retrieve(self, request: QueryRequest) -> RetrievalResult:
        t_start = time.perf_counter()
        query = request.query

        # ── Stage 1: Vector Search ────────────────────────────
        stage1_results = await self._index.search(
            query=query,
            top_k=settings.retrieval_top_k,
            doc_ids=request.doc_ids,
        )

        if not stage1_results:
            logger.warning("No results from vector search")
            return RetrievalResult(
                query=query, chunks=[], latency_ms=0.0,
                stage1_count=0, stage2_count=0,
            )

        # ── Stage 2: Cross-Encoder Reranking ─────────────────
        reranked = await self._reranker.rerank(
            query=query,
            candidates=stage1_results,
            top_n=settings.rerank_top_n,
        )

        # Filter by relevance threshold
        threshold = settings.rerank_threshold
        relevant = [r for r in reranked if r.get("rerank_score", 0.0) >= threshold]

        # If nothing passes threshold, keep top result anyway to avoid empty response
        if not relevant and reranked:
            relevant = [reranked[0]]
            logger.info(f"No chunks above threshold {threshold}; keeping top-1")

        # ── Contextual Compression ────────────────────────────
        compressed_chunks, was_compressed = self._compressor.compress(
            relevant, max_tokens=settings.max_tokens_context
        )

        # Build RetrievedChunk objects
        chunks = []
        for c in compressed_chunks:
            # Resolve filename: prefer metadata, then look up doc registry, fallback to doc_id
            filename = c.get("filename", "")
            if not filename:
                doc_entry = self._index.get_document(c.get("doc_id", ""))
                filename = doc_entry.filename if doc_entry else c.get("doc_id", "unknown")
            chunks.append(RetrievedChunk(
                chunk_id=c.get("chunk_id", ""),
                doc_id=c.get("doc_id", ""),
                filename=filename,
                page_num=c.get("page_num", 0),
                content=c.get("content", ""),
                vector_score=c.get("score", 0.0),
                rerank_score=c.get("rerank_score"),
                is_relevant=True,
            ))

        latency_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            f"Retrieval complete: {len(stage1_results)} → {len(relevant)} → "
            f"{len(chunks)} chunks | {latency_ms:.1f}ms"
        )

        return RetrievalResult(
            query=query,
            chunks=chunks,
            latency_ms=latency_ms,
            stage1_count=len(stage1_results),
            stage2_count=len(relevant),
            compressed=was_compressed,
        )


# ── Singleton ─────────────────────────────────────────────────
_pipeline: Optional[RetrievalPipeline] = None


def get_retrieval_pipeline(index_manager=None) -> RetrievalPipeline:
    global _pipeline
    if _pipeline is None:
        if index_manager is None:
            from backend.document_index import get_index_manager
            index_manager = get_index_manager()
        _pipeline = RetrievalPipeline(index_manager)
    return _pipeline
