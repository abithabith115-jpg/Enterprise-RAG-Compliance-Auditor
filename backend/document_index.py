"""
backend/document_index.py — Dynamic Document Index Manager
CRUD operations for 5,000+ pages with page-level granularity.
Supports FAISS (local) and Pinecone (cloud) vector stores.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Optional

import numpy as np

from backend.config import get_settings
from backend.models import (
    DocumentChunk, DocumentPage, DocumentStatus,
    IndexEntry, IndexingProgress,
)

logger = logging.getLogger(__name__)
settings = get_settings()


# ══════════════════════════════════════════════════════════════
#  Semantic Chunker
# ══════════════════════════════════════════════════════════════

class SemanticChunker:
    """
    Splits text into overlapping semantic chunks preserving page boundaries.
    Target: 512–1024 tokens, 20% overlap.
    """

    def __init__(self, chunk_size: int = 768, overlap: float = 0.2):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._tokenizer = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            try:
                import tiktoken
                self._tokenizer = tiktoken.get_encoding("cl100k_base")
            except ImportError:
                self._tokenizer = None
        return self._tokenizer

    def _count_tokens(self, text: str) -> int:
        enc = self._get_tokenizer()
        if enc:
            return len(enc.encode(text))
        return len(text.split())  # word-level fallback

    def _split_sentences(self, text: str) -> list[str]:
        """Simple sentence splitter respecting paragraph boundaries."""
        import re
        paragraphs = re.split(r'\n{2,}', text)
        sentences = []
        for para in paragraphs:
            parts = re.split(r'(?<=[.!?])\s+', para.strip())
            sentences.extend([p for p in parts if p.strip()])
        return sentences

    def chunk_page(self, content: str, doc_id: str, page_num: int, filename: str = "") -> list[DocumentChunk]:
        """Chunk a single page, never crossing page boundaries."""
        sentences = self._split_sentences(content)
        chunks: list[DocumentChunk] = []
        current: list[str] = []
        current_tokens = 0
        overlap_tokens = int(self.chunk_size * self.overlap)

        for sentence in sentences:
            s_tokens = self._count_tokens(sentence)
            if current_tokens + s_tokens > self.chunk_size and current:
                # Emit chunk
                chunk_text = " ".join(current)
                chunks.append(DocumentChunk(
                    doc_id=doc_id,
                    filename=filename,
                    page_num=page_num,
                    content=chunk_text,
                    token_count=current_tokens,
                ))
                # Overlap: keep last N tokens worth of sentences
                overlap_sents = []
                overlap_tok = 0
                for s in reversed(current):
                    t = self._count_tokens(s)
                    if overlap_tok + t > overlap_tokens:
                        break
                    overlap_sents.insert(0, s)
                    overlap_tok += t
                current = overlap_sents + [sentence]
                current_tokens = overlap_tok + s_tokens
            else:
                current.append(sentence)
                current_tokens += s_tokens

        if current:
            chunks.append(DocumentChunk(
                doc_id=doc_id,
                filename=filename,
                page_num=page_num,
                content=" ".join(current),
                token_count=current_tokens,
            ))

        return chunks


# ══════════════════════════════════════════════════════════════
#  Embedding Provider
# ══════════════════════════════════════════════════════════════

class EmbeddingProvider:
    """OpenAI text-embedding-3-large with local fallback."""

    # Local fallback always uses 1536-dim deterministic embeddings
    LOCAL_DIM = 1536

    def __init__(self):
        self._client = None
        self._openai_dim = 3072    # text-embedding-3-large
        self._confirmed_dim: Optional[int] = None   # Set after first successful embed

    def _get_client(self):
        if self._client is None and settings.openai_api_key:
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(api_key=settings.openai_api_key)
            except ImportError:
                pass
        return self._client

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        if client:
            try:
                response = await client.embeddings.create(
                    model=settings.openai_embedding_model,
                    input=texts,
                )
                embeddings = [item.embedding for item in response.data]
                # Confirm actual dimension from live response
                if embeddings:
                    self._confirmed_dim = len(embeddings[0])
                return embeddings
            except Exception as e:
                logger.warning(f"OpenAI embedding failed: {e}. Using local fallback.")

        # Local fallback: deterministic pseudo-embeddings using hash (for demo)
        logger.info("Using local hash-based embeddings (no OpenAI key or API failure)")
        self._confirmed_dim = self.LOCAL_DIM
        return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str) -> list[float]:
        """Deterministic pseudo-embedding for offline demo (1536-dim)."""
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.LOCAL_DIM).astype(np.float32)
        norm = np.linalg.norm(vec)
        return (vec / norm if norm > 0 else vec).tolist()

    @property
    def dimension(self) -> int:
        """Returns confirmed dimension (after first embed) or best guess."""
        if self._confirmed_dim is not None:
            return self._confirmed_dim
        # Pre-flight: if no valid API key assume local
        return self.LOCAL_DIM if not settings.openai_api_key else self._openai_dim


# ══════════════════════════════════════════════════════════════
#  Vector Store (FAISS local + Pinecone cloud)
# ══════════════════════════════════════════════════════════════

class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self._faiss_index = None
        self._metadata: dict[str, dict] = {}  # chunk_id → metadata
        self._id_map: list[str] = []           # faiss int id → chunk_id
        self._pinecone_index = None
        self._initialized = False
        self._faiss_available = False

    async def initialize(self) -> None:
        if self._initialized:
            return
        if not settings.use_local_faiss and settings.pinecone_api_key:
            await self._init_pinecone()
        else:
            await self._init_faiss(self.dimension)
        self._initialized = True

    async def _init_faiss(self, dim: int) -> None:
        try:
            import faiss
            self._faiss_available = True
            index_path = Path(settings.faiss_index_path)
            index_file = index_path / "index.faiss"
            meta_file = index_path / "metadata.json"

            if index_file.exists() and meta_file.exists():
                loaded = faiss.read_index(str(index_file))
                # Validate dimension matches; if not, start fresh
                if loaded.d == dim:
                    self._faiss_index = loaded
                    with open(meta_file) as f:
                        data = json.load(f)
                        self._metadata = data["metadata"]
                        self._id_map = data["id_map"]
                    logger.info(f"Loaded FAISS index with {self._faiss_index.ntotal} vectors (dim={dim})")
                else:
                    logger.warning(
                        f"FAISS index dim mismatch (stored={loaded.d}, expected={dim}). "
                        "Creating fresh index."
                    )
                    self._faiss_index = faiss.IndexFlatIP(dim)
                    self._metadata = {}
                    self._id_map = []
            else:
                self._faiss_index = faiss.IndexFlatIP(dim)  # Inner product (cosine with normalized vecs)
                logger.info(f"Created new FAISS index (dim={dim})")
            self.dimension = dim
        except ImportError:
            logger.warning("FAISS not installed. Using in-memory dict store.")
            self._faiss_available = False
            self._faiss_index = None

    async def _init_pinecone(self) -> None:
        try:
            from pinecone import Pinecone
            pc = Pinecone(api_key=settings.pinecone_api_key)
            self._pinecone_index = pc.Index(settings.pinecone_index_name)
            logger.info("Connected to Pinecone index")
        except Exception as e:
            logger.error(f"Pinecone init failed: {e}. Falling back to FAISS.")
            await self._init_faiss()

    async def save(self) -> None:
        """Persist FAISS index to disk."""
        if self._faiss_index is None:
            return
        try:
            import faiss
            index_path = Path(settings.faiss_index_path)
            index_path.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._faiss_index, str(index_path / "index.faiss"))
            with open(index_path / "metadata.json", "w") as f:
                json.dump({"metadata": self._metadata, "id_map": self._id_map}, f)
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")

    async def upsert(self, chunks: list[DocumentChunk]) -> None:
        """Add or update chunks in the vector store."""
        if self._pinecone_index:
            vectors = [
                (c.chunk_id, c.embedding, {
                    "doc_id": c.doc_id, "page_num": c.page_num,
                    "content": c.content[:500], "token_count": c.token_count,
                })
                for c in chunks if c.embedding
            ]
            self._pinecone_index.upsert(vectors=vectors)
            return

        # Detect actual embedding dimension from first chunk with an embedding
        actual_dim = None
        for c in chunks:
            if c.embedding:
                actual_dim = len(c.embedding)
                break

        # Lazy re-init FAISS if dimension mismatch (e.g. OpenAI key failed → local fallback)
        if actual_dim and self._faiss_available and self._faiss_index is not None:
            if self._faiss_index.d != actual_dim:
                logger.warning(
                    f"FAISS dim mismatch: index={self._faiss_index.d}, "
                    f"embeddings={actual_dim}. Re-initializing FAISS."
                )
                await self._init_faiss(actual_dim)

        if self._faiss_index is None:
            # Pure in-memory fallback (no FAISS)
            for c in chunks:
                self._metadata[c.chunk_id] = {
                    "doc_id": c.doc_id, "page_num": c.page_num,
                    "content": c.content, "embedding": c.embedding,
                    "filename": getattr(c, "filename", ""),
                }
            return

        import faiss
        for chunk in chunks:
            if not chunk.embedding:
                continue
            vec = np.array([chunk.embedding], dtype=np.float32)
            # Normalize for cosine similarity
            faiss.normalize_L2(vec)
            if chunk.chunk_id in self._id_map:
                # FAISS doesn't support update; we overwrite metadata only
                pass
            else:
                self._faiss_index.add(vec)
                self._id_map.append(chunk.chunk_id)
            self._metadata[chunk.chunk_id] = {
                "doc_id": chunk.doc_id, "page_num": chunk.page_num,
                "content": chunk.content, "token_count": chunk.token_count,
                "filename": getattr(chunk, "filename", ""),
            }

    async def search(self, query_embedding: list[float], top_k: int = 75,
                     doc_ids: Optional[list[str]] = None) -> list[dict]:
        """Vector similarity search returning chunk metadata + scores."""
        if self._pinecone_index:
            filter_expr = {"doc_id": {"$in": doc_ids}} if doc_ids else None
            res = self._pinecone_index.query(
                vector=query_embedding, top_k=top_k, include_metadata=True,
                filter=filter_expr
            )
            return [{"chunk_id": m.id, "score": m.score, **m.metadata}
                    for m in res.matches]

        if self._faiss_index is None or self._faiss_index.ntotal == 0:
            # In-memory fallback
            return self._memory_search(query_embedding, top_k, doc_ids)

        import faiss
        vec = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(vec)
        actual_k = min(top_k, self._faiss_index.ntotal)
        scores, ids = self._faiss_index.search(vec, actual_k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0 or idx >= len(self._id_map):
                continue
            chunk_id = self._id_map[idx]
            meta = self._metadata.get(chunk_id, {})
            if doc_ids and meta.get("doc_id") not in doc_ids:
                continue
            results.append({"chunk_id": chunk_id, "score": float(score), **meta})
        return results

    def _memory_search(self, query_embedding: list[float], top_k: int,
                       doc_ids: Optional[list[str]]) -> list[dict]:
        """Brute-force cosine similarity over in-memory store."""
        q = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        results = []
        for chunk_id, meta in self._metadata.items():
            if doc_ids and meta.get("doc_id") not in doc_ids:
                continue
            emb = meta.get("embedding")
            if not emb:
                continue
            v = np.array(emb, dtype=np.float32)
            score = float(np.dot(q, v) / (q_norm * np.linalg.norm(v) + 1e-9))
            results.append({"chunk_id": chunk_id, "score": score, **{k: v for k, v in meta.items() if k != "embedding"}})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    async def delete_by_filter(self, doc_id: str, page_num: Optional[int] = None) -> int:
        """Delete chunks matching doc_id (and optionally page_num)."""
        deleted = 0
        to_remove = []
        for chunk_id, meta in self._metadata.items():
            if meta.get("doc_id") != doc_id:
                continue
            if page_num is not None and meta.get("page_num") != page_num:
                continue
            to_remove.append(chunk_id)
        for chunk_id in to_remove:
            del self._metadata[chunk_id]
            if chunk_id in self._id_map:
                self._id_map.remove(chunk_id)
            deleted += 1
        if self._pinecone_index and to_remove:
            self._pinecone_index.delete(ids=to_remove)
        logger.info(f"Deleted {deleted} chunks for doc_id={doc_id}, page={page_num}")
        return deleted

    @property
    def total_vectors(self) -> int:
        return len(self._metadata)


# ══════════════════════════════════════════════════════════════
#  Document Parser
# ══════════════════════════════════════════════════════════════

async def parse_document(file_path: Path) -> list[tuple[int, str]]:
    """
    Parse a document file returning list of (page_num, text) tuples.
    Tries unstructured → PyMuPDF → pypdf in order.
    """
    suffix = file_path.suffix.lower()
    pages: list[tuple[int, str]] = []

    # Try PyMuPDF first (fast, handles most PDFs well)
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(str(file_path))
            for i, page in enumerate(doc):
                text = page.get_text("text").strip()
                if text:
                    pages.append((i + 1, text))
            doc.close()
            logger.info(f"Parsed {len(pages)} pages with PyMuPDF: {file_path.name}")
            return pages
        except Exception as e:
            logger.warning(f"PyMuPDF failed: {e}")

    # Try unstructured (handles PDF/DOCX/TXT/etc.)
    try:
        from unstructured.partition.auto import partition
        elements = await asyncio.to_thread(
            partition, filename=str(file_path), strategy="fast"
        )
        page_texts: dict[int, list[str]] = {}
        for el in elements:
            pg = getattr(el.metadata, "page_number", 1) or 1
            page_texts.setdefault(pg, []).append(str(el))
        for pg in sorted(page_texts):
            pages.append((pg, "\n".join(page_texts[pg])))
        logger.info(f"Parsed {len(pages)} pages with unstructured: {file_path.name}")
        return pages
    except Exception as e:
        logger.warning(f"unstructured failed: {e}")

    # Try pypdf as final fallback
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append((i + 1, text.strip()))
            logger.info(f"Parsed {len(pages)} pages with pypdf: {file_path.name}")
            return pages
        except Exception as e:
            logger.warning(f"pypdf failed: {e}")

    # Plain text files
    if suffix in (".txt", ".md"):
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        # Split into ~1-page chunks (3000 chars ≈ 1 page)
        for i, start in enumerate(range(0, len(text), 3000)):
            pages.append((i + 1, text[start:start + 3000]))
        return pages

    logger.error(f"Could not parse document: {file_path}")
    return []


# ══════════════════════════════════════════════════════════════
#  Document Index Manager
# ══════════════════════════════════════════════════════════════

class DocumentIndexManager:
    """
    Central manager for the document index.
    Supports CRUD operations at page-level granularity.
    """

    def __init__(self):
        self._embedder = EmbeddingProvider()
        self._chunker = SemanticChunker(
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        self._vector_store: Optional[VectorStore] = None
        self._registry: dict[str, IndexEntry] = {}      # doc_id → IndexEntry
        self._pages: dict[str, DocumentPage] = {}        # f"{doc_id}:{page}" → page
        self._lock = asyncio.Lock()
        self._progress_callbacks: list = []

    async def initialize(self) -> None:
        self._vector_store = VectorStore(dimension=self._embedder.dimension)
        await self._vector_store.initialize()
        logger.info("DocumentIndexManager initialized")

    # ── Progress Broadcasting ─────────────────────────────────

    def register_progress_callback(self, cb) -> None:
        self._progress_callbacks.append(cb)

    async def _broadcast_progress(self, progress: IndexingProgress) -> None:
        for cb in self._progress_callbacks:
            try:
                await cb(progress)
            except Exception:
                pass

    # ── CRUD Operations ───────────────────────────────────────

    async def add_document(
        self, file_path: Path, filename: str, doc_id: Optional[str] = None
    ) -> AsyncIterator[IndexingProgress]:
        """
        Full document ingestion pipeline:
        Parse → Chunk → Embed → Vectorize
        Yields IndexingProgress updates for real-time UI streaming.
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())
        entry = IndexEntry(
            doc_id=doc_id, filename=filename,
            file_size_bytes=file_path.stat().st_size if file_path.exists() else 0,
        )
        self._registry[doc_id] = entry

        async def _progress(stage, pct, pages_done=0, total=0, chunks=0, msg=""):
            entry.status = stage
            p = IndexingProgress(
                doc_id=doc_id, filename=filename, stage=stage,
                progress_pct=pct, pages_processed=pages_done,
                total_pages=total, chunks_created=chunks, message=msg,
            )
            await self._broadcast_progress(p)
            return p

        try:
            # Stage 1: Parsing
            yield await _progress(DocumentStatus.PARSING, 5.0, msg="Parsing document...")
            pages = await parse_document(file_path)
            entry.total_pages = len(pages)
            yield await _progress(DocumentStatus.CHUNKING, 20.0, 0, len(pages),
                                   msg=f"Parsed {len(pages)} pages. Chunking...")

            # Stage 2: Chunking
            all_chunks: list[DocumentChunk] = []
            for i, (page_num, text) in enumerate(pages):
                page_chunks = self._chunker.chunk_page(text, doc_id, page_num, filename=filename)
                all_chunks.extend(page_chunks)
                page_key = f"{doc_id}:{page_num}"
                self._pages[page_key] = DocumentPage(
                    doc_id=doc_id, page_num=page_num, content=text,
                    chunk_ids=[c.chunk_id for c in page_chunks],
                )
                pct = 20.0 + 30.0 * (i + 1) / max(len(pages), 1)
                yield await _progress(DocumentStatus.CHUNKING, pct, i + 1, len(pages),
                                       len(all_chunks), msg=f"Chunking page {i+1}/{len(pages)}...")

            entry.total_chunks = len(all_chunks)
            yield await _progress(DocumentStatus.EMBEDDING, 50.0, len(pages), len(pages),
                                   len(all_chunks), msg=f"Embedding {len(all_chunks)} chunks...")

            # Stage 3: Embedding (batch of 100)
            BATCH = 100
            for batch_start in range(0, len(all_chunks), BATCH):
                batch = all_chunks[batch_start:batch_start + BATCH]
                texts = [c.content for c in batch]
                embeddings = await self._embedder.embed_texts(texts)
                for chunk, emb in zip(batch, embeddings):
                    chunk.embedding = emb
                pct = 50.0 + 30.0 * (batch_start + len(batch)) / max(len(all_chunks), 1)
                yield await _progress(DocumentStatus.EMBEDDING, pct, len(pages), len(pages),
                                       len(all_chunks), msg=f"Embedded {batch_start + len(batch)}/{len(all_chunks)} chunks...")

            # Stage 4: Vectorizing
            yield await _progress(DocumentStatus.VECTORIZING, 85.0, len(pages), len(pages),
                                   len(all_chunks), msg="Upserting to vector store...")
            await self._vector_store.upsert(all_chunks)
            await self._vector_store.save()

            entry.status = DocumentStatus.INDEXED
            entry.last_modified = datetime.utcnow()
            yield await _progress(DocumentStatus.INDEXED, 100.0, len(pages), len(pages),
                                   len(all_chunks), msg="✓ Indexing complete!")

        except Exception as e:
            entry.status = DocumentStatus.ERROR
            entry.error_message = str(e)
            logger.exception(f"Failed to index {filename}")
            yield await _progress(DocumentStatus.ERROR, 0.0, msg=f"Error: {e}")

    async def update_page(self, doc_id: str, page_num: int, new_content: str) -> bool:
        """Replace a single page's content without rebuilding the entire index."""
        if doc_id not in self._registry:
            return False
        async with self._lock:
            # Delete old chunks for this page
            await self._vector_store.delete_by_filter(doc_id, page_num)
            # Create new chunks
            new_chunks = self._chunker.chunk_page(new_content, doc_id, page_num, filename=entry.filename)
            # Embed them
            embeddings = await self._embedder.embed_texts([c.content for c in new_chunks])
            for chunk, emb in zip(new_chunks, embeddings):
                chunk.embedding = emb
            # Upsert
            await self._vector_store.upsert(new_chunks)
            await self._vector_store.save()
            # Update page registry
            page_key = f"{doc_id}:{page_num}"
            self._pages[page_key] = DocumentPage(
                doc_id=doc_id, page_num=page_num, content=new_content,
                chunk_ids=[c.chunk_id for c in new_chunks],
            )
            entry = self._registry[doc_id]
            entry.version += 1
            entry.last_modified = datetime.utcnow()
            logger.info(f"Updated page {page_num} of doc {doc_id} ({len(new_chunks)} new chunks)")
        return True

    async def delete_page(self, doc_id: str, page_num: int) -> bool:
        """Remove a single page and its chunks from the index."""
        if doc_id not in self._registry:
            return False
        async with self._lock:
            deleted = await self._vector_store.delete_by_filter(doc_id, page_num)
            page_key = f"{doc_id}:{page_num}"
            self._pages.pop(page_key, None)
            entry = self._registry[doc_id]
            entry.total_pages = max(0, entry.total_pages - 1)
            entry.total_chunks = max(0, entry.total_chunks - deleted)
            entry.last_modified = datetime.utcnow()
            entry.version += 1
        return True

    async def delete_document(self, doc_id: str) -> bool:
        """Remove an entire document from the index."""
        if doc_id not in self._registry:
            return False
        async with self._lock:
            await self._vector_store.delete_by_filter(doc_id)
            keys = [k for k in self._pages if k.startswith(f"{doc_id}:")]
            for k in keys:
                del self._pages[k]
            del self._registry[doc_id]
        return True

    # ── Query Support ─────────────────────────────────────────

    async def search(self, query: str, top_k: int = 75,
                     doc_ids: Optional[list[str]] = None) -> list[dict]:
        """Stage 1 vector search."""
        embeddings = await self._embedder.embed_texts([query])
        return await self._vector_store.search(embeddings[0], top_k, doc_ids)

    # ── Read Operations ───────────────────────────────────────

    def get_all_documents(self) -> list[IndexEntry]:
        return list(self._registry.values())

    def get_document(self, doc_id: str) -> Optional[IndexEntry]:
        return self._registry.get(doc_id)

    def get_page_content(self, doc_id: str, page_num: int) -> Optional[str]:
        return self._pages.get(f"{doc_id}:{page_num}", DocumentPage(
            doc_id=doc_id, page_num=page_num, content=""
        )).content

    @property
    def total_documents(self) -> int:
        return len(self._registry)

    @property
    def total_indexed_documents(self) -> int:
        return sum(1 for e in self._registry.values() if e.status == DocumentStatus.INDEXED)

    @property
    def total_vectors(self) -> int:
        return self._vector_store.total_vectors if self._vector_store else 0


# ── Singleton ─────────────────────────────────────────────────
_index_manager: Optional[DocumentIndexManager] = None


def get_index_manager() -> DocumentIndexManager:
    global _index_manager
    if _index_manager is None:
        _index_manager = DocumentIndexManager()
    return _index_manager
