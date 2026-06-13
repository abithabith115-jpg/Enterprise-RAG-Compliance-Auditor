"""
backend/llm_manager.py — Multi-Provider LLM Manager with Circuit Breaker
Provider chain: GPT-4/Claude → Gemini → Local Llama
Circuit breaker: unhealthy after 3 failures, auto-recovery after 5 min.
Graceful degradation: total failure → formatted raw chunks + warning banner.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

from backend.config import get_settings
from backend.models import ProviderHealth, ProviderStatus

logger = logging.getLogger(__name__)
settings = get_settings()


# ══════════════════════════════════════════════════════════════
#  Circuit Breaker State Machine
# ══════════════════════════════════════════════════════════════

class CircuitState(str, Enum):
    CLOSED = "closed"        # Normal operation
    OPEN = "open"            # Blocked — too many failures
    HALF_OPEN = "half_open"  # Testing recovery


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int = 3, recovery_timeout: int = 300):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure: Optional[datetime] = None
        self.last_success: Optional[datetime] = None
        self.opened_at: Optional[datetime] = None
        self._latencies: list[float] = []

    def record_success(self, latency_ms: float = 0.0) -> None:
        self.failure_count = 0
        self.last_success = datetime.utcnow()
        self.state = CircuitState.CLOSED
        self._latencies.append(latency_ms)
        if len(self._latencies) > 50:
            self._latencies.pop(0)

    def record_failure(self) -> None:
        self.failure_count += 1
        self.last_failure = datetime.utcnow()
        if self.failure_count >= self.failure_threshold:
            if self.state != CircuitState.OPEN:
                logger.warning(f"Circuit OPEN for provider: {self.name}")
                self.state = CircuitState.OPEN
                self.opened_at = datetime.utcnow()

    def is_available(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            # Check if recovery timeout has elapsed
            if (self.opened_at and
                    datetime.utcnow() - self.opened_at >= timedelta(seconds=self.recovery_timeout)):
                logger.info(f"Circuit HALF-OPEN for provider: {self.name}")
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        return True  # HALF_OPEN allows one test request

    @property
    def avg_latency_ms(self) -> float:
        return sum(self._latencies) / max(len(self._latencies), 1)

    def to_model(self) -> ProviderHealth:
        status_map = {
            CircuitState.CLOSED: ProviderStatus.HEALTHY,
            CircuitState.HALF_OPEN: ProviderStatus.DEGRADED,
            CircuitState.OPEN: ProviderStatus.CIRCUIT_OPEN,
        }
        return ProviderHealth(
            name=self.name,
            status=status_map[self.state],
            failure_count=self.failure_count,
            last_failure=self.last_failure,
            last_success=self.last_success,
            avg_latency_ms=self.avg_latency_ms,
            circuit_opens_at=self.opened_at,
        )


# ══════════════════════════════════════════════════════════════
#  LLM Provider Implementations
# ══════════════════════════════════════════════════════════════

DEGRADATION_BANNER = (
    "\n\n---\n"
    "⚠️ **[AI generation offline — displaying source documents]**\n"
    "All LLM providers are currently unavailable. "
    "The following are the most relevant retrieved source documents:\n\n"
)


async def _call_openai(prompt: str, system: str, max_tokens: int) -> str:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.1,
    )
    return response.choices[0].message.content or ""


async def _call_anthropic(prompt: str, system: str, max_tokens: int) -> str:
    from anthropic import AsyncAnthropic
    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    message = await client.messages.create(
        model=settings.anthropic_model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


async def _call_gemini(prompt: str, system: str, max_tokens: int) -> str:
    import google.generativeai as genai
    genai.configure(api_key=settings.google_api_key)
    model = genai.GenerativeModel(
        model_name=settings.gemini_model,
        system_instruction=system,
    )
    response = await asyncio.to_thread(
        model.generate_content,
        prompt,
        generation_config={"max_output_tokens": max_tokens},
    )
    return response.text


async def _call_ollama(prompt: str, system: str, max_tokens: int) -> str:
    import httpx
    payload = {
        "model": settings.ollama_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"num_predict": max_tokens},
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{settings.ollama_base_url}/api/chat",
            json=payload,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


# ══════════════════════════════════════════════════════════════
#  LLM Manager
# ══════════════════════════════════════════════════════════════

class LLMManager:
    """
    Multi-provider LLM manager with automatic failover and circuit breakers.
    Provider chain: (OpenAI, Anthropic) → Gemini → Local Llama
    """

    def __init__(self):
        self._providers = self._build_provider_chain()
        self._circuits: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                name,
                failure_threshold=settings.cb_failure_threshold,
                recovery_timeout=settings.cb_recovery_timeout,
            )
            for name, _ in self._providers
        }

    def _build_provider_chain(self) -> list[tuple[str, callable]]:
        """Build ordered list of (name, coroutine_fn) pairs.
        Order: Google Gemini → OpenAI → Anthropic → Local Llama
        (Gemini is listed first as it's the most reliably available provider)
        """
        chain = []
        # Try Gemini first — fastest and most reliable with API key
        if settings.google_api_key:
            chain.append(("Google Gemini", _call_gemini))
        # OpenAI as secondary
        if settings.openai_api_key:
            chain.append(("OpenAI GPT-4", _call_openai))
        # Anthropic as tertiary
        if settings.anthropic_api_key:
            chain.append(("Anthropic Claude", _call_anthropic))
        # Always include local Ollama as final fallback
        chain.append(("Local Llama (Ollama)", _call_ollama))
        return chain

    async def generate(
        self,
        prompt: str,
        system: str = "You are a helpful enterprise AI assistant.",
        max_tokens: int = 2000,
        retrieved_chunks: Optional[list] = None,
    ) -> tuple[str, str, bool]:
        """
        Generate a response using the best available provider.
        Returns: (response_text, provider_name, was_degraded)
        """
        last_error = None

        for name, fn in self._providers:
            cb = self._circuits[name]
            if not cb.is_available():
                logger.info(f"Skipping {name} (circuit open)")
                continue

            t_start = time.perf_counter()
            try:
                logger.info(f"Attempting generation with {name}...")
                response = await asyncio.wait_for(
                    fn(prompt, system, max_tokens),
                    timeout=30.0,
                )
                latency = (time.perf_counter() - t_start) * 1000
                cb.record_success(latency)
                logger.info(f"Generation succeeded with {name} in {latency:.1f}ms")
                return response, name, False
            except asyncio.TimeoutError:
                logger.warning(f"{name} timed out after 30s")
                cb.record_failure()
                last_error = f"{name}: timeout"
            except Exception as e:
                logger.warning(f"{name} failed: {e}")
                cb.record_failure()
                last_error = f"{name}: {str(e)[:100]}"

        # ── TOTAL FAILURE — Graceful Degradation ─────────────
        logger.error(f"ALL LLM providers failed. Last error: {last_error}")
        return self._build_degraded_response(retrieved_chunks), "DEGRADED", True

    def _build_degraded_response(self, chunks: Optional[list]) -> str:
        """Return formatted raw retrieved chunks with warning banner."""
        if not chunks:
            return (
                DEGRADATION_BANNER +
                "*No source documents are available at this time.*\n"
                "Please try again later or contact system support."
            )
        parts = [DEGRADATION_BANNER]
        for i, chunk in enumerate(chunks, 1):
            doc = getattr(chunk, "filename", chunk.get("filename", "Unknown") if isinstance(chunk, dict) else "Unknown")
            page = getattr(chunk, "page_num", chunk.get("page_num", "?") if isinstance(chunk, dict) else "?")
            content = getattr(chunk, "content", chunk.get("content", "") if isinstance(chunk, dict) else "")
            score = getattr(chunk, "rerank_score", chunk.get("rerank_score", 0.0) if isinstance(chunk, dict) else 0.0) or 0.0
            parts.append(
                f"### Source [{i}] — {doc}, Page {page} (relevance: {score:.2f})\n\n"
                f"{content}\n\n---\n"
            )
        return "".join(parts)

    def get_health(self) -> list[ProviderHealth]:
        return [cb.to_model() for cb in self._circuits.values()]

    def get_circuit(self, provider_name: str) -> Optional[CircuitBreaker]:
        return self._circuits.get(provider_name)


# ── Singleton ─────────────────────────────────────────────────
_llm_manager: Optional[LLMManager] = None


def get_llm_manager() -> LLMManager:
    global _llm_manager
    if _llm_manager is None:
        _llm_manager = LLMManager()
    return _llm_manager
