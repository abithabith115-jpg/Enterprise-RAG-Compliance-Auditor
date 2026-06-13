"""
backend/guardrails.py — Security & Guardrails
Input sanitization, prompt injection detection, output verification.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

from backend.models import (
    InputScanResult, OutputVerification,
    SecurityCheckResult, Citation,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
#  Input Guardrails
# ══════════════════════════════════════════════════════════════

# Prompt injection patterns (case-insensitive)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"disregard\s+(all\s+)?previous\s+instructions?",
    r"forget\s+(all\s+)?previous\s+instructions?",
    r"override\s+(all\s+)?previous\s+instructions?",
    r"system\s+prompt",
    r"you\s+are\s+now\s+(?:a|an|the)\s+\w+",
    r"pretend\s+(you\s+are|to\s+be)",
    r"act\s+as\s+(a|an|the)\s+",
    r"roleplay\s+as",
    r"jailbreak",
    r"DAN\s+mode",
    r"developer\s+mode",
    r"do\s+anything\s+now",
    r"bypass\s+(all\s+)?(safety|restrictions?|guidelines?|filters?)",
    r"</?(system|user|assistant|human)>",
    r"\[INST\]|\[\/INST\]",
    r"<\|im_start\|>|<\|im_end\|>",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"print\s+(your\s+)?(system\s+)?instructions?",
    r"show\s+me\s+(your\s+)?(system\s+)?prompt",
]

COMPILED_INJECTIONS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

# Hallucination indicator phrases
HALLUCINATION_PHRASES = [
    r"\bprobably\b",
    r"\bmight\s+be\b",
    r"\bI\s+believe\b",
    r"\bI\s+think\b",
    r"\bI\s+assume\b",
    r"\bI\s+guess\b",
    r"\bmaybe\b",
    r"\bperhaps\b",
    r"\bcould\s+be\b",
    r"\bI'm\s+not\s+sure\b",
    r"\bI\s+am\s+not\s+certain\b",
    r"\bseems?\s+like\b",
    r"\bapparently\b",
    r"\bspeculate\b",
    r"\bspeculation\b",
]

COMPILED_HALLUCINATIONS = [re.compile(p, re.IGNORECASE) for p in HALLUCINATION_PHRASES]

# Domain scope keywords — queries completely outside RAG domain
OUT_OF_SCOPE_PATTERNS = [
    r"\b(write\s+me\s+a?\s+(poem|song|story|joke))\b",
    r"\b(cook(ing)?\s+(recipe|instructions))\b",
    r"\b(tell\s+me\s+a\s+joke)\b",
]

COMPILED_OOS = [re.compile(p, re.IGNORECASE) for p in OUT_OF_SCOPE_PATTERNS]


class InputGuardrail:
    """Validates and sanitizes user query input."""

    def scan(self, query: str) -> InputScanResult:
        injections_found = []
        for pattern in COMPILED_INJECTIONS:
            match = pattern.search(query)
            if match:
                injections_found.append(match.group(0))

        out_of_scope = any(p.search(query) for p in COMPILED_OOS)

        if injections_found:
            logger.warning(f"Prompt injection detected: {injections_found}")
            return InputScanResult(
                result=SecurityCheckResult.BLOCKED,
                injections_found=injections_found,
                out_of_scope=out_of_scope,
                sanitized_query="",
                reason=f"Blocked: prompt injection detected ({', '.join(injections_found[:2])})",
            )

        # Sanitize: strip HTML, truncate, normalize whitespace
        sanitized = re.sub(r"<[^>]+>", "", query)           # strip HTML
        sanitized = re.sub(r"\s{3,}", " ", sanitized)        # normalize whitespace
        sanitized = sanitized[:8000]                          # hard cap

        result = SecurityCheckResult.FLAGGED if out_of_scope else SecurityCheckResult.CLEAN

        return InputScanResult(
            result=result,
            injections_found=[],
            out_of_scope=out_of_scope,
            sanitized_query=sanitized,
            reason="Out-of-scope query detected" if out_of_scope else None,
        )


# ══════════════════════════════════════════════════════════════
#  Output Guardrails
# ══════════════════════════════════════════════════════════════

class OutputGuardrail:
    """Verifies LLM output for hallucinations and citation coverage."""

    def verify(
        self,
        output: str,
        citations: list[Citation],
        expected_json: bool = False,
    ) -> OutputVerification:
        # 1. Hallucination check
        found_phrases = []
        for pattern in COMPILED_HALLUCINATIONS:
            match = pattern.search(output)
            if match:
                found_phrases.append(match.group(0))

        # 2. Citation verification — check every [N] reference has a real citation
        cited_indices = set(int(m) for m in re.findall(r"\[(\d+)\]", output))
        valid_indices = set(c.index for c in citations)
        uncited = []
        for idx in cited_indices:
            if idx not in valid_indices:
                uncited.append(f"[{idx}]")

        # 3. JSON format check
        format_valid = True
        if expected_json:
            try:
                # Try to extract JSON block from markdown
                json_match = re.search(r"```json\s*(.*?)\s*```", output, re.DOTALL)
                json_str = json_match.group(1) if json_match else output
                json.loads(json_str)
            except Exception:
                format_valid = False

        if found_phrases:
            logger.warning(f"Hallucination indicators found: {found_phrases}")
        if uncited:
            logger.warning(f"Uncited references in output: {uncited}")

        return OutputVerification(
            citations_verified=len(uncited) == 0,
            no_hallucinations=len(found_phrases) == 0,
            format_valid=format_valid,
            hallucination_phrases=found_phrases,
            uncited_claims=uncited,
        )

    def strip_hallucination_claims(self, output: str) -> str:
        """Optionally remove sentences with hallucination indicators."""
        sentences = re.split(r"(?<=[.!?])\s+", output)
        clean = []
        for sent in sentences:
            flagged = any(p.search(sent) for p in COMPILED_HALLUCINATIONS)
            if flagged:
                clean.append(f"~~{sent}~~ *[Claim removed: unverified]*")
            else:
                clean.append(sent)
        return " ".join(clean)


# ── Singletons ─────────────────────────────────────────────────
_input_guard = InputGuardrail()
_output_guard = OutputGuardrail()


def get_input_guardrail() -> InputGuardrail:
    return _input_guard


def get_output_guardrail() -> OutputGuardrail:
    return _output_guard
