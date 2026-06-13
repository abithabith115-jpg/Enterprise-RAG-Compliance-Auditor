"""
backend/workflow_engine.py — Process-Driven Workflow Automation Engine
Three workflow modes:
  1. Compliance Auditor — Contract analysis against policy corpus
  2. Research Assistant — Multi-path Tree of Thoughts synthesis
  3. Support Router    — Ticket classification & routing
Each mode uses Chain of Thought (CoT), Tree of Thoughts (ToT), or ReAct.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Optional

from backend.config import get_settings
from backend.models import (
    Citation, QueryRequest, ReasoningMode,
    RetrievalResult, WorkflowMode, WorkflowResult,
)

logger = logging.getLogger(__name__)
settings = get_settings()


# ══════════════════════════════════════════════════════════════
#  System Prompts
# ══════════════════════════════════════════════════════════════

BASE_SYSTEM = """You are an enterprise-grade RAG Automation System — NOT a general chatbot.

BEHAVIORAL BOUNDARIES:
- Only answer questions that can be supported by the provided source documents.
- Every factual claim MUST cite a source using [N] notation.
- Never speculate or invent information not in the sources.
- Refuse requests outside your operational domain (document analysis, research, support routing).
- Output structured, professional analysis — not conversational responses.

OUTPUT FORMAT:
- Use Markdown with clear headings.
- Every factual claim must end with a citation [N].
- Confidence levels must be explicit when evidence is partial.
"""

COMPLIANCE_SYSTEM = BASE_SYSTEM + """
ROLE: Compliance Auditor AI
TASK: Analyze submitted documents against the policy corpus.
- Identify policy violations with precision.
- Cite the exact policy clause violated using [N] notation.
- Structure output as: Executive Summary → Violations Found → Risk Level → Recommendations.
- Use legal-grade language. Never soften findings.
"""

RESEARCH_SYSTEM = BASE_SYSTEM + """
ROLE: Research Assistant AI  
TASK: Synthesize comprehensive research reports from retrieved documents.
- Decompose the query into sub-questions and answer each systematically.
- Present multiple perspectives where evidence conflicts.
- Structure output as: Abstract → Key Findings → Analysis → Conclusions → Citations.
- Maintain academic rigor. Every paragraph must cite sources.
"""

SUPPORT_SYSTEM = BASE_SYSTEM + """
ROLE: Enterprise Support Router AI
TASK: Classify support tickets, draft responses, and route escalations.
- Classify ticket: Category | Priority (Critical/High/Medium/Low) | Confidence (0-100%).
- Draft a professional email response using retrieved knowledge base solutions.
- If confidence < 70%, flag for human escalation.
- Structure output as JSON block followed by email draft.
"""


# ══════════════════════════════════════════════════════════════
#  Reasoning Framework Builders
# ══════════════════════════════════════════════════════════════

def build_cot_prompt(query: str, context: str, mode: WorkflowMode) -> str:
    """Chain of Thought — step-by-step explicit reasoning."""
    return f"""RETRIEVED CONTEXT:
{context}

USER QUERY: {query}

INSTRUCTIONS — Chain of Thought Reasoning:
Think through this step by step:
1. What is the core question being asked?
2. What relevant information exists in the retrieved context?
3. What are the key facts, with their citations?
4. What conclusions follow logically from the evidence?
5. Are there any gaps, contradictions, or caveats?
6. Formulate your final structured response.

Begin your analysis:"""


def build_tot_prompt(query: str, context: str, sub_questions: list[str]) -> str:
    """Tree of Thoughts — multi-path evaluation."""
    sq_text = "\n".join(f"  {i+1}. {q}" for i, q in enumerate(sub_questions))
    return f"""RETRIEVED CONTEXT:
{context}

ORIGINAL QUERY: {query}

INSTRUCTIONS — Tree of Thoughts Analysis:
Decomposed sub-questions:
{sq_text}

For each sub-question:
A) Explore multiple answer paths from the evidence
B) Evaluate which path is best supported by citations
C) Select the strongest answer

Then synthesize all sub-answers into a unified, cited response.

Begin multi-path analysis:"""


def build_react_prompt(query: str, context: str, tools_available: list[str]) -> str:
    """ReAct — Reason + Act interleaved."""
    return f"""RETRIEVED CONTEXT:
{context}

USER QUERY: {query}
AVAILABLE TOOLS: {', '.join(tools_available)}

INSTRUCTIONS — ReAct Framework:
Follow this cycle: Thought → Action → Observation → Repeat until Answer

Format:
Thought: [What do I need to figure out?]
Action: [retrieve_context | classify | summarize | calculate_risk]
Observation: [What the context tells me]
... (repeat as needed)
Answer: [Final synthesized response with citations]

Begin:"""


async def decompose_query(query: str, llm_manager) -> list[str]:
    """Break complex query into sub-questions using LLM."""
    prompt = f"""Break this research query into 3-5 specific sub-questions that, when answered individually, will comprehensively address the main query.

Query: {query}

Return ONLY a JSON array of sub-question strings. Example:
["What is X?", "How does Y relate to Z?", "What are the implications of W?"]"""

    try:
        response, _, _ = await llm_manager.generate(
            prompt=prompt,
            system="You are a query decomposition expert. Return only valid JSON.",
            max_tokens=300,
        )
        # Extract JSON
        import re
        match = re.search(r"\[.*?\]", response, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception as e:
        logger.warning(f"Query decomposition failed: {e}")

    # Fallback: split by key terms
    return [
        f"What is the main concept in: {query}",
        f"What evidence supports: {query}",
        f"What are the implications of: {query}",
    ]


# ══════════════════════════════════════════════════════════════
#  Workflow Implementations
# ══════════════════════════════════════════════════════════════

async def run_compliance_auditor(
    request: QueryRequest,
    retrieval_result: RetrievalResult,
    llm_manager,
    output_guardrail,
) -> WorkflowResult:
    """
    Compliance Auditor Workflow:
    Analyze query/document against retrieved policy corpus.
    Flag violations with citations. CoT reasoning.
    """
    t_start = time.perf_counter()
    context = _build_context_string(retrieval_result.chunks)

    if request.reasoning_mode == ReasoningMode.COT:
        prompt = build_cot_prompt(request.query, context, WorkflowMode.COMPLIANCE_AUDITOR)
        reasoning_trace = ["Analyzing query context...", "Searching for policy violations...",
                           "Mapping violations to clauses...", "Assessing risk levels..."]
    else:
        prompt = build_react_prompt(
            request.query, context,
            ["retrieve_policy_clause", "assess_risk_level", "generate_citation"]
        )
        reasoning_trace = ["ReAct: Thinking about compliance scope...",
                           "Action: retrieve_policy_clause", "Evaluating violations..."]

    output, provider, degraded = await llm_manager.generate(
        prompt=prompt,
        system=COMPLIANCE_SYSTEM,
        max_tokens=2500,
        retrieved_chunks=retrieval_result.chunks,
    )

    citations = _build_citations(retrieval_result.chunks)
    verification = output_guardrail.verify(output, citations)
    confidence = _calculate_confidence(retrieval_result, verification)

    return WorkflowResult(
        session_id=request.session_id,
        query=request.query,
        workflow_mode=WorkflowMode.COMPLIANCE_AUDITOR,
        reasoning_mode=request.reasoning_mode,
        output=output,
        citations=citations,
        retrieval_result=retrieval_result,
        confidence_score=confidence,
        reasoning_trace=reasoning_trace,
        token_budget_used=len(context.split()) + len(prompt.split()),
        token_budget_total=settings.max_tokens_context,
        provider_used=provider,
        latency_ms=(time.perf_counter() - t_start) * 1000,
        degraded_mode=degraded,
        degradation_message="AI generation offline — displaying source documents" if degraded else None,
    )


async def run_research_assistant(
    request: QueryRequest,
    retrieval_result: RetrievalResult,
    llm_manager,
    output_guardrail,
) -> WorkflowResult:
    """
    Research Assistant Workflow:
    Decompose → Parallel retrieval → ToT synthesis → Cited report.
    """
    t_start = time.perf_counter()
    context = _build_context_string(retrieval_result.chunks)
    reasoning_trace = []
    tot_tree = {}

    if request.reasoning_mode == ReasoningMode.TOT:
        # Decompose into sub-questions
        sub_questions = await decompose_query(request.query, llm_manager)
        reasoning_trace.append(f"Decomposed into {len(sub_questions)} sub-questions")
        reasoning_trace.extend([f"Sub-Q{i+1}: {q}" for i, q in enumerate(sub_questions)])

        # Build ToT tree structure
        tot_tree = {
            "root": request.query,
            "branches": [
                {"question": q, "status": "explored", "depth": 1}
                for q in sub_questions
            ]
        }
        prompt = build_tot_prompt(request.query, context, sub_questions)
    elif request.reasoning_mode == ReasoningMode.REACT:
        prompt = build_react_prompt(
            request.query, context,
            ["retrieve_papers", "summarize_section", "cross_reference", "synthesize"]
        )
        reasoning_trace = ["ReAct: Planning research strategy...",
                           "Action: retrieve_papers", "Action: cross_reference",
                           "Action: synthesize → generating cited report"]
    else:  # CoT default
        prompt = build_cot_prompt(request.query, context, WorkflowMode.RESEARCH_ASSISTANT)
        reasoning_trace = [
            "Identifying core research question...",
            "Extracting key evidence from sources...",
            "Analyzing supporting and contradicting evidence...",
            "Synthesizing comprehensive findings...",
            "Formulating conclusions with citations...",
        ]

    output, provider, degraded = await llm_manager.generate(
        prompt=prompt,
        system=RESEARCH_SYSTEM,
        max_tokens=3000,
        retrieved_chunks=retrieval_result.chunks,
    )

    citations = _build_citations(retrieval_result.chunks)
    verification = output_guardrail.verify(output, citations)
    confidence = _calculate_confidence(retrieval_result, verification)

    return WorkflowResult(
        session_id=request.session_id,
        query=request.query,
        workflow_mode=WorkflowMode.RESEARCH_ASSISTANT,
        reasoning_mode=request.reasoning_mode,
        output=output,
        citations=citations,
        retrieval_result=retrieval_result,
        confidence_score=confidence,
        reasoning_trace=reasoning_trace,
        tot_tree=tot_tree if tot_tree else None,
        token_budget_used=len(context.split()) + len(prompt.split()),
        token_budget_total=settings.max_tokens_context,
        provider_used=provider,
        latency_ms=(time.perf_counter() - t_start) * 1000,
        degraded_mode=degraded,
        degradation_message="AI generation offline — displaying source documents" if degraded else None,
    )


async def run_support_router(
    request: QueryRequest,
    retrieval_result: RetrievalResult,
    llm_manager,
    output_guardrail,
) -> WorkflowResult:
    """
    Support Router Workflow:
    Classify → Retrieve solutions → Draft email → Auto-route.
    """
    t_start = time.perf_counter()
    context = _build_context_string(retrieval_result.chunks)

    prompt = f"""RETRIEVED KNOWLEDGE BASE:
{context}

SUPPORT TICKET: {request.query}

TASK:
1. Classify this ticket (Category, Priority, Confidence %)
2. Draft a professional email response using the knowledge base
3. Determine routing: if confidence < 70%, flag for human escalation

Return in this exact format:

```json
{{
  "classification": {{
    "category": "...",
    "priority": "Critical|High|Medium|Low",
    "confidence": 0-100,
    "route_to_human": true|false,
    "escalation_reason": "..." 
  }}
}}
```

**Email Draft:**

Subject: Re: [Ticket] ...

Dear [Customer Name],

[Professional response using knowledge base with citations [N]]

Best regards,
Support Team

**Reasoning:**
[Explain classification and routing decision]"""

    reasoning_trace = [
        "Parsing support ticket content...",
        "Classifying category and priority...",
        "Retrieving relevant KB solutions...",
        "Drafting professional email response...",
        "Evaluating confidence for routing decision...",
    ]

    output, provider, degraded = await llm_manager.generate(
        prompt=prompt,
        system=SUPPORT_SYSTEM,
        max_tokens=2000,
        retrieved_chunks=retrieval_result.chunks,
    )

    citations = _build_citations(retrieval_result.chunks)
    verification = output_guardrail.verify(output, citations, expected_json=True)
    confidence = _calculate_confidence(retrieval_result, verification)

    return WorkflowResult(
        session_id=request.session_id,
        query=request.query,
        workflow_mode=WorkflowMode.SUPPORT_ROUTER,
        reasoning_mode=request.reasoning_mode,
        output=output,
        citations=citations,
        retrieval_result=retrieval_result,
        confidence_score=confidence,
        reasoning_trace=reasoning_trace,
        token_budget_used=len(context.split()) + len(prompt.split()),
        token_budget_total=settings.max_tokens_context,
        provider_used=provider,
        latency_ms=(time.perf_counter() - t_start) * 1000,
        degraded_mode=degraded,
        degradation_message="AI generation offline — displaying source documents" if degraded else None,
    )


# ══════════════════════════════════════════════════════════════
#  Workflow Engine (Orchestrator)
# ══════════════════════════════════════════════════════════════

class WorkflowEngine:
    def __init__(self, retrieval_pipeline, llm_manager, output_guardrail):
        self._retrieval = retrieval_pipeline
        self._llm = llm_manager
        self._guardrail = output_guardrail
        self._workflow_map = {
            WorkflowMode.COMPLIANCE_AUDITOR: run_compliance_auditor,
            WorkflowMode.RESEARCH_ASSISTANT: run_research_assistant,
            WorkflowMode.SUPPORT_ROUTER: run_support_router,
        }

    async def execute(self, request: QueryRequest) -> WorkflowResult:
        logger.info(f"Executing workflow: {request.workflow_mode} | {request.reasoning_mode}")

        # Retrieve context
        retrieval_result = await self._retrieval.retrieve(request)

        # Run appropriate workflow
        workflow_fn = self._workflow_map[request.workflow_mode]
        result = await workflow_fn(
            request, retrieval_result, self._llm, self._guardrail
        )

        logger.info(
            f"Workflow complete: confidence={result.confidence_score:.2f} "
            f"provider={result.provider_used} latency={result.latency_ms:.0f}ms "
            f"degraded={result.degraded_mode}"
        )
        return result


# ══════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════

def _build_context_string(chunks) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        doc = getattr(chunk, "filename", "Unknown")
        page = getattr(chunk, "page_num", "?")
        content = getattr(chunk, "content", "")
        score = getattr(chunk, "rerank_score", 0.0) or 0.0
        parts.append(
            f"[{i}] SOURCE: {doc}, Page {page} (relevance: {score:.2f})\n{content}"
        )
    return "\n\n---\n\n".join(parts)


def _build_citations(chunks) -> list[Citation]:
    citations = []
    for i, chunk in enumerate(chunks, 1):
        citations.append(Citation(
            index=i,
            chunk_id=getattr(chunk, "chunk_id", ""),
            doc_id=getattr(chunk, "doc_id", ""),
            filename=getattr(chunk, "filename", "Unknown"),
            page_num=getattr(chunk, "page_num", 0),
            excerpt=getattr(chunk, "content", "")[:200] + "...",
            rerank_score=getattr(chunk, "rerank_score", 0.0) or 0.0,
        ))
    return citations


def _calculate_confidence(retrieval_result: RetrievalResult, verification) -> float:
    """Calculate composite confidence from retrieval and output verification."""
    # Average rerank score of top chunks
    chunks = retrieval_result.chunks
    if not chunks:
        return 0.0
    avg_rerank = sum(
        getattr(c, "rerank_score", 0.0) or 0.0 for c in chunks
    ) / len(chunks)

    # Penalties
    penalty = 0.0
    if not getattr(verification, "citations_verified", True):
        penalty += 0.15
    if not getattr(verification, "no_hallucinations", True):
        penalty += 0.20
    if not getattr(verification, "format_valid", True):
        penalty += 0.05

    confidence = max(0.0, min(1.0, avg_rerank - penalty))
    return round(confidence, 3)


# ── Singleton ─────────────────────────────────────────────────
_workflow_engine: Optional[WorkflowEngine] = None


def get_workflow_engine() -> WorkflowEngine:
    global _workflow_engine
    if _workflow_engine is None:
        from backend.retrieval_pipeline import get_retrieval_pipeline
        from backend.llm_manager import get_llm_manager
        from backend.guardrails import get_output_guardrail
        _workflow_engine = WorkflowEngine(
            get_retrieval_pipeline(),
            get_llm_manager(),
            get_output_guardrail(),
        )
    return _workflow_engine
