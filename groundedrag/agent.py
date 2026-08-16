"""The core idea of this project: don't trust the first answer.

Standard RAG: retrieve -> generate -> return.
GroundedRAG:  retrieve -> generate -> VERIFY against sources -> retry with a
              rewritten query if unsupported -> return an answer that is
              either well-grounded or honestly flagged as low-confidence.

This closes the most common RAG failure mode: a fluent answer that quietly
drifts from what the documents actually say.
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from .config import settings
from .llm import BaseLLM
from .retriever import retrieve as default_retrieve

ANSWER_SYSTEM = """You are a careful research assistant. Answer the user's \
question using ONLY the numbered source excerpts provided. Cite every \
factual claim with the matching bracketed number, e.g. [1]. If the sources \
do not contain enough information to answer, say so plainly instead of \
guessing."""

VERIFY_SYSTEM = """You are a strict fact-checking judge. You will be given \
numbered source excerpts and a draft answer that cites them. Check whether \
every cited claim is actually supported by the excerpt it cites.

Respond with ONLY a JSON object, no other text, in this exact shape:
{"groundedness_score": <float 0.0-1.0>, "unsupported_claims": ["..."], "verdict": "grounded" | "not_grounded"}

Score 1.0 means every claim is fully supported. Score 0.0 means the answer \
is fabricated or unrelated to the sources."""

REWRITE_SYSTEM = """You rewrite search queries. Given the original question \
and a list of claims that could not be verified against the retrieved \
documents, produce ONE improved search query likely to retrieve better \
supporting evidence. Respond with ONLY the rewritten query text, nothing \
else."""


@dataclass
class AgentResult:
    question: str
    answer: str
    citations: list[dict]
    groundedness_score: float
    grounded: bool
    attempts: int
    trace: list[str] = field(default_factory=list)


def _format_context(hits: list[dict]) -> str:
    lines = []
    for h in hits:
        lines.append(f"[{h['rank']}] (source: {h['source']}) {h['text']}")
    return "\n\n".join(lines)


def _parse_json_block(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    return json.loads(cleaned)


def ask(
    question: str,
    llm: BaseLLM,
    retrieve_fn=default_retrieve,
    top_k: int | None = None,
    threshold: float | None = None,
    max_retries: int | None = None,
) -> AgentResult:
    threshold = threshold if threshold is not None else settings.groundedness_threshold
    max_retries = max_retries if max_retries is not None else settings.max_verification_retries

    trace: list[str] = []
    query = question
    hits: list[dict] = []
    answer = ""
    score = 0.0

    for attempt in range(1, max_retries + 2):  # +1 initial attempt
        hits = retrieve_fn(query, top_k=top_k)
        trace.append(f"attempt {attempt}: retrieved {len(hits)} chunks for query={query!r}")

        if not hits:
            answer = "I don't have enough information in the indexed documents to answer this."
            score = 0.0
            trace.append("no chunks retrieved; stopping")
            break

        context = _format_context(hits)
        answer = llm.complete(
            ANSWER_SYSTEM,
            f"Sources:\n{context}\n\nQuestion: {question}",
        )

        verify_raw = llm.complete(
            VERIFY_SYSTEM,
            f"Sources:\n{context}\n\nDraft answer:\n{answer}",
        )
        try:
            verdict = _parse_json_block(verify_raw)
            score = float(verdict.get("groundedness_score", 0.0))
            unsupported = verdict.get("unsupported_claims", [])
        except (json.JSONDecodeError, ValueError, TypeError):
            score = 0.0
            unsupported = ["(verifier returned unparseable output)"]

        trace.append(f"attempt {attempt}: groundedness_score={score:.2f}")

        if score >= threshold:
            trace.append("threshold met; accepting answer")
            break

        if attempt <= max_retries:
            query = llm.complete(
                REWRITE_SYSTEM,
                f"Original question: {question}\nUnsupported claims: {unsupported}",
            ).strip()
            trace.append(f"rewriting query -> {query!r}")
        else:
            answer = (
                "I could not find sufficiently well-supported evidence in the "
                "indexed documents to answer this confidently. Best-effort, "
                f"low-confidence answer follows:\n\n{answer}"
            )
            trace.append("max retries exhausted; returning flagged low-confidence answer")

    return AgentResult(
        question=question,
        answer=answer,
        citations=hits,
        groundedness_score=score,
        grounded=score >= threshold,
        attempts=len(trace),
        trace=trace,
    )
