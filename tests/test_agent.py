import json
from groundedrag.agent import ask
from groundedrag.llm import FakeLLM


def fake_retrieve_hits(n=2):
    def _retrieve(query, top_k=None):
        return [
            {"rank": i + 1, "text": f"Fact #{i+1} about {query}.", "source": f"doc{i+1}.txt", "chunk_id": 0}
            for i in range(n)
        ]
    return _retrieve


def test_accepts_answer_when_well_grounded():
    llm = FakeLLM([
        "The policy allows a 30-day refund window [1].",           # answer
        json.dumps({"groundedness_score": 0.95, "unsupported_claims": [], "verdict": "grounded"}),  # verify
    ])
    result = ask("What is the refund window?", llm, retrieve_fn=fake_retrieve_hits())
    assert result.grounded is True
    assert result.groundedness_score == 0.95
    assert "refund" in result.answer


def test_retries_and_rewrites_when_not_grounded_then_succeeds():
    llm = FakeLLM([
        "Some vague unsupported claim.",                                                              # answer attempt 1
        json.dumps({"groundedness_score": 0.2, "unsupported_claims": ["vague claim"], "verdict": "not_grounded"}),  # verify 1
        "refund window rewritten query",                                                               # rewrite
        "The policy allows a 30-day refund window [1].",                                                # answer attempt 2
        json.dumps({"groundedness_score": 0.9, "unsupported_claims": [], "verdict": "grounded"}),      # verify 2
    ])
    result = ask("What is the refund window?", llm, retrieve_fn=fake_retrieve_hits(), max_retries=2)
    assert result.grounded is True
    assert result.groundedness_score == 0.9
    assert any("rewriting query" in t for t in result.trace)


def test_flags_low_confidence_after_exhausting_retries():
    low_score_verify = json.dumps(
        {"groundedness_score": 0.1, "unsupported_claims": ["x"], "verdict": "not_grounded"}
    )
    # answer, verify, rewrite, answer, verify, rewrite, answer, verify  (max_retries=1 -> 2 attempts total)
    llm = FakeLLM([
        "shaky answer", low_score_verify, "rewritten query", "shaky answer", low_score_verify,
    ])
    result = ask("Unanswerable question?", llm, retrieve_fn=fake_retrieve_hits(), max_retries=1)
    assert result.grounded is False
    assert "low-confidence" in result.answer


def test_no_retrieved_chunks_returns_honest_fallback():
    llm = FakeLLM(["unused"])
    result = ask("Anything?", llm, retrieve_fn=lambda query, top_k=None: [])
    assert result.grounded is False
    assert "don't have enough information" in result.answer


def test_unparseable_verifier_output_treated_as_ungrounded():
    llm = FakeLLM(["some answer", "not json at all"])
    result = ask("Q?", llm, retrieve_fn=fake_retrieve_hits(), max_retries=0)
    assert result.grounded is False
    assert result.groundedness_score == 0.0
