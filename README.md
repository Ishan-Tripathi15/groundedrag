# GroundedRAG

**Agentic RAG that checks its own work.**

Most RAG demos stop at *retrieve → generate*. That's also where most RAG
systems quietly start hallucinating — the model cites a source, but the
claim it makes isn't actually in that source. GroundedRAG adds a step most
tutorials skip: **the agent verifies its own answer against the retrieved
evidence before returning it**, and if it can't back up its claims, it
rewrites the search query and tries again — up to a configurable number of
times — rather than confidently shipping an ungrounded answer.

```
question
   │
   ▼
 retrieve (top-k chunks from vector store)
   │
   ▼
 generate answer with inline citations [1] [2] ...
   │
   ▼
 verify: LLM-as-judge scores groundedness of every cited claim
   │
   ├── score ≥ threshold ────────────► return answer + citations + score
   │
   └── score < threshold
          │
          ▼
     rewrite query based on unsupported claims
          │
          └──► retry (up to N times) ──► if still ungrounded, return an
                                          honestly-flagged low-confidence
                                          answer instead of a fabricated one
```

## Why this matters

Citation-faithfulness is one of the biggest gaps between "RAG demo" and
"RAG you can put in front of users." A system that can detect and correct
its own ungrounded answers — or admit it doesn't know — is materially more
trustworthy than one that always returns a confident paragraph. This repo
is a small, readable reference implementation of that pattern, built to be
forked and adapted rather than treated as a black box.

## Project structure

```
groundedrag/
├── groundedrag/
│   ├── config.py      # env-driven settings
│   ├── llm.py         # LLM interface (Anthropic + FakeLLM for tests)
│   ├── chunking.py     # paragraph-aware text chunker
│   ├── ingest.py       # load docs -> chunk -> embed -> Chroma
│   ├── retriever.py    # similarity search wrapper
│   ├── agent.py        # retrieve/generate/verify/retry loop (core logic)
│   └── eval.py          # runs a QA set, reports groundedness metrics
├── cli.py               # `ingest`, `ask`, `eval` commands
├── sample_docs/         # 3 short policy docs so the repo runs out of the box
├── eval/eval_set.jsonl  # sample QA set for the eval harness
├── tests/                # unit tests, no API key required (uses FakeLLM)
└── .github/workflows/ci.yml
```

## Quickstart

```bash
git clone https://github.com/<you>/groundedrag.git
cd groundedrag
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY

# 1. Index the sample docs (swap in your own folder of .txt/.md/.pdf files)
python cli.py ingest sample_docs

# 2. Ask a question
python cli.py ask "How many days do I have to request a refund?"

# 3. Run the eval harness
python cli.py eval eval/eval_set.jsonl
```

Example output from `ask`:

```
Answer (groundedness=0.95, grounded=True):

You have 30 days from the date of purchase to request a full refund on a
physical product, as long as it's in its original condition [1]. Digital
products have a shorter 14-day window and are only refundable if the
license key hasn't been activated [1].

Citations:
  [1] refund_policy.md (chunk 0)
```

## Running tests

The full test suite runs without an API key or network access, because the
agent logic is tested against `FakeLLM` — a scripted stand-in that lets you
assert on the retry/rewrite behavior deterministically:

```bash
pip install pytest
pytest tests/ -v
```

## Configuration

All settings are environment variables (see `.env.example`), including the
groundedness threshold and max retry count — tune these to trade off
latency/cost against strictness. Swap `EMBEDDING_MODEL` for any
sentence-transformers model, or point `llm.py` at a different provider by
implementing the two-method `BaseLLM` interface.

## Docker

```bash
docker build -t groundedrag .
docker run --env-file .env -v $(pwd)/.chroma:/app/.chroma groundedrag ask "your question"
```

## Roadmap / ideas for extension

- Swap the LLM-as-judge verifier for a lighter-weight NLI model for lower latency
- Add a web-search fallback tool when local documents don't cover the question
- Stream the answer while verification runs in the background, only surfacing it once grounded
- Add a small Streamlit UI for non-technical users

## License

MIT — see [LICENSE](LICENSE).
