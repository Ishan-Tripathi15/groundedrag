#!/usr/bin/env python
"""Command-line interface.

Usage:
    python cli.py ingest ./sample_docs
    python cli.py ask "What is the refund policy?"
    python cli.py eval eval/eval_set.jsonl
"""
from __future__ import annotations
import argparse
import json
import sys

from groundedrag.ingest import ingest_folder
from groundedrag.agent import ask
from groundedrag.llm import get_default_llm


def main() -> None:
    parser = argparse.ArgumentParser(prog="groundedrag")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a folder of documents")
    p_ingest.add_argument("folder")

    p_ask = sub.add_parser("ask", help="Ask a question against the indexed docs")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=None)

    p_eval = sub.add_parser("eval", help="Run the evaluation harness")
    p_eval.add_argument("eval_path", nargs="?", default="eval/eval_set.jsonl")

    args = parser.parse_args()

    if args.command == "ingest":
        n = ingest_folder(args.folder)
        print(f"Ingested {n} chunks from '{args.folder}'.")

    elif args.command == "ask":
        llm = get_default_llm()
        result = ask(args.question, llm, top_k=args.top_k)
        print(f"\nAnswer (groundedness={result.groundedness_score:.2f}, "
              f"grounded={result.grounded}):\n")
        print(result.answer)
        print("\nCitations:")
        for c in result.citations:
            print(f"  [{c['rank']}] {c['source']} (chunk {c['chunk_id']})")

    elif args.command == "eval":
        from groundedrag.eval import run_eval

        report = run_eval(args.eval_path)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
