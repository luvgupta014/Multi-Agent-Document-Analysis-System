"""
Legacy entry point for the retrieval evaluation, kept as a thin wrapper (Task 5).

Usage:
    uv run python eval/run_eval.py --no-ragas

This runs `rag eval retrieval` with the current settings: a fresh temporary index of
eval/corpus.yaml, the evidence-labeled questions in eval/golden_qa.yaml, and results in
eval/results/<timestamp>_<commit>/. Prefer `uv run rag eval retrieval` directly.

Without --no-ragas it then tries the old Ragas step (faithfulness and answer relevancy on
10 questions). Ragas isn't a project dependency, so the step is normally skipped.
Task 18 replaces it with the agent evaluation.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import SecretStr

# ---------------------------------------------------------------------------
# Project root on sys.path so rag_system imports work
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag_system.cli import app
from rag_system.evaluation.golden import GoldenQuestion
from rag_system.settings import get_settings, secret_value


def run_ragas_eval(questions: list[GoldenQuestion], vector_store: Any) -> dict:
    """
    Run Ragas faithfulness + answer_relevancy for up to 10 answerable questions.

    Requires the ragas and datasets packages, which the project doesn't install.
    """
    try:
        from datasets import Dataset
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy, faithfulness
    except ImportError as e:
        logger.warning(f"Ragas/langchain not installed, skipping: {e}")
        return {"skipped": True, "reason": str(e)}

    api_key = secret_value(get_settings().llm.gemini_api_key)
    if not api_key or api_key == "your_gemini_api_key_here":
        return {"skipped": True, "reason": "GEMINI_API_KEY not set"}

    sample = [q for q in questions if q.answerable][:10]
    rows: dict[str, list[Any]] = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", google_api_key=api_key)

    for item in sample:
        results = vector_store.search(item.question, top_k=5)
        contexts = [r["content"] for r in results]

        # Generate a candidate answer using retrieved context
        context_text = "\n\n".join(contexts[:3])
        prompt = (
            f"Answer the question using only the context below.\n\n"
            f"Context:\n{context_text}\n\nQuestion: {item.question}\nAnswer:"
        )
        try:
            answer = llm.invoke(prompt).content
        except Exception as e:
            answer = f"[Error: {e}]"

        rows["question"].append(item.question)
        rows["answer"].append(answer)
        rows["contexts"].append(contexts)
        rows["ground_truth"].append(item.answer)

    dataset = Dataset.from_dict(rows)

    try:
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=LangchainLLMWrapper(llm),
            embeddings=LangchainEmbeddingsWrapper(
                GoogleGenerativeAIEmbeddings(
                    model="models/embedding-001",
                    api_key=SecretStr(api_key),
                )
            ),
        )
        return {
            "faithfulness": round(float(result["faithfulness"]), 4),
            "answer_relevancy": round(float(result["answer_relevancy"]), 4),
            "n_samples": len(sample),
        }
    except Exception as e:
        logger.error(f"Ragas evaluation failed: {e}")
        return {"skipped": True, "reason": str(e)}


def _ragas_step() -> dict:
    """Build a temporary index and run Ragas on it, if Ragas is installed."""
    try:
        import ragas  # noqa: F401
    except ImportError as e:
        return {"skipped": True, "reason": str(e)}

    from rag_system.evaluation.corpus import load_corpus
    from rag_system.evaluation.golden import load_golden_set
    from rag_system.evaluation.index import build_index

    settings = get_settings()
    questions = list(load_golden_set(settings.evaluation.golden_path).questions)
    corpus = load_corpus(settings.evaluation.corpus_path)
    with build_index(corpus, settings.embedding, settings.chunking) as index:
        return run_ragas_eval(questions, index.store)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the retrieval evaluation")
    parser.add_argument("--no-ragas", action="store_true", help="Skip the Ragas step")
    args = parser.parse_args(argv)

    exit_code = app(["eval", "retrieval"], standalone_mode=False) or 0
    if exit_code != 0 or args.no_ragas:
        return int(exit_code)

    ragas = _ragas_step()
    if ragas.get("skipped"):
        print(f"\nRagas skipped: {ragas.get('reason', 'unknown')}")
    else:
        print(f"\n=== Ragas (n={ragas['n_samples']}) ===")
        print(f"  Faithfulness:     {ragas['faithfulness']:.4f}")
        print(f"  Answer Relevancy: {ragas['answer_relevancy']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
