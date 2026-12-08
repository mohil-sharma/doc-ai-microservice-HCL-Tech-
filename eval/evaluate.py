import asyncio
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.llm_service import LLMService, _tokenize  # noqa: E402


def compute_keyword_recall(prediction: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    pred_lower = prediction.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in pred_lower)
    return hits / len(expected_keywords)


def compute_rouge1_f1(prediction: str, reference: str) -> float:
    pred_tokens = set(_tokenize(prediction, remove_stopwords=True))
    ref_tokens = set(_tokenize(reference, remove_stopwords=True))
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = len(pred_tokens & ref_tokens)
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


async def run_evaluation(dataset_path: Path) -> dict[str, Any]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    service = LLMService.from_env()

    sum_recalls: list[float] = []
    sum_rouge: list[float] = []
    sum_ratios: list[float] = []
    latencies: list[float] = []

    print(f"\n=== AI Document Service Evaluation (mode={service.mode}) ===\n")
    print("Summarization Benchmark:")
    for case in data["summarization_cases"]:
        res = await service.summarize_text(
            text=case["text"],
            max_length=case["max_length"],
            max_sentences=case["max_sentences"],
        )
        recall = compute_keyword_recall(res.summary, case["expected_keywords"])
        rouge = compute_rouge1_f1(res.summary, case["text"])
        sum_recalls.append(recall)
        sum_rouge.append(rouge)
        sum_ratios.append(res.compression_ratio)
        latencies.append(res.latency_ms)
        print(
            f"  [{case['id']}] keyword_recall={recall:.2f} | rouge1_f1={rouge:.2f} "
            f"| compression={res.compression_ratio:.2f} | latency={res.latency_ms:.2f}ms"
        )

    qa_passed = 0
    qa_total = len(data["qa_cases"])
    print("\nQ&A Grounding Benchmark:")
    for case in data["qa_cases"]:
        res = await service.answer_question(context=case["context"], question=case["question"])
        latencies.append(res.latency_ms)

        if case["should_answer"]:
            ans_lower = res.answer.lower()
            passed = all(term.lower() in ans_lower for term in case["expected_terms"]) and res.confidence >= 0.2
        else:
            passed = "insufficient information" in res.answer.lower() and res.confidence < 0.2

        if passed:
            qa_passed += 1

        print(
            f"  [{case['id']}] passed={passed} | confidence={res.confidence:.2f} "
            f"| latency={res.latency_ms:.2f}ms"
        )

    avg_recall = statistics.mean(sum_recalls)
    avg_rouge = statistics.mean(sum_rouge)
    avg_compression = statistics.mean(sum_ratios)
    qa_accuracy = qa_passed / max(qa_total, 1)
    avg_latency = statistics.mean(latencies)
    p95_latency = sorted(latencies)[max(int(len(latencies) * 0.95) - 1, 0)]

    metrics = {
        "mode": service.mode,
        "avg_keyword_recall": round(avg_recall, 3),
        "avg_rouge1_f1": round(avg_rouge, 3),
        "avg_compression_ratio": round(avg_compression, 3),
        "qa_accuracy": round(qa_accuracy, 3),
        "avg_latency_ms": round(avg_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
    }

    print("\nSummary Metrics:")
    for key, val in metrics.items():
        print(f"  {key}: {val}")

    if avg_recall < 0.65 or qa_accuracy < 1.0:
        print("\nEvaluation FAILED threshold checks.")
        sys.exit(1)

    print("\nEvaluation PASSED all quality thresholds.")
    return metrics


if __name__ == "__main__":
    asyncio.run(run_evaluation(Path(__file__).resolve().parent / "dataset.json"))
