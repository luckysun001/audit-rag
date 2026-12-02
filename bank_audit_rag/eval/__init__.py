"""RAG 评估模块：离线指标计算与评估集运行器。"""

from .metrics import (
    answer_relevance,
    context_precision,
    context_recall,
    evaluate_rag_result,
    evaluate_sample,
    faithfulness,
    recall_at_k,
    tokenize,
)
from .runner import DEFAULT_SAMPLES, EvalCase, EvalReport, load_samples, run_evaluation

__all__ = [
    "tokenize",
    "answer_relevance",
    "faithfulness",
    "context_recall",
    "recall_at_k",
    "context_precision",
    "evaluate_sample",
    "evaluate_rag_result",
    "EvalCase",
    "EvalReport",
    "DEFAULT_SAMPLES",
    "load_samples",
    "run_evaluation",
]
