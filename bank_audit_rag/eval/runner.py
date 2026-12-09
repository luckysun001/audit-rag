"""离线 RAG 评估集与运行器。

用内置或自定义样本（question / ground_truth / 可选 sources）跑评估：
- 纯检索评估：不需要 LLM，用样本自带 sources 计算 context_recall/precision；
- 端到端评估：注入 ``query_fn(question) -> RAGResult``（可接真实引擎或 mock 引擎）。

内置样本取自银行审计常见场景，仅含合成描述，不含真实业务数据。
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .metrics import evaluate_rag_result, evaluate_sample

DEFAULT_SAMPLES: List[Dict[str, Any]] = [
    {
        "id": "credit-001",
        "question": "贷款三查包括哪三个阶段？",
        "ground_truth": "贷前调查、贷中审查、贷后检查是贷款三查的三个阶段。",
        "sources": [
            {
                "content": "贷款三查指贷前调查、贷中审查和贷后检查，是信贷管理的基本要求。",
                "metadata": {"doc": "信贷管理规范"},
            }
        ],
    },
    {
        "id": "compliance-001",
        "question": "大额风险暴露集中度监管关注什么？",
        "ground_truth": "大额风险暴露集中度关注单一客户或集团客户的授信集中程度。",
        "sources": [
            {
                "content": "大额风险暴露监管要求银行控制对单一客户及集团客户的授信集中度。",
                "metadata": {"doc": "监管指标"},
            }
        ],
    },
    {
        "id": "aml-001",
        "question": "反洗钱客户身份识别的基本要求是什么？",
        "ground_truth": "反洗钱要求了解你的客户，持续识别并核实客户身份。",
        "sources": [
            {
                "content": "反洗钱客户身份识别要求了解你的客户并持续核实身份信息。",
                "metadata": {"doc": "反洗钱指引"},
            }
        ],
    },
]


@dataclass
class EvalCase:
    """单条评估样本"""

    id: str
    question: str
    ground_truth: str = ""
    sources: Sequence[Any] = field(default_factory=list)
    answer: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalCase":
        return cls(
            id=str(data.get("id", "")),
            question=data.get("question", ""),
            ground_truth=data.get("ground_truth", ""),
            sources=data.get("sources", []),
            answer=data.get("answer"),
        )


@dataclass
class EvalReport:
    """评估汇总报告"""

    metrics: Dict[str, float]
    case_count: int
    per_case: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metrics": self.metrics,
            "case_count": self.case_count,
            "per_case": self.per_case,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def load_samples(path: Optional[str] = None) -> List[EvalCase]:
    """从 JSON 文件加载样本；不传路径则用内置样本。

    JSON 格式为 ``[{"id":..., "question":..., "ground_truth":..., "sources":[...]}, ...]``。
    """
    if not path:
        return [EvalCase.from_dict(s) for s in DEFAULT_SAMPLES]
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("samples", [])
    return [EvalCase.from_dict(s) for s in data]


def run_evaluation(
    samples: Optional[Sequence[EvalCase]] = None,
    query_fn: Optional[Callable[[str], Any]] = None,
    sample_path: Optional[str] = None,
) -> EvalReport:
    """运行评估。

    Args:
        samples: 评估样本；不传则按 ``sample_path`` 加载或内置样本。
        query_fn: 可选，``question -> RAGResult`` 的查询函数。
                  传入则走端到端评估；不传则用样本自带的 answer/sources 做离线评估。
        sample_path: 自定义样本 JSON 路径。

    Returns:
        ``EvalReport``，含各指标均值与逐条明细。
    """
    # DEFAULT_SAMPLES 是公开导出的 dict 列表，允许直接作为 samples 传入，
    # 与 load_samples() 返回的 EvalCase 列表统一处理。
    raw_cases = list(samples) if samples is not None else load_samples(sample_path)
    cases = [EvalCase.from_dict(s) if isinstance(s, dict) else s for s in raw_cases]
    metric_names = ("answer_relevance", "faithfulness", "context_recall", "context_precision")
    totals = {name: 0.0 for name in metric_names}
    per_case: List[Dict[str, Any]] = []

    for case in cases:
        if query_fn is not None:
            result = query_fn(case.question)
            metrics = evaluate_rag_result(result, case.ground_truth)
        else:
            sources = case.sources
            context = "\n".join(
                str(s.get("content", "")) if isinstance(s, dict) else str(s) for s in sources
            )
            metrics = evaluate_sample(
                question=case.question,
                answer=case.answer or case.ground_truth,
                context=context,
                sources=sources,
                ground_truth=case.ground_truth,
            )
        for name in metric_names:
            totals[name] += metrics.get(name, 0.0)
        per_case.append({"id": case.id, "question": case.question, **metrics})

    count = len(cases)
    averaged = {name: round(total / count, 4) if count else 0.0 for name, total in totals.items()}
    return EvalReport(metrics=averaged, case_count=count, per_case=per_case)
