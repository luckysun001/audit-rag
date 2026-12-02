"""RAG 评估指标（零外部依赖，可离线运行）。

设计目标：不调用任何 LLM/Embedding API 即可对 RAG 结果做基础质量评估，
方便在无 Key 的 CI / 开发环境中建立回归基线。指标为启发式近似（词重叠），
适用于快速回归检测；生产环境建议再用 RAGAS 等做 LLM 精评。

提供的指标：
- answer_relevance：回答与问题的相关性（词/字符 bigram 覆盖率）
- faithfulness：回答内容能否被检索上下文支撑（回答片段在上下文中的覆盖率）
- context_recall：标准答案关键信息是否出现在检索上下文中
- context_precision：检索来源中与问题相关的比例
"""

import re
from typing import Any, Dict, Sequence, Set

# 中英文停用词（极简集，够用于重叠度计算）
_STOPWORDS: Set[str] = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "有",
    "与",
    "及",
    "或",
    "为",
    "对",
    "中",
    "不",
    "这",
    "那",
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "of",
    "to",
    "in",
    "and",
    "or",
    "for",
    "on",
}


def tokenize(text: str) -> Set[str]:
    """把文本切成 token 集合：英文词 + 中文字符 bigram。

    中文不用分词器也能粗粒度衡量重叠；bigram 比单字更能反映语义相近。
    """
    if not text:
        return set()
    text = str(text).lower()
    tokens: Set[str] = set(re.findall(r"[a-z0-9]+", text))
    chinese = re.findall(r"[\u4e00-\u9fff]+", text)
    for segment in chinese:
        tokens.update(segment)  # 单字
        tokens.update(segment[i : i + 2] for i in range(len(segment) - 1))  # bigram
    return tokens - _STOPWORDS


def _coverage(reference: Set[str], candidate: Set[str]) -> float:
    """reference 中有多少比例被 candidate 覆盖"""
    if not reference:
        return 0.0
    return len(reference & candidate) / len(reference)


def answer_relevance(question: str, answer: str) -> float:
    """回答与问题的相关性：问题 token 在回答中的覆盖率。"""
    return round(_coverage(tokenize(question), tokenize(answer)), 4)


def faithfulness(answer: str, context: str) -> float:
    """忠实度：回答 token 在检索上下文中的覆盖率（越高越不像是编造）。"""
    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 0.0
    # 忽略 mock 前缀等提示性文字，聚焦实质内容
    return round(_coverage(answer_tokens, tokenize(context)), 4)


def context_recall(ground_truth: str, context: str) -> float:
    """上下文召回：标准答案 token 在检索上下文中的覆盖率。"""
    return round(_coverage(tokenize(ground_truth), tokenize(context)), 4)


def context_precision(question: str, sources: Sequence[Any]) -> float:
    """上下文精确度：检索来源中与问题有重叠的比例。

    ``sources`` 元素可为 ``dict``（含 content/metadata）或带 ``page_content`` 的对象。
    """
    if not sources:
        return 0.0
    q_tokens = tokenize(question)
    if not q_tokens:
        return 0.0
    relevant = 0
    for source in sources:
        content = ""
        if isinstance(source, dict):
            content = str(source.get("content", ""))
        elif hasattr(source, "page_content"):
            content = str(source.page_content)
        else:
            content = str(source)
        if _coverage(q_tokens, tokenize(content)) > 0:
            relevant += 1
    return round(relevant / len(sources), 4)


def recall_at_k(ground_truth: str, context: str) -> float:
    """recall@k 的简化形式（与 context_recall 等价，保留别名便于 RAG 惯用叫法）。"""
    return context_recall(ground_truth, context)


def evaluate_sample(
    question: str,
    answer: str,
    context: str = "",
    sources: Sequence[Any] = (),
    ground_truth: str = "",
) -> Dict[str, float]:
    """评估单条样本，返回各指标字典。"""
    return {
        "answer_relevance": answer_relevance(question, answer),
        "faithfulness": faithfulness(answer, context),
        "context_recall": context_recall(ground_truth, context) if ground_truth else 0.0,
        "context_precision": context_precision(question, sources),
    }


def evaluate_rag_result(
    result: Any,
    ground_truth: str = "",
) -> Dict[str, float]:
    """评估一个 ``RAGResult``（duck typing，兼容任何含同名字段的对象）。"""
    return evaluate_sample(
        question=getattr(result, "question", ""),
        answer=getattr(result, "answer", ""),
        context=getattr(result, "context", ""),
        sources=getattr(result, "sources", ()),
        ground_truth=ground_truth,
    )
