"""混合检索：BM25 + 向量检索 + RRF 融合 + 可选重排序（零外部依赖）。

设计目标：
- 不改动既有 ``VectorStoreService.similarity_search``，作为新方法 ``hybrid_search`` 提供；
- BM25 用中英文字符级 token（中文不依赖分词器），向量端用注入的 embed 函数；
- 融合用 RRF（Reciprocal Rank Fusion），不需要归一化不同量纲的分数；
- rerank 为可选注入点，调用方可接 CrossEncoder / LLM 打分。
"""

import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# BM25 经验参数
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> List[str]:
    """中英文混合分词：英文单词 + 中文单字与相邻 bigram。"""
    if not text:
        return []
    text = str(text).lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    for segment in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(segment)  # 单字
        tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))  # bigram
    return tokens


def _content_of(doc: Any) -> str:
    """取文档文本，兼容 LangChain Document 与 dict。"""
    if hasattr(doc, "page_content"):
        return str(doc.page_content)
    if isinstance(doc, dict):
        return str(doc.get("content", ""))
    return str(doc)


class BM25Index:
    """轻量 BM25 索引（内存，零依赖）。"""

    def __init__(self, documents: Sequence[Any], k1: float = _K1, b: float = _B):
        self.k1 = k1
        self.b = b
        self.documents = list(documents)
        self._tokenized = [tokenize(_content_of(doc)) for doc in self.documents]
        self._lengths = [len(t) for t in self._tokenized]
        self.avgdl = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        self._df: Counter = Counter()
        for tokens in self._tokenized:
            self._df.update(set(tokens))

    def scores(self, query: str) -> List[float]:
        """返回每个文档与查询的 BM25 分数（与 documents 顺序一致）。"""
        n = len(self.documents)
        if n == 0:
            return []
        q_tokens = tokenize(query)
        scores = [0.0] * n
        for term in q_tokens:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tokens in enumerate(self._tokenized):
                tf = tokens.count(term)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self._lengths[i] / (self.avgdl or 1))
                scores[i] += idf * (tf * (self.k1 + 1)) / denom
        return scores


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def rrf_fuse(
    rankings: Sequence[Sequence[Any]],
    k: int = 60,
) -> List[Any]:
    """RRF 融合多个有序结果列表，返回按融合分降序的去重列表。

    RRF 分数 = Σ 1/(k + rank)，只依赖排名、不需归一化分数。
    """
    scores: Dict[int, float] = {}
    representatives: Dict[int, Any] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = id(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            representatives.setdefault(key, doc)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [representatives[key] for key in ordered]


def hybrid_search(
    query: str,
    documents: Sequence[Any],
    embed_fn: Optional[Callable[[str], List[float]]] = None,
    top_k: int = 5,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    rerank_fn: Optional[Callable[[str, Any], float]] = None,
) -> List[Tuple[Any, float]]:
    """对给定文档集合做混合检索。

    Args:
        query: 查询文本。
        documents: 候选文档（LangChain Document / dict / 字符串）。
        embed_fn: 向量嵌入函数；不传时仅用 BM25。
        top_k: 返回条数。
        bm25_weight / vector_weight: 两路排名在 RRF 中的权重（通过重复排名体现）。
        rerank_fn: 可选重排序函数 ``(query, doc) -> score``；传入后按它降序重排。

    Returns:
        ``(doc, score)`` 列表；未传 rerank_fn 时 score 为 RRF 融合分。
    """
    if not documents:
        return []

    # 1. BM25 排名
    bm25 = BM25Index(documents)
    bm25_scores = bm25.scores(query)
    bm25_ordered = [
        doc
        for _, doc in sorted(
            zip(bm25_scores, documents, strict=True), key=lambda pair: pair[0], reverse=True
        )
    ]

    rankings: List[List[Any]] = []
    bm25_repeats = max(1, int(round(bm25_weight)))
    rankings.extend([bm25_ordered] * bm25_repeats)

    # 2. 向量排名
    if embed_fn is not None:
        try:
            query_vec = embed_fn(query)
            vec_scores = [_cosine(query_vec, embed_fn(_content_of(doc))) for doc in documents]
            vec_ordered = [
                doc
                for _, doc in sorted(
                    zip(vec_scores, documents, strict=True), key=lambda pair: pair[0], reverse=True
                )
            ]
            vec_repeats = max(1, int(round(vector_weight)))
            rankings.extend([vec_ordered] * vec_repeats)
        except Exception:
            # 向量端失败时降级为纯 BM25，不影响可用性
            pass

    # 3. RRF 融合
    fused = rrf_fuse(rankings)

    # 4. 可选重排序：每个文档只打一次分，避免重复调用有副作用的 rerank_fn
    if rerank_fn is not None:
        try:
            scored = [(doc, rerank_fn(query, doc)) for doc in fused]
            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:top_k]
        except Exception:
            pass  # rerank 失败时降级为 RRF 结果

    # RRF 融合分（按排名计算）
    return [(doc, 1.0 / (60 + rank)) for rank, doc in enumerate(fused[:top_k], start=1)]
