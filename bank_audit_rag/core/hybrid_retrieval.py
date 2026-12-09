"""混合检索：BM25 + 向量检索 + RRF 融合 + 重排序（零外部依赖）。

设计目标：
- 不改动既有 ``VectorStoreService.similarity_search``，作为新方法 ``hybrid_search`` 提供；
- BM25 用中英文字符级 token（中文不依赖分词器），向量端用注入的 embed 函数；
- 融合用 RRF（Reciprocal Rank Fusion），不需要归一化不同量纲的分数；
- rerank 为注入点，可接 CrossEncoder / LLM 打分；不注入时用内置的
  :func:`lexical_rerank`（无模型、确定可复现），保证零 Key 环境也有重排能力。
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


#: 词项覆盖率在前两项打分中的相对权重。覆盖率是主信号，短语与长度只做修正，
#: 因此两项修正项的最大贡献（0.5 + 0.2）仍小于一次覆盖率跃迁。
_PHRASE_BONUS = 0.5
_LENGTH_PENALTY = 0.2
#: 文档长度超过该 token 数才开始扣分，避免短文档因分母小而虚高。
_LENGTH_PIVOT = 200


def lexical_rerank(query: str, doc: Any) -> float:
    """词项级重排序打分（零依赖、确定性），可直接作为 ``hybrid_search`` 的 rerank_fn。

    RRF 只看排名、不看强度：查询词在文档里出现 1 次还是 20 次，对融合分的贡献相同，
    于是"沾到一点边的长文档"和"整段讲这件事的短文档"在融合后可能相邻。这里补两个
    排名看不到的信号：

    1. **覆盖率**：查询去重 token 中命中文档的比例（主信号，权重 1.0）；
    2. **短语命中**：查询整体作为子串出现则再加 0.5，区分"每个字都出现但语序散乱"
       与"原样出现"；
    3. **长度惩罚**：文档超过 200 token 后按对数扣分，最多扣 0.2，避免超长分块靠
       词海战术霸榜。

    Args:
        query: 查询文本。
        doc: 文档对象（LangChain Document / dict / 字符串）。

    Returns:
        ``[0, 1.5]`` 区间的分数，越大越相关。同分时由调用方的稳定排序保留 RRF 次序。
    """
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0

    content = _content_of(doc)
    doc_tokens = tokenize(content)
    if not doc_tokens:
        return 0.0

    doc_token_set = set(doc_tokens)
    matched = sum(1 for token in query_tokens if token in doc_token_set)
    score = matched / len(query_tokens)

    # 短语命中：忽略空白后做子串比对，中文没有词界，直接比原文更可靠
    compact_query = re.sub(r"\s+", "", str(query).lower())
    if compact_query and compact_query in re.sub(r"\s+", "", content.lower()):
        score += _PHRASE_BONUS

    if len(doc_tokens) > _LENGTH_PIVOT:
        score -= _LENGTH_PENALTY * min(1.0, math.log(len(doc_tokens) / _LENGTH_PIVOT, 2) / 4)
    return score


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
            不注入时可用内置的 :func:`lexical_rerank`（零依赖），也可接
            CrossEncoder / LLM 打分。

    Returns:
        ``(doc, score)`` 列表；未传 rerank_fn 时 score 为 RRF 融合分，传入时为
        rerank_fn 的原始分值。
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
