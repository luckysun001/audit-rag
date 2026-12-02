"""混合检索（BM25 + 向量 + RRF + rerank）测试，零外部依赖。"""

from bank_audit_rag import BM25Index, hybrid_search, rrf_fuse
from bank_audit_rag.core.vector_store import VectorStoreService


class TestBM25:
    def test_ranks_relevant_document_first(self):
        docs = ["贷款三查包括贷前调查", "今天天气晴朗", "贷后检查是三查之一"]
        index = BM25Index(docs)
        scores = index.scores("贷款三查")
        assert scores[0] > scores[1]
        assert scores[2] > scores[1]

    def test_empty_corpus(self):
        assert BM25Index([]).scores("anything") == []

    def test_unknown_query_returns_zeros(self):
        index = BM25Index(["信贷风险管理"])
        assert all(s == 0 for s in index.scores("zzz_not_exists"))


class TestRRF:
    def test_fuses_rankings_and_dedupes(self):
        a, b, c = "doc-a", "doc-b", "doc-c"
        result = rrf_fuse([[a, b], [b, c]])
        # b 出现在两路且排名靠前，应得分最高
        assert result[0] == b
        assert set(result) == {a, b, c}

    def test_empty_rankings(self):
        assert rrf_fuse([]) == []

    def test_custom_k(self):
        a, b = "a", "b"
        assert rrf_fuse([[a, b]], k=1) == [a, b]


class TestHybridSearch:
    def test_bm25_only(self):
        docs = ["贷款三查流程", "天气很好", "三查包括贷前调查"]
        results = hybrid_search("贷款三查", docs, embed_fn=None, top_k=2)
        assert len(results) == 2
        assert "三查" in results[0][0] or "贷款" in results[0][0]

    def test_vector_and_bm25_fusion(self):
        docs = ["大额风险暴露集中度", "反洗钱客户身份识别", "风险暴露监管指标"]

        # 用关键词命中作为极简向量（与 BM25 不同排序）
        def embed(text):
            return [float("风险" in text), float("暴露" in text), float("洗钱" in text)]

        results = hybrid_search("风险暴露", docs, embed_fn=embed, top_k=2)
        assert len(results) == 2
        contents = [doc for doc, _ in results]
        assert "反洗钱客户身份识别" not in contents

    def test_embed_failure_degrades_to_bm25(self):
        docs = ["贷款三查", "天气不错"]
        results = hybrid_search("三查", docs, embed_fn=lambda t: 1 / 0, top_k=2)
        assert len(results) == 2

    def test_rerank_reorders_results(self):
        docs = ["普通文档一", "普通文档二", "重点监管文档"]
        # rerank 把含"监管"的排最前
        results = hybrid_search(
            "查询", docs, embed_fn=None, top_k=3, rerank_fn=lambda q, d: float("监管" in d)
        )
        assert "监管" in results[0][0]
        assert results[0][1] == 1.0

    def test_rerank_failure_degrades(self):
        docs = ["文档一", "文档二"]
        results = hybrid_search("查询", docs, embed_fn=None, top_k=2, rerank_fn=lambda q, d: 1 / 0)
        assert len(results) == 2


class TestVectorStoreHybrid:
    def test_hybrid_search_on_memory_store(self):
        from langchain_core.documents import Document

        store = VectorStoreService()
        store.add_documents(
            [
                Document(page_content="贷款三查包括贷前调查、贷中审查、贷后检查"),
                Document(page_content="天气预报说今天有雨"),
            ],
            collection_name="hybrid-test",
        )
        results = store.hybrid_search("贷款三查", collection_name="hybrid-test", top_k=2)
        assert len(results) == 2
        assert "贷款三查" in results[0].page_content
