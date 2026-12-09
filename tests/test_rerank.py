"""重排序（lexical_rerank）与检索配置接线测试，零外部依赖。"""

import pytest
from langchain_core.documents import Document

import bank_audit_rag.core.hybrid_retrieval as hr
from bank_audit_rag import lexical_rerank
from bank_audit_rag.config.settings import Settings
from bank_audit_rag.core.rag_engine import RAGQueryEngine
from bank_audit_rag.core.vector_store import VectorStoreService


def _settings(**overrides) -> Settings:
    base = {
        "vector_store_type": "memory",
        "embedding_provider": "mock",
        "retrieval_top_k": 3,
    }
    base.update(overrides)
    return Settings(**base)


class TestLexicalRerank:
    def test_full_coverage_beats_partial(self):
        full = Document(page_content="贷款三查包括贷前调查、贷中审查、贷后检查")
        partial = Document(page_content="贷款业务办理流程")
        unrelated = Document(page_content="今天天气晴朗")
        assert lexical_rerank("贷款三查", full) > lexical_rerank("贷款三查", partial)
        assert lexical_rerank("贷款三查", partial) > lexical_rerank("贷款三查", unrelated)

    def test_phrase_hit_scores_higher_than_scattered(self):
        """查询词都出现但语序散乱时，原样出现的文档应更高。"""
        phrase = Document(page_content="关于贷款三查的规定")
        scattered = Document(page_content="三查之后贷款再检查")
        assert lexical_rerank("贷款三查", phrase) > lexical_rerank("贷款三查", scattered)

    def test_long_document_is_penalized(self):
        short = Document(page_content="贷款三查")
        long = Document(page_content="贷款三查" + "无关内容" * 500)
        assert lexical_rerank("贷款三查", short) > lexical_rerank("贷款三查", long)
        # 长度惩罚有上限，不应把命中充分的文档压到 0
        assert lexical_rerank("贷款三查", long) > 0.5

    def test_empty_inputs_score_zero(self):
        assert lexical_rerank("", Document(page_content="任意内容")) == 0.0
        assert lexical_rerank("贷款三查", Document(page_content="")) == 0.0

    def test_accepts_dict_and_str(self):
        assert lexical_rerank("贷款三查", {"content": "贷款三查"}) > 0
        assert lexical_rerank("贷款三查", "贷款三查") > 0

    def test_deterministic(self):
        doc = Document(page_content="银行审计合规检查")
        assert lexical_rerank("审计", doc) == lexical_rerank("审计", doc)


class TestRerankWiring:
    def test_enable_rerank_true_uses_lexical_rerank(self, monkeypatch):
        seen = {}

        def fake(**kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(hr, "hybrid_search", fake)
        VectorStoreService(_settings(enable_rerank=True)).hybrid_search("q", "c")
        assert seen["rerank_fn"] is hr.lexical_rerank

    def test_enable_rerank_false_passes_none(self, monkeypatch):
        seen = {}

        def fake(**kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(hr, "hybrid_search", fake)
        VectorStoreService(_settings(enable_rerank=False)).hybrid_search("q", "c")
        assert seen["rerank_fn"] is None

    def test_custom_rerank_fn_wins_over_default(self, monkeypatch):
        seen = {}

        def fake(**kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(hr, "hybrid_search", fake)

        def custom(query, doc):
            return 42.0

        VectorStoreService(_settings(enable_rerank=True)).hybrid_search("q", "c", rerank_fn=custom)
        assert seen["rerank_fn"] is custom

    def test_rerank_top_n_caps_default_top_k(self):
        vs = VectorStoreService(_settings(retrieval_top_k=5, rerank_top_n=2))
        vs.add_documents([Document(page_content=f"贷款三查 第{i}条") for i in range(5)], "cap")
        assert len(vs.hybrid_search("贷款三查", "cap")) == 2
        # 显式指定 top_k 时尊重调用方，不被 rerank_top_n 收窄
        assert len(vs.hybrid_search("贷款三查", "cap", top_k=5)) == 5

    def test_retrieval_score_threshold_drops_low_scores(self):
        vs = VectorStoreService(_settings(retrieval_top_k=5, retrieval_score_threshold=0.1))
        vs.add_documents(
            [
                Document(page_content="贷款三查包括贷前调查"),
                Document(page_content="今天天气很好"),
            ],
            "thr",
        )
        results = vs.hybrid_search("贷款三查", "thr", top_k=5)
        assert [d.page_content for d in results] == ["贷款三查包括贷前调查"]

    def test_degraded_embedding_skips_vector_branch(self, monkeypatch):
        """mock 向量是 hash 种子生成的，与语义无关，参与排序只会掺噪声。"""
        seen = {}

        def fake(**kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(hr, "hybrid_search", fake)
        vs = VectorStoreService(_settings(embedding_provider="mock"))
        assert vs._embedding.is_degraded is True
        vs.hybrid_search("贷款三查", "c")
        assert seen["embed_fn"] is None


class TestChromaClientReuse:
    def test_store_instance_is_cached_per_collection(self, monkeypatch):
        import langchain_community.vectorstores as lvs

        created = []

        class FakeChroma:
            def __init__(self, **kwargs):
                created.append(kwargs)

            def similarity_search_with_score(self, query, k=4):
                return []

        monkeypatch.setattr(lvs, "Chroma", FakeChroma)
        vs = VectorStoreService(_settings(vector_store_type="chroma"))

        vs.similarity_search("q", "c1")
        vs.similarity_search("q", "c1")
        assert len(created) == 1  # 同一集合复用同一个客户端

        vs.similarity_search("q", "c2")
        assert len(created) == 2

    def test_cached_store_receives_langchain_embedding_interface(self, monkeypatch):
        import langchain_community.vectorstores as lvs

        created = []

        class FakeChroma:
            def __init__(self, **kwargs):
                created.append(kwargs)

        monkeypatch.setattr(lvs, "Chroma", FakeChroma)
        VectorStoreService(_settings(vector_store_type="chroma"))._chroma_store("c")
        embedding = created[0]["embedding_function"]
        assert hasattr(embedding, "embed_documents")
        assert hasattr(embedding, "embed_query")


class TestEngineRetrieverType:
    def test_hybrid_type_uses_hybrid_search(self):
        seen = {}

        class FakeStore:
            def hybrid_search(self, **kwargs):
                seen.update(kwargs)
                return [Document(page_content="命中")]

            def similarity_search(self, **kwargs):  # pragma: no cover - 不应被调用
                raise AssertionError("retriever_type=hybrid 时不该走向量直检")

        eng = RAGQueryEngine(vector_store=FakeStore(), settings=_settings(retriever_type="hybrid"))
        result = eng.query("贷款三查")
        assert seen["query"] == "贷款三查"
        assert result.metadata["retriever_type"] == "hybrid"
        assert result.metadata["rerank_enabled"] is True
        assert result.metadata["source_count"] == 1

    def test_vector_type_uses_similarity_search(self):
        seen = {}

        class FakeStore:
            def similarity_search(self, **kwargs):
                seen.update(kwargs)
                return []

            def hybrid_search(self, **kwargs):  # pragma: no cover - 不应被调用
                raise AssertionError("retriever_type=vector 时不该走混合检索")

        eng = RAGQueryEngine(vector_store=FakeStore(), settings=_settings(retriever_type="vector"))
        result = eng.query("贷款三查")
        assert seen["query"] == "贷款三查"
        assert result.metadata["rerank_enabled"] is False

    def test_engine_rerank_fn_is_passed_through(self):
        seen = {}

        class FakeStore:
            def hybrid_search(self, **kwargs):
                seen.update(kwargs)
                return []

        def custom(query, doc):
            return 1.0

        eng = RAGQueryEngine(
            vector_store=FakeStore(),
            settings=_settings(retriever_type="hybrid"),
            rerank_fn=custom,
        )
        eng.query("贷款三查")
        assert seen["rerank_fn"] is custom


class TestSettingsWiring:
    """``.env.example`` 里早已声明、但代码从未读取的检索配置键。"""

    def test_retriever_type_default_is_hybrid(self, monkeypatch):
        monkeypatch.delenv("ATRAG_RETRIEVER_TYPE", raising=False)
        assert Settings().retriever_type == "hybrid"

    def test_retriever_type_from_env(self, monkeypatch):
        monkeypatch.setenv("ATRAG_RETRIEVER_TYPE", " Vector ")
        assert Settings().retriever_type == "vector"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("true", True), ("FALSE", False), ("1", True), ("0", False), ("on", True), ("off", False)],
    )
    def test_enable_rerank_from_env(self, monkeypatch, raw, expected):
        monkeypatch.setenv("ATRAG_RETRIEVER_ENABLE_RERANK", raw)
        assert Settings().enable_rerank is expected

    def test_enable_rerank_invalid_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("ATRAG_RETRIEVER_ENABLE_RERANK", "maybe")
        assert Settings().enable_rerank is True

    def test_rerank_top_n_from_env(self, monkeypatch):
        monkeypatch.setenv("ATRAG_RETRIEVER_RERANK_TOP_N", "4")
        assert Settings().rerank_top_n == 4

    def test_score_threshold_defaults_to_no_filter(self, monkeypatch):
        monkeypatch.delenv("ATRAG_RETRIEVER_SCORE_THRESHOLD", raising=False)
        assert Settings().retrieval_score_threshold == 0.0
