"""
向量存储模块
提供 Embedding 服务和向量存储管理
"""

import functools
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, cast

from bank_audit_rag.config.settings import Settings, get_settings
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RAGResult:
    """RAG 查询结果"""

    question: str
    answer: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    context: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


class EmbeddingService:
    """
    Embedding 服务
    支持多种 Embedding 提供商
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._model: Any = None
        self._embed_texts_cache: Dict[tuple, List[List[float]]] = {}
        # 每个实例独立缓存。把 lru_cache 直接装饰在实例方法上会让类级缓存
        # 持有 self，实例永远无法回收（ruff B019）。
        self.embed_text = functools.lru_cache(maxsize=4096)(self.embed_text)  # type: ignore[method-assign]
        self._initialize_model()

    @property
    def is_degraded(self) -> bool:
        """是否退化为 mock 向量（无真实模型）。

        mock 向量由 ``sha256`` 种子生成，与语义无关：两段意思完全不同的文本会得到
        近乎正交的方向，两段同义文本也不会靠近。把它当作检索信号参与排序等于往
        结果里掺随机噪声，因此混合检索在退化状态下应跳过向量路，只用 BM25。
        """
        return self._model is None

    def _initialize_model(self) -> None:
        """初始化 Embedding 模型"""
        provider = self.settings.embedding_provider.lower()

        try:
            if provider == "openai":
                from langchain_openai import OpenAIEmbeddings

                self._model = OpenAIEmbeddings(
                    model=self.settings.embedding_model,
                    openai_api_key=self.settings.embedding_api_key,  # type: ignore[call-arg]
                    openai_api_base=self.settings.embedding_base_url or None,  # type: ignore[call-arg]
                )
                logger.info(
                    "embedding_model_initialized",
                    extra={"provider": provider, "model": self.settings.embedding_model},
                )
            else:
                logger.warning(f"Unknown embedding provider: {provider}, using fallback")
                self._model = None
        except ImportError:
            logger.warning("langchain_openai not available, embedding service will use mock mode")
            self._model = None
        except Exception as e:
            logger.warning(f"Failed to initialize embedding model: {e}")
            self._model = None

    def embed_text(self, text: str) -> List[float]:
        """生成文本的 Embedding 向量（结果按文本缓存，避免重复计算/重复调用 API）"""
        if self._model is not None:
            try:
                return cast(List[float], self._model.embed_query(text))
            except Exception as e:
                logger.warning(f"Embedding failed, using mock: {e}")

        # Mock embedding (deterministic hash-based)
        return self._mock_embed(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量生成 Embedding（相同文本列表直接走缓存）"""
        cache_key = tuple(texts)
        if cache_key in self._embed_texts_cache:
            return self._embed_texts_cache[cache_key]

        if self._model is not None:
            try:
                result = self._model.embed_documents(texts)
            except Exception as e:
                logger.warning(f"Batch embedding failed, using mock: {e}")
                result = [self._mock_embed(text) for text in texts]
        else:
            result = [self._mock_embed(text) for text in texts]

        if len(self._embed_texts_cache) < 1024:
            self._embed_texts_cache[cache_key] = result
        return cast(List[List[float]], result)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """LangChain ``Embeddings`` 接口兼容方法。

        ``add_documents`` 走 Chroma 时把本服务当作 embedding_function 传入；
        缺这个方法会抛 ``AttributeError: 'EmbeddingService' object has no attribute
        'embed_documents'``，被降级分支吞掉后表现为"未配置 Key 时上传只进内存、
        重启即丢"——默认配置（chroma）下这条路径其实就是常走路径。
        """
        return self.embed_texts(texts)

    def embed_query(self, text: str) -> List[float]:
        """LangChain ``Embeddings`` 接口兼容方法（检索侧）。"""
        return self.embed_text(text)

    def _mock_embed(self, text: str) -> List[float]:
        """Mock embedding for fallback mode (deterministic 128-dim)."""
        import hashlib
        import math
        import random

        # sha256 只有 32 字节，不足以直接展开为 128 维，因此用它做种子，
        # 用确定性 PRNG 生成固定的 128 维向量后再归一化。
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        vector = [rng.uniform(-1.0, 1.0) for _ in range(128)]
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class VectorStoreService:
    """
    向量存储服务
    支持 ChromaDB 和内存存储
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._store: Any = None
        self._embedding = EmbeddingService(self.settings)
        #: 按 (持久化路径, 集合名) 复用的 Chroma 客户端。每次检索都新建 ``Chroma``
        #: 会重新打开持久化目录并重建集合元数据，长时间跑等于不停扫盘。
        self._chroma_stores: Dict[tuple, Any] = {}
        self._initialize_store()

    def _chroma_store(self, collection_name: str) -> Any:
        """取（并缓存）指定集合的 Chroma 实例。

        Raises:
            ImportError: 未安装 langchain-community / chromadb。
        """
        cache_key = (str(self.settings.vector_store_path), collection_name)
        store = self._chroma_stores.get(cache_key)
        if store is None:
            from langchain_community.vectorstores import Chroma

            store = Chroma(
                collection_name=collection_name,
                embedding_function=cast(Any, self._embedding._model or self._embedding),
                persist_directory=self.settings.vector_store_path,
            )
            self._chroma_stores[cache_key] = store
        return store

    def _initialize_store(self) -> None:
        """初始化向量存储"""
        store_type = self.settings.vector_store_type.lower()

        try:
            if store_type == "chroma":
                from langchain_community.vectorstores import (  # noqa: F401  (optional-dependency probe)
                    Chroma,
                )

                self._store_type = "chroma"
                logger.info(
                    "vector_store_initialized",
                    extra={"type": store_type, "path": self.settings.vector_store_path},
                )
            else:
                self._store_type = "memory"
                self._memory_store: Dict[str, List[Any]] = {}
                logger.info("vector_store_initialized", extra={"type": "memory"})
        except ImportError:
            self._store_type = "memory"
            self._memory_store = {}
            logger.warning("chromadb not available, using in-memory store")

    def add_documents(
        self,
        documents: List[Any],
        collection_name: str = "default",
    ) -> List[str]:
        """
        添加文档到向量存储

        Args:
            documents: LangChain Document 对象列表
            collection_name: 集合名称

        Returns:
            文档 ID 列表（每次调用唯一，重复上传不会覆盖已有文档）
        """
        # 用 uuid 前缀而非 ``doc_{i}``：Chroma 以 ID 为主键 upsert，固定下标会让
        # 第二次上传覆盖第一次的同名文档（每次都是 doc_0 起），表现为"上传成功但
        # 旧文档消失"。
        batch = uuid.uuid4().hex[:12]
        ids = [f"doc_{batch}_{i}" for i in range(len(documents))]

        if self._store_type == "chroma":
            try:
                store = self._chroma_store(collection_name)
                store.add_texts(
                    texts=[
                        doc.page_content if hasattr(doc, "page_content") else str(doc)
                        for doc in documents
                    ],
                    metadatas=[
                        doc.metadata if hasattr(doc, "metadata") else {} for doc in documents
                    ],
                    ids=ids,
                )
                logger.info(
                    "documents_added_to_chroma",
                    extra={"count": len(documents), "collection": collection_name},
                )
                return ids
            except Exception as e:
                logger.warning(f"Failed to add to Chroma, storing in memory: {e}")

        # 内存存储
        if not hasattr(self, "_memory_store"):
            self._memory_store = {}
        if collection_name not in self._memory_store:
            self._memory_store[collection_name] = []
        self._memory_store[collection_name].extend(documents)

        logger.info(
            "documents_added_to_memory",
            extra={"count": len(documents), "collection": collection_name},
        )
        return ids

    def similarity_search(
        self,
        query: str,
        collection_name: str = "default",
        top_k: Optional[int] = None,
    ) -> List[Any]:
        """
        相似度搜索

        Returns:
            匹配的 Document 列表
        """
        top_k = top_k or self.settings.retrieval_top_k

        if self._store_type == "chroma":
            try:
                store = self._chroma_store(collection_name)
                results = store.similarity_search_with_score(query, k=top_k)
                return [doc for doc, score in results]
            except Exception as e:
                logger.warning(f"Chroma search failed, using memory: {e}")

        # 内存搜索（简单文本匹配）
        docs = self._memory_store.get(collection_name, []) if hasattr(self, "_memory_store") else []
        query_lower = query.lower()
        scored = []
        for doc in docs:
            content = doc.page_content if hasattr(doc, "page_content") else str(doc)
            content_lower = content.lower()
            score = sum(1 for word in query_lower.split() if word in content_lower)
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored[:top_k]]

    def hybrid_search(
        self,
        query: str,
        collection_name: str = "default",
        top_k: Optional[int] = None,
        embed_fn: Optional[Any] = None,
        rerank_fn: Optional[Any] = None,
    ) -> List[Any]:
        """混合检索（BM25 + 向量 + RRF 融合 + 重排）。

        与 ``similarity_search`` 并行存在、互不影响。先从当前存储取回候选文档，
        再用 BM25/向量两路排序经 RRF 融合。向量端默认复用本服务的 EmbeddingService，
        也可通过 ``embed_fn`` 注入自定义嵌入函数；``rerank_fn(query, doc) -> float``
        可接入 CrossEncoder / LLM 打分，不注入时按 ``ATRAG_RETRIEVER_ENABLE_RERANK``
        决定是否使用内置的 :func:`lexical_rerank`。

        Args:
            query: 查询文本。
            collection_name: 集合名称。
            top_k: 返回条数；不传时用 ``retrieval_top_k``，并在启用重排时进一步
                收到 ``rerank_top_n``（显式传 top_k 则完全尊重调用方）。
            embed_fn: 自定义嵌入函数；不传且嵌入模型退化时跳过向量路。
            rerank_fn: 自定义重排函数；不传时按配置回落到内置词项重排。

        Returns:
            按融合分降序的 Document 列表（与 ``similarity_search`` 返回类型一致）。
        """
        from bank_audit_rag.core.hybrid_retrieval import hybrid_search, lexical_rerank

        explicit_top_k = top_k
        top_k = top_k or self.settings.retrieval_top_k

        # 取回候选集：内存存储直接取；Chroma 用较宽的 top_k 召回后重排
        if self._store_type == "chroma":
            try:
                store = self._chroma_store(collection_name)
                candidates = [
                    doc for doc, _ in store.similarity_search_with_score(query, k=top_k * 4)
                ]
            except Exception as e:
                logger.warning(f"Chroma hybrid candidate fetch failed, using memory: {e}")
                candidates = (
                    self._memory_store.get(collection_name, [])
                    if hasattr(self, "_memory_store")
                    else []
                )
        else:
            candidates = (
                self._memory_store.get(collection_name, [])
                if hasattr(self, "_memory_store")
                else []
            )

        # 退化嵌入（无模型，hash 向量）与语义无关，参与 RRF 只会掺噪声
        if embed_fn is None and not self._embedding.is_degraded:
            embed_fn = lambda text: self._embedding.embed_text(text)  # noqa: E731

        if rerank_fn is None and self.settings.enable_rerank:
            rerank_fn = lexical_rerank
            if explicit_top_k is None and self.settings.rerank_top_n > 0:
                top_k = min(top_k, self.settings.rerank_top_n)

        results = hybrid_search(
            query=query,
            documents=candidates,
            embed_fn=embed_fn,
            top_k=top_k,
            rerank_fn=rerank_fn,
        )
        # 阈值只在重排启用时生效：rerank 分是绝对量纲（0~1.5），可跨查询比较；
        # 未重排时拿到的是 RRF 融合分，只反映名次，不可当相似度卡阈值。
        threshold = self.settings.retrieval_score_threshold
        if rerank_fn is not None and threshold > 0:
            results = [(doc, score) for doc, score in results if score >= threshold]
        return [doc for doc, _ in results]

    def get_collection_stats(self, collection_name: str = "default") -> Dict[str, Any]:
        """获取集合统计信息"""
        if self._store_type == "memory" and hasattr(self, "_memory_store"):
            count = len(self._memory_store.get(collection_name, []))
        else:
            count = 0

        return {
            "collection_name": collection_name,
            "document_count": count,
            "store_type": self._store_type,
        }
