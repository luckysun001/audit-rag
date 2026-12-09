"""通用 RAG 查询路由。"""

import functools
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from starlette.concurrency import run_in_threadpool

from bank_audit_rag.api.deps import get_rag_engine
from bank_audit_rag.api.schemas import QueryRequest
from bank_audit_rag.core.rag_engine import RAGQueryEngine
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/api/v1/query", tags=["通用查询"])
async def query(
    request: QueryRequest,
    engine: RAGQueryEngine = Depends(get_rag_engine),
) -> Dict[str, Any]:
    """
    通用 RAG 查询接口

    走真实链路：向量检索 → 拼上下文 → LLM 生成（无 API Key 时降级为 mock 回答）。
    响应里的 ``mock_mode`` 标明本次结果是否来自降级模式，客户端不应把 mock
    回答当成审计结论。

    - **question**: 问题（必填）
    - **collection_name**: 集合名称（可选，默认 ``default``）
    - **k**: 返回的检索结果数量（可选，默认取 ``settings.retrieval_top_k``）

    ``stream`` / ``use_cache`` / ``chat_history`` 为预留字段，尚未实现；
    其中 ``stream`` 会显式返回 400——"整段返回"与"流式返回"是两种客户端契约，
    静默忽略会让调用方按错误的方式解析响应。
    """
    if request.stream:
        raise HTTPException(
            status_code=400,
            detail="暂不支持流式输出（stream=true），请改用 stream=false 获取完整响应",
        )

    collection = request.collection_name or "default"

    try:
        # 检索与生成都是同步阻塞 IO（向量库查询 + LLM 调用），
        # 直接 await 会占住事件循环，其余请求全部排队
        result = await run_in_threadpool(
            functools.partial(
                engine.query,
                request.question,
                collection_name=collection,
                top_k=request.k,
            )
        )
    except Exception as e:
        logger.error("query_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}") from e

    metadata = result.metadata or {}

    return {
        "question": result.question,
        "answer": result.answer,
        "sources": result.sources,
        "collection": metadata.get("collection_name", collection),
        "source_count": metadata.get("source_count", len(result.sources)),
        "mock_mode": bool(metadata.get("mock_mode", engine.is_mock_mode)),
        "latency_ms": result.latency_ms,
    }
