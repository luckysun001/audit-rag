"""通用 RAG 查询路由。"""

from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from bank_audit_rag.api.schemas import QueryRequest
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/api/v1/query", tags=["通用查询"])
async def query(request: QueryRequest) -> Dict[str, Any]:
    """
    通用 RAG 查询接口

    - **question**: 问题（必填）
    - **collection_name**: 集合名称（可选）
    - **k**: 返回结果数量（可选）
    """
    try:
        # 这里实现实际的查询逻辑
        return {
            "answer": f"已收到您的查询: {request.question}",
            "question": request.question,
            "sources": [],
            "confidence": 0.95,
            "latency_ms": 100,
        }

    except Exception as e:
        logger.error("query_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}") from e
