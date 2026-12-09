"""系统级路由：健康检查与运行统计。"""

import datetime
from typing import Any, Dict

from fastapi import APIRouter, Depends

from bank_audit_rag.api.deps import get_rag_engine
from bank_audit_rag.api.schemas import HealthResponse
from bank_audit_rag.core.rag_engine import RAGQueryEngine

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """健康检查端点"""
    services = {
        "vector_store": True,
        "embedding_service": True,
        "credit_audit_service": True,
        "compliance_audit_service": True,
        "risk_management_service": True,
        "audit_report_service": True,
    }

    return HealthResponse(
        status="healthy",
        version="2.0.0",
        timestamp=datetime.datetime.now().isoformat(),
        services=services,
    )


@router.get("/api/v1/stats", tags=["System"])
async def get_stats(engine: RAGQueryEngine = Depends(get_rag_engine)) -> Dict[str, Any]:
    """系统统计信息

    对外暴露引擎当前配置，排障时用于确认是否处于 mock 模式。

    复用 lifespan 注入的引擎实例：原实现每次调用都 ``RAGQueryEngine()`` 新建一个，
    既重复建向量库连接，也可能报出与服务实际运行状态不一致的配置。
    """
    return engine.get_stats()
