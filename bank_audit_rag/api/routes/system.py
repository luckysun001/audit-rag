"""系统级路由：健康检查与运行统计。"""

import datetime
from typing import Any, Dict

from fastapi import APIRouter

from bank_audit_rag.api.schemas import HealthResponse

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
async def get_stats() -> Dict[str, Any]:
    """系统统计信息

    对外暴露引擎当前配置，排障时用于确认是否处于 mock 模式。
    """
    from bank_audit_rag.core.rag_engine import RAGQueryEngine

    return RAGQueryEngine().get_stats()
