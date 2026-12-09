"""
FastAPI 应用入口 - 银行审计版
提供 RESTful API 接口

路由实现按业务域拆在 ``bank_audit_rag.api.routes`` 下，请求/响应模型在
``bank_audit_rag.api.schemas``，依赖注入在 ``bank_audit_rag.api.deps``。
本模块只负责装配：lifespan（初始化各服务）、CORS、请求日志中间件、
路由注册、异常处理器。
"""

import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from bank_audit_rag.api.routes import all_routers
from bank_audit_rag.api.schemas import (
    AMLComplianceRequest,
    AuditReportRequest,
    ContractComplianceRequest,
    CreditRiskRequest,
    HealthResponse,
    LoanReviewRequest,
    QueryRequest,
    RegulatoryComplianceRequest,
)
from bank_audit_rag.config.settings import Settings, get_settings
from bank_audit_rag.core.audit_report import AuditReportService
from bank_audit_rag.core.compliance_audit import ComplianceAuditService
from bank_audit_rag.core.credit_audit import CreditAuditService
from bank_audit_rag.core.risk_management import RiskManagementService
from bank_audit_rag.utils.logger import RequestLogger, get_logger, root_logger

logger = get_logger(__name__)
request_logger = RequestLogger(str(root_logger.name))

# 请求/响应模型原先定义在本模块，拆分后重新导出以保持历史导入路径可用
__all__ = [
    "AMLComplianceRequest",
    "AuditReportRequest",
    "ContractComplianceRequest",
    "CreditRiskRequest",
    "HealthResponse",
    "LoanReviewRequest",
    "QueryRequest",
    "RegulatoryComplianceRequest",
    "app",
    "create_app",
]


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """
    创建 FastAPI 应用实例

    Args:
        settings: 配置实例

    Returns:
        FastAPI 应用实例
    """
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """应用生命周期管理"""
        # 启动时初始化
        logger.info("starting_bank_audit_rag_service")

        # 配置随应用实例走，路由通过 deps.get_app_settings 取回
        app.state.settings = settings

        # 初始化核心服务
        app.state.document_processor = __import__("bank_audit_rag").DocumentProcessor(
            settings=settings
        )
        app.state.vector_store_service = __import__("bank_audit_rag").VectorStoreService(
            settings=settings
        )
        # 引擎必须复用上面这个向量库实例：内存后端把数据存在实例属性上，
        # 引擎内部再 new 一个就是两份互不可见的存储——上传写进 A、查询读 B，
        # 表现为"上传成功但永远检索不到"。chroma 后端下不会暴露，因此更容易漏掉。
        app.state.rag_engine = __import__("bank_audit_rag").RAGQueryEngine(
            vector_store=app.state.vector_store_service,
            settings=settings,
        )

        # 预热：分块器的 langchain_text_splitters 首次 import 实测约 20 秒。
        # 放在启动阶段付，否则第一个上传请求会卡这么久（日志看着像挂死）。
        warmup_started = time.perf_counter()
        app.state.document_processor.warmup()
        logger.info(
            "services_warmed_up",
            extra={"duration_ms": round((time.perf_counter() - warmup_started) * 1000, 2)},
        )

        # 初始化审计专用服务
        app.state.credit_audit_service = CreditAuditService(app.state.rag_engine)
        app.state.compliance_audit_service = ComplianceAuditService(app.state.rag_engine)
        app.state.risk_management_service = RiskManagementService(app.state.rag_engine)
        app.state.audit_report_service = AuditReportService(app.state.rag_engine)

        logger.info("bank_audit_rag_service_started")
        yield
        # 关闭时清理
        logger.info("shutting_down_bank_audit_rag_service")

    app = FastAPI(
        title="Bank Audit RAG Service",
        description="银行审计部智能检索问答系统 API",
        version="2.0.0",
        lifespan=lifespan,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
    )

    # CORS 配置
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 请求日志中间件
    @app.middleware("http")
    async def log_requests(request, call_next):
        start_time = time.time()
        request_id = str(uuid.uuid4())

        # 添加请求 ID 到响应头
        response = await call_next(request)
        duration = time.time() - start_time

        # 记录请求日志
        request_logger.log_request(
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration=duration,
            client_ip=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            request_id=request_id,
        )

        response.headers["X-Request-ID"] = request_id
        return response

    # 业务路由（各业务域见 api/routes/）
    for router in all_routers:
        app.include_router(router)

    # 错误处理器
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request, exc):
        logger.error(
            "http_exception",
            path=request.url.path,
            status_code=exc.status_code,
            detail=exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error": type(exc).__name__},
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request, exc):
        logger.error(
            "unhandled_exception",
            path=request.url.path,
            error=str(exc),
            exc_info=exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "服务器内部错误", "error": type(exc).__name__},
        )

    return app


# 创建应用实例
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        # 指向本模块的 app，而不是 api.main —— 后者只是转出口，
        # 早期版本在此处写 "api.main:app" 时，两者内容并不一致
        "bank_audit_rag.api:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=settings.api_reload,
        log_level="info" if settings.is_production else "debug",
    )
