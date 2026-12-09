"""API 依赖注入。

服务实例由 ``create_app`` 的 lifespan 挂在 ``app.state`` 上；这里通过
``Request`` 取回并标注类型，供各路由以 ``Depends(...)`` 使用。

（拆分前这些函数是 ``create_app`` 内部的闭包，直接捕获 ``app`` 变量；
改成走 ``request.app`` 后语义不变，但路由模块不再需要持有 app 引用。）
"""

from typing import cast

from fastapi import Request

from bank_audit_rag.config.settings import Settings
from bank_audit_rag.core.audit_report import AuditReportService
from bank_audit_rag.core.compliance_audit import ComplianceAuditService
from bank_audit_rag.core.credit_audit import CreditAuditService
from bank_audit_rag.core.document_processor import DocumentProcessor
from bank_audit_rag.core.rag_engine import RAGQueryEngine
from bank_audit_rag.core.risk_management import RiskManagementService
from bank_audit_rag.core.vector_store import VectorStoreService


def get_app_settings(request: Request) -> Settings:
    """取本应用实例的配置

    不用模块级 ``get_settings()`` 单例：``create_app(settings)`` 允许传入自定义配置，
    路由若绕过它读全局单例，测试里传的设置会被悄悄忽略（上传目录写错地方就是这样）。
    """
    return cast(Settings, request.app.state.settings)


def get_rag_engine(request: Request) -> RAGQueryEngine:
    """取 RAG 查询引擎

    必须复用 lifespan 里挂在 ``app.state`` 的那个实例：引擎持有 LLM 客户端与
    向量库连接，每次请求新建会重复建连接、绕开 mock 模式判定，
    ``/api/v1/stats`` 也因此可能报出与实际服务不一致的配置。
    """
    return cast(RAGQueryEngine, request.app.state.rag_engine)


def get_document_processor(request: Request) -> DocumentProcessor:
    """取文档处理器"""
    return cast(DocumentProcessor, request.app.state.document_processor)


def get_vector_store_service(request: Request) -> VectorStoreService:
    """取向量存储服务"""
    return cast(VectorStoreService, request.app.state.vector_store_service)


def get_credit_audit_service(request: Request) -> CreditAuditService:
    """取信贷审计服务"""
    return cast(CreditAuditService, request.app.state.credit_audit_service)


def get_compliance_audit_service(request: Request) -> ComplianceAuditService:
    """取合规审计服务"""
    return cast(ComplianceAuditService, request.app.state.compliance_audit_service)


def get_risk_management_service(request: Request) -> RiskManagementService:
    """取风险管理服务"""
    return cast(RiskManagementService, request.app.state.risk_management_service)


def get_audit_report_service(request: Request) -> AuditReportService:
    """取审计报告服务"""
    return cast(AuditReportService, request.app.state.audit_report_service)
