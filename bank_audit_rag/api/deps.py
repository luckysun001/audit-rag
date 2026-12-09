"""API 依赖注入。

服务实例由 ``create_app`` 的 lifespan 挂在 ``app.state`` 上；这里通过
``Request`` 取回并标注类型，供各路由以 ``Depends(...)`` 使用。

（拆分前这些函数是 ``create_app`` 内部的闭包，直接捕获 ``app`` 变量；
改成走 ``request.app`` 后语义不变，但路由模块不再需要持有 app 引用。）
"""

from typing import cast

from fastapi import Request

from bank_audit_rag.core.audit_report import AuditReportService
from bank_audit_rag.core.compliance_audit import ComplianceAuditService
from bank_audit_rag.core.credit_audit import CreditAuditService
from bank_audit_rag.core.risk_management import RiskManagementService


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
