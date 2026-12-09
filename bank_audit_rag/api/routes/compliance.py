"""合规审计路由。"""

from fastapi import APIRouter, Depends, HTTPException

from bank_audit_rag.api.deps import get_compliance_audit_service
from bank_audit_rag.api.schemas import AMLComplianceRequest, RegulatoryComplianceRequest
from bank_audit_rag.core.compliance_audit import (
    AMLComplianceResult,
    ComplianceAuditService,
    RegulatoryComplianceResult,
)
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/api/v1/compliance/regulatory",
    response_model=RegulatoryComplianceResult,
    tags=["合规审计"],
    summary="监管合规检查",
    description="基于监管政策库，对审计内容进行合规性匹配和评估",
)
async def regulatory_compliance_check(
    request: RegulatoryComplianceRequest,
    service: ComplianceAuditService = Depends(get_compliance_audit_service),
) -> RegulatoryComplianceResult:
    try:
        return service.check_regulatory_compliance(
            audit_content=request.audit_content,
            business_line=request.business_line,
            regulatory_type=request.regulatory_type,
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.error("regulatory_compliance_check_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"监管合规检查失败: {str(e)}") from e


@router.post(
    "/api/v1/compliance/aml",
    response_model=AMLComplianceResult,
    tags=["合规审计"],
    summary="反洗钱合规检查",
    description="对客户进行 KYC、交易监测、制裁筛查等反洗钱合规检查",
)
async def aml_compliance_check(
    request: AMLComplianceRequest,
    service: ComplianceAuditService = Depends(get_compliance_audit_service),
) -> AMLComplianceResult:
    try:
        return service.aml_compliance_check(
            customer_name=request.customer_name,
            customer_type=request.customer_type,
            risk_level=request.risk_level,
            check_period=request.check_period,
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.error("aml_compliance_check_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"反洗钱合规检查失败: {str(e)}") from e
