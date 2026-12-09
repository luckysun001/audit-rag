"""风险管理路由。"""

from fastapi import APIRouter, Depends, HTTPException

from bank_audit_rag.api.deps import get_risk_management_service
from bank_audit_rag.api.schemas import CreditRiskRequest
from bank_audit_rag.core.risk_management import CreditRiskAssessmentResult, RiskManagementService
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/api/v1/risk/credit-assessment",
    response_model=CreditRiskAssessmentResult,
    tags=["风险管理"],
    summary="信用风险评估",
    description="对客户的信用风险进行多维度综合评估",
)
async def credit_risk_assessment(
    request: CreditRiskRequest,
    service: RiskManagementService = Depends(get_risk_management_service),
) -> CreditRiskAssessmentResult:
    try:
        return service.assess_credit_risk(
            customer_name=request.customer_name,
            customer_type=request.customer_type,
            industry=request.industry,
            credit_limit=request.credit_limit,
            assessment_date=request.assessment_date,
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.error("credit_risk_assessment_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"信用风险评估失败: {str(e)}") from e
