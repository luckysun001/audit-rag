"""信贷审计路由。"""

from fastapi import APIRouter, Depends, HTTPException

from bank_audit_rag.api.deps import get_credit_audit_service
from bank_audit_rag.api.schemas import ContractComplianceRequest, LoanReviewRequest
from bank_audit_rag.core.credit_audit import (
    ContractComplianceResult,
    CreditAuditService,
    LoanReviewResult,
)
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/api/v1/credit/loan-review",
    response_model=LoanReviewResult,
    tags=["信贷审计"],
    summary="贷款三查核查",
    description="对贷款的贷前调查、贷中审查、贷后检查情况进行全面核查评估",
)
async def loan_review_check(
    request: LoanReviewRequest,
    service: CreditAuditService = Depends(get_credit_audit_service),
) -> LoanReviewResult:
    try:
        return service.loan_three_review_check(
            loan_id=request.loan_id,
            customer_name=request.customer_name,
            loan_amount=request.loan_amount,
            loan_term=request.loan_term,
            guarantee_type=request.guarantee_type,
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.error("loan_review_check_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"贷款三查核查失败: {str(e)}") from e


@router.post(
    "/api/v1/credit/contract-compliance",
    response_model=ContractComplianceResult,
    tags=["信贷审计"],
    summary="信贷合同合规检查",
    description="对信贷合同的要素完整性、利率合规性、担保合规性等进行检查",
)
async def contract_compliance_check(
    request: ContractComplianceRequest,
    service: CreditAuditService = Depends(get_credit_audit_service),
) -> ContractComplianceResult:
    try:
        return service.contract_compliance_check(
            contract_id=request.contract_id,
            contract_type=request.contract_type,
            loan_amount=request.loan_amount,
            sign_date=request.sign_date,
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.error("contract_compliance_check_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"合同合规检查失败: {str(e)}") from e
