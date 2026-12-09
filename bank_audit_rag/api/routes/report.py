"""审计报告路由。"""

from typing import Dict

from fastapi import APIRouter, Depends, HTTPException

from bank_audit_rag.api.deps import get_audit_report_service
from bank_audit_rag.api.schemas import AuditReportRequest
from bank_audit_rag.core.audit_report import AuditReport, AuditReportService
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/api/v1/report/generate",
    response_model=AuditReport,
    tags=["审计报告"],
    summary="生成审计报告",
    description="基于审计发现和相关文档，自动生成完整的审计报告",
)
async def generate_audit_report(
    request: AuditReportRequest,
    service: AuditReportService = Depends(get_audit_report_service),
) -> AuditReport:
    try:
        return service.generate_audit_report(
            project_name=request.project_name,
            audited_unit=request.audited_unit,
            audit_period=request.audit_period,
            audit_type=request.audit_type,
            findings_data=request.findings_data,
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.error("generate_audit_report_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"审计报告生成失败: {str(e)}") from e


@router.post(
    "/api/v1/report/export-markdown",
    tags=["审计报告"],
    summary="导出 Markdown 格式审计报告",
)
async def export_report_markdown(
    report: AuditReport,
    service: AuditReportService = Depends(get_audit_report_service),
) -> Dict[str, str]:
    try:
        markdown_content = service.export_report_markdown(report)
        return {
            "report_id": report.report_id,
            "markdown": markdown_content,
        }
    except Exception as e:
        logger.error("export_report_markdown_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"导出 Markdown 失败: {str(e)}") from e
