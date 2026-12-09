"""API 请求/响应模型。

从 ``bank_audit_rag.api`` 拆出，供各路由模块共享；``bank_audit_rag.api``
仍重新导出这些名字，历史导入路径不受影响。
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """查询请求"""

    question: str = Field(..., description="问题")
    collection_name: Optional[str] = Field(None, description="集合名称，默认 default")
    k: Optional[int] = Field(None, description="返回结果数量，默认取 settings.retrieval_top_k")
    # 下面三个是预留字段：说明写清楚，避免客户端以为配置了就生效
    stream: bool = Field(False, description="流式输出（预留；传 true 会返回 400）")
    use_cache: bool = Field(True, description="使用缓存（预留；当前未实现，不影响结果）")
    chat_history: Optional[List[Dict[str, str]]] = Field(
        None, description="对话历史（预留；当前未使用）"
    )


class LoanReviewRequest(BaseModel):
    """贷款三查核查请求"""

    loan_id: str = Field(..., description="贷款编号")
    customer_name: str = Field(..., description="借款人名称")
    loan_amount: float = Field(..., description="贷款金额（元）")
    loan_term: int = Field(12, description="贷款期限（月）")
    guarantee_type: str = Field("信用", description="担保方式")
    collection_name: Optional[str] = Field(None, description="集合名称")


class ContractComplianceRequest(BaseModel):
    """合同合规检查请求"""

    contract_id: str = Field(..., description="合同编号")
    contract_type: str = Field(..., description="合同类型")
    loan_amount: float = Field(..., description="贷款金额")
    sign_date: str = Field(..., description="签订日期")
    collection_name: Optional[str] = Field(None, description="集合名称")


class RegulatoryComplianceRequest(BaseModel):
    """监管合规检查请求"""

    audit_content: str = Field(..., description="审计内容")
    business_line: str = Field(..., description="业务条线")
    regulatory_type: str = Field("all", description="监管类型")
    collection_name: Optional[str] = Field(None, description="集合名称")


class AMLComplianceRequest(BaseModel):
    """反洗钱合规检查请求"""

    customer_name: str = Field(..., description="客户名称")
    customer_type: str = Field(..., description="客户类型")
    risk_level: str = Field("未评级", description="风险等级")
    check_period: str = Field("近一年", description="检查期间")
    collection_name: Optional[str] = Field(None, description="集合名称")


class CreditRiskRequest(BaseModel):
    """信用风险评估请求"""

    customer_name: str = Field(..., description="客户名称")
    customer_type: str = Field(..., description="客户类型")
    industry: str = Field(..., description="所属行业")
    credit_limit: float = Field(..., description="授信额度（元）")
    assessment_date: Optional[str] = Field(None, description="评估日期")
    collection_name: Optional[str] = Field(None, description="集合名称")


class AuditReportRequest(BaseModel):
    """审计报告生成请求"""

    project_name: str = Field(..., description="审计项目名称")
    audited_unit: str = Field(..., description="被审计单位")
    audit_period: str = Field(..., description="审计期间")
    audit_type: str = Field("专项审计", description="审计类型")
    findings_data: Optional[List[Dict[str, Any]]] = Field(None, description="审计发现数据")
    collection_name: Optional[str] = Field(None, description="集合名称")


class HealthResponse(BaseModel):
    """健康检查响应"""

    status: str
    version: str
    timestamp: str
    services: Dict[str, bool]
