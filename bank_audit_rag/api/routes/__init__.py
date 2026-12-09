"""路由模块汇总。

每个子模块导出一个 ``router``；``create_app`` 按下面的顺序装配。该顺序与
拆分前单文件版本的注册顺序一致——路径互不重叠，顺序本身不影响语义，
保持原样是为了便于和拆分前的实现逐条对照。
"""

from typing import List

from fastapi import APIRouter

from bank_audit_rag.api.routes import compliance, credit, documents, query, report, risk, system

all_routers: List[APIRouter] = [
    system.router,
    credit.router,
    compliance.router,
    risk.router,
    report.router,
    documents.router,
    query.router,
]

__all__ = ["all_routers"]
