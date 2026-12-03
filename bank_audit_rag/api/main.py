"""
Bank Audit RAG API 启动入口

uvicorn / Dockerfile / start.sh 都以 ``bank_audit_rag.api.main:app`` 作为启动目标，
因此这里必须暴露**与测试完全相同的那个应用实例**。

历史问题：本模块曾自行 ``FastAPI(...)`` 重建了一个精简版应用（只有 /health 与
/api/v1/stats），导致容器里跑起来的 API 缺少审计、检索、报告等全部业务路由——
测试全绿，生产 404。现在统一转出 ``bank_audit_rag.api`` 中的 app，保证
"被测的应用" 与 "部署的应用" 是同一个对象。
"""

from bank_audit_rag.api import app, create_app

__all__ = ["app", "create_app"]
