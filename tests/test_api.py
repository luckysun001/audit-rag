"""API 层单元测试（FastAPI TestClient，mock 模式下运行）。

注意：bank_audit_rag.api 包在导入时即构建 app（api/__init__.py 的
create_app()），并通过 lifespan 注入 DocumentProcessor / 各审计服务。
无 API Key 时这些服务自动降级为 mock 模式，因此端到端测试无需任何外部依赖。
"""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from bank_audit_rag.api import app, create_app  # noqa: E402


def test_create_app_returns_app():
    a = create_app()
    assert a is not None
    assert a.title == "Bank Audit RAG Service"


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert "services" in body
    assert body["services"]["credit_audit_service"] is True


def test_loan_review_endpoint():
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/credit/loan-review",
            json={
                "loan_id": "L-2024-001",
                "customer_name": "测试客户",
                "loan_amount": 1_000_000,
                "loan_term": 12,
                "guarantee_type": "信用",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["loan_id"] == "L-2024-001"
    assert body["customer_name"] == "测试客户"


def test_query_endpoint_answers_without_api_key(isolated_app):
    """查询端点在无 Key 时也必须给出回答；链路细节见 test_api_pipeline.py。

    这里用 isolated_app（内存向量库）而不是模块级 app：后者是 chroma 后端，
    构造客户端会在工作区创建 data/chroma，测试不该留下这种副作用。
    """
    with TestClient(isolated_app) as client:
        resp = client.post(
            "/api/v1/query",
            json={"question": "信贷三查包括哪些环节？"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["question"] == "信贷三查包括哪些环节？"
    assert body["mock_mode"] is True


def test_report_generate_endpoint():
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/report/generate",
            json={
                "project_name": "专项审计X",
                "audited_unit": "某分行",
                "audit_period": "2024",
                "audit_type": "专项审计",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["project_name"] == "专项审计X"
    assert body["report_id"].startswith("RPT-")


def test_main_entrypoint_is_the_same_app():
    """Dockerfile / start.sh 的启动目标是 api.main:app，必须与测试的应用同一对象。

    历史缺陷：api/main.py 曾自行重建一个只有 /health 与 /stats 的精简应用，
    导致测试全绿而容器内业务路由全部 404。
    """
    from bank_audit_rag.api.main import app as entrypoint_app

    assert entrypoint_app is app


def test_entrypoint_exposes_business_routes():
    """锁死启动入口的路由集合，防止再次退化成只有健康检查的精简版。

    FastAPI 0.138 起 ``include_router`` 只生成 ``_IncludedRouter`` 占位符，
    真实路由要到构建中间件栈时才展开，因此不能遍历 ``app.routes`` 取
    ``.path``（占位符没有该属性）。改用 ``openapi()["paths"]`` 这一公共接口。
    """
    from bank_audit_rag.api.main import app as entrypoint_app

    paths = set(entrypoint_app.openapi()["paths"])
    expected = {
        "/health",
        "/api/v1/stats",
        "/api/v1/query",
        "/api/v1/documents/upload",
        "/api/v1/credit/loan-review",
        "/api/v1/credit/contract-compliance",
        "/api/v1/compliance/regulatory",
        "/api/v1/compliance/aml",
        "/api/v1/risk/credit-assessment",
        "/api/v1/report/generate",
        "/api/v1/report/export-markdown",
    }
    assert (
        paths == expected
    ), f"路由集合与预期不一致: 缺 {sorted(expected - paths)} 多 {sorted(paths - expected)}"


def test_stats_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/v1/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert "vector_store_type" in body
    assert "llm_provider" in body
