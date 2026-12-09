"""API 主链路测试：上传 → 入库 → 检索 → 回答。

这两个端点曾经是桩（``/query`` 回一句"已收到您的查询"、``/upload`` 只回声文件名），
而 ``app.state.rag_engine`` 与 ``core/credit_audit.py`` 里的入库链路早就写好了。
这些测试锁住"真的走链路"，防止再退化成回声。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from bank_audit_rag.core.vector_store import RAGResult  # noqa: E402


def _upload(client: TestClient, content: str, name: str = "制度.txt", **form: Any):
    return client.post(
        "/api/v1/documents/upload",
        files={"file": (name, content.encode("utf-8"), "text/plain")},
        data={"document_type": "监管制度", **form},
    )


def test_upload_then_query_retrieves_the_document(isolated_app):
    """上传后能在同一集合检索到——这是两个桩接通的核心断言。"""
    body = "贷款三查包括贷前调查、贷中审查、贷后检查三个环节。"

    with TestClient(isolated_app) as client:
        uploaded = _upload(client, body, collection_name="audit")
        assert uploaded.status_code == 200, uploaded.text
        upload_body = uploaded.json()
        assert upload_body["chunk_count"] >= 1
        assert upload_body["document_id"].startswith("doc_")

        resp = client.post(
            "/api/v1/query",
            json={"question": "贷前调查", "collection_name": "audit"},
        )

    assert resp.status_code == 200, resp.text
    queried = resp.json()
    assert queried["question"] == "贷前调查"
    assert queried["collection"] == "audit"
    assert queried["source_count"] >= 1, "上传的文档没有被检索到，说明入库链路没接通"
    assert queried["sources"], "sources 为空，说明 /query 仍在返回桩数据"
    assert "贷款三查" in queried["sources"][0]["content"]
    assert queried["sources"][0]["metadata"]["filename"] == "制度.txt"
    # 无 API Key 时必须显式标明降级，不能让客户端把 mock 文本当审计结论
    assert queried["mock_mode"] is True
    assert "[Mock 模式" in queried["answer"]
    assert "confidence" not in queried, "未计算的置信度不应出现在响应里"


def test_query_on_empty_collection_returns_no_sources(isolated_app):
    """空集合也要给出确定性回答，而不是 500 或编造来源。"""
    with TestClient(isolated_app) as client:
        resp = client.post("/api/v1/query", json={"question": "反洗钱报告期限"})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source_count"] == 0
    assert body["sources"] == []
    assert body["collection"] == "default"
    assert "暂无相关文档" in body["answer"]


def test_query_rejects_stream_true(isolated_app):
    """stream 是契而非开关：没实现就必须明确拒绝，不能静默返回整段文本。"""
    with TestClient(isolated_app) as client:
        resp = client.post("/api/v1/query", json={"question": "x", "stream": True})

    assert resp.status_code == 400
    assert "流式" in resp.json()["detail"]


def test_query_calls_the_injected_engine(isolated_app):
    """断言路由用的是 app.state 里的引擎实例，而不是每次新建。"""

    class RecordingEngine:
        def __init__(self) -> None:
            self.calls: List[Dict[str, Any]] = []
            self.is_mock_mode = False

        def query(
            self,
            question: str,
            collection_name: str = "default",
            custom_prompt: Optional[Any] = None,
            prompt_variables: Optional[Dict[str, Any]] = None,
            top_k: Optional[int] = None,
        ) -> RAGResult:
            self.calls.append({"question": question, "collection": collection_name, "top_k": top_k})
            return RAGResult(
                question=question,
                answer="来自注入引擎",
                sources=[],
                metadata={"collection_name": collection_name, "source_count": 0},
                latency_ms=2.5,
            )

    engine = RecordingEngine()

    with TestClient(isolated_app) as client:
        isolated_app.state.rag_engine = engine
        resp = client.post(
            "/api/v1/query",
            json={"question": "授信额度", "collection_name": "credit", "k": 3},
        )

    assert resp.status_code == 200, resp.text
    assert resp.json()["answer"] == "来自注入引擎"
    assert engine.calls == [{"question": "授信额度", "collection": "credit", "top_k": 3}]


def test_upload_rejects_unsupported_suffix(isolated_app):
    with TestClient(isolated_app) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("报表.xlsx", b"binary", "application/vnd.ms-excel")},
        )
        upload_dir = Path(isolated_app.state.settings.upload_dir)

    assert resp.status_code == 400
    assert "不支持的文件类型" in resp.json()["detail"]
    # 被拒的上传不应在磁盘留下空目录
    assert not upload_dir.exists() or not any(upload_dir.iterdir())


def test_upload_rejects_empty_file(isolated_app):
    with TestClient(isolated_app) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("空.txt", b"", "text/plain")},
        )

    assert resp.status_code == 400
    assert "为空" in resp.json()["detail"]


def test_upload_rejects_oversize_file(tmp_path):
    """超限在写盘过程中就要中断，而不是先把整个文件读进内存再判断。"""
    from bank_audit_rag.api import create_app
    from bank_audit_rag.config.settings import Settings

    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        vector_store_type="memory",
        upload_dir=str(tmp_path / "uploads"),
        max_file_size_mb=1,
    )

    with TestClient(create_app(settings)) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("大文件.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
        )

    assert resp.status_code == 413
    assert "超过大小限制" in resp.json()["detail"]


def test_upload_sanitizes_filename(isolated_app, tmp_path):
    """客户端给的文件名不能决定落盘位置，否则 ../ 就能写到上传目录外。"""
    with TestClient(isolated_app) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("../../evil.txt", "内容".encode("utf-8"), "text/plain")},
        )

    assert resp.status_code == 200, resp.text
    assert resp.json()["filename"] == "evil.txt"

    upload_root = Path(isolated_app.state.settings.upload_dir)
    written = list(upload_root.rglob("evil.txt"))
    assert len(written) == 1
    assert upload_root in written[0].parents
    assert not (tmp_path / "evil.txt").exists()


def test_stats_reports_the_running_engine(isolated_app):
    """/stats 曾自己 new 一个引擎，报出的配置可能和实际服务无关。"""

    class StubEngine:
        def get_stats(self) -> Dict[str, Any]:
            return {"marker": "injected", "vector_store_type": "memory"}

    with TestClient(isolated_app) as client:
        original = isolated_app.state.rag_engine
        isolated_app.state.rag_engine = StubEngine()
        try:
            resp = client.get("/api/v1/stats")
        finally:
            isolated_app.state.rag_engine = original

    assert resp.status_code == 200
    assert resp.json() == {"marker": "injected", "vector_store_type": "memory"}
