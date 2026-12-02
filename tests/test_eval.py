"""RAG 评估模块测试（离线，零 API Key）。"""

import json

from bank_audit_rag.core.vector_store import RAGResult
from bank_audit_rag.eval import (
    EvalCase,
    EvalReport,
    answer_relevance,
    context_precision,
    context_recall,
    evaluate_sample,
    faithfulness,
    load_samples,
    recall_at_k,
    run_evaluation,
    tokenize,
)


class TestMetrics:
    def test_tokenize_chinese_and_english(self):
        tokens = tokenize("信贷风险管理 risk management")
        assert "信贷" in tokens
        assert "风险" in tokens
        assert "risk" in tokens
        assert "management" in tokens

    def test_answer_relevance(
        self,
    ):
        assert answer_relevance("信贷风险", "信贷风险很高") == 1.0
        assert answer_relevance("信贷风险", "今天天气很好") == 0.0

    def test_faithfulness(self):
        context = "贷款三查包括贷前调查、贷中审查和贷后检查。"
        assert faithfulness("贷前调查", context) == 1.0
        assert faithfulness("完全无关的内容", context) == 0.0

    def test_context_recall_and_alias(self):
        context = "反洗钱要求了解你的客户并核实身份。"
        assert context_recall("了解你的客户", context) == recall_at_k("了解你的客户", context)
        assert context_recall("了解你的客户", context) > 0.5

    def test_context_precision(self):
        sources = [
            {"content": "贷款三查是信贷管理要求", "metadata": {}},
            {"content": "今天股市上涨", "metadata": {}},
        ]
        score = context_precision("贷款三查", sources)
        assert 0 < score < 1

    def test_context_precision_empty(self):
        assert context_precision("anything", []) == 0.0

    def test_evaluate_sample(self):
        metrics = evaluate_sample(
            question="贷款三查",
            answer="贷前调查、贷中审查、贷后检查",
            context="贷款三查包括贷前调查、贷中审查和贷后检查",
            sources=[{"content": "贷款三查包括贷前调查"}],
            ground_truth="贷前调查、贷中审查、贷后检查",
        )
        for name in ("answer_relevance", "faithfulness", "context_recall", "context_precision"):
            assert 0 <= metrics[name] <= 1


class TestRunner:
    def test_default_samples(self):
        cases = load_samples()
        assert len(cases) >= 3
        assert all(isinstance(c, EvalCase) for c in cases)
        assert all(c.question and c.ground_truth for c in cases)

    def test_custom_samples_from_json(self, tmp_path):
        path = tmp_path / "samples.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "id": "x1",
                        "question": "什么是风险",
                        "ground_truth": "风险是不确定性",
                        "sources": [{"content": "风险是不确定性"}],
                    }
                ]
            ),
            encoding="utf-8",
        )
        cases = load_samples(str(path))
        assert len(cases) == 1
        assert cases[0].id == "x1"

    def test_run_evaluation_offline(self):
        report = run_evaluation()
        assert isinstance(report, EvalReport)
        assert report.case_count >= 3
        assert all(0 <= v <= 1 for v in report.metrics.values())
        assert len(report.per_case) == report.case_count

    def test_run_evaluation_with_query_fn(self):
        def fake_query(question):
            return RAGResult(
                question=question,
                answer="贷款三查包括贷前调查、贷中审查、贷后检查",
                sources=[{"content": "贷款三查包括贷前调查、贷中审查、贷后检查"}],
                context="贷款三查包括贷前调查、贷中审查、贷后检查",
                metadata={"mock_mode": True},
            )

        samples = [
            EvalCase(id="q1", question="贷款三查", ground_truth="贷前调查、贷中审查、贷后检查")
        ]
        report = run_evaluation(samples=samples, query_fn=fake_query)
        assert report.case_count == 1
        assert report.metrics["answer_relevance"] == 1.0

    def test_report_json(self):
        report = run_evaluation()
        data = json.loads(report.to_json())
        assert "metrics" in data and "per_case" in data
        assert data["case_count"] == report.case_count
