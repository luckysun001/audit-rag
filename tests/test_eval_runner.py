"""离线评估集与运行器测试，零外部依赖。"""

import json

from bank_audit_rag.eval import (
    DEFAULT_SAMPLES,
    EvalCase,
    EvalReport,
    load_samples,
    run_evaluation,
)


class TestEvalCase:
    def test_from_dict_fills_defaults(self):
        case = EvalCase.from_dict({"id": "x1", "question": "问题？"})
        assert case.id == "x1"
        assert case.question == "问题？"
        assert case.ground_truth == ""
        assert case.sources == []
        assert case.answer is None

    def test_from_dict_coerces_id_to_str(self):
        assert EvalCase.from_dict({"id": 42, "question": "q"}).id == "42"


class TestLoadSamples:
    def test_default_samples_are_nonempty_and_well_formed(self):
        samples = load_samples()
        assert samples
        assert all(isinstance(s, EvalCase) for s in samples)
        assert all(s.question and s.id for s in samples)

    def test_loads_list_from_json_file(self, tmp_path):
        path = tmp_path / "samples.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "id": "custom-1",
                        "question": "自定义问题？",
                        "ground_truth": "答案",
                        "sources": [{"content": "依据"}],
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        samples = load_samples(str(path))
        assert len(samples) == 1
        assert samples[0].id == "custom-1"
        assert samples[0].question == "自定义问题？"

    def test_loads_samples_key_from_dict_json(self, tmp_path):
        path = tmp_path / "samples.json"
        path.write_text(
            json.dumps({"samples": [{"id": "k", "question": "q"}]}, ensure_ascii=False),
            encoding="utf-8",
        )
        assert load_samples(str(path))[0].id == "k"


class TestRunEvaluation:
    def test_offline_evaluation_with_default_samples(self):
        report = run_evaluation(samples=DEFAULT_SAMPLES[:2])
        assert isinstance(report, EvalReport)
        assert report.case_count == 2
        assert len(report.per_case) == 2
        assert set(report.metrics) == {
            "answer_relevance",
            "faithfulness",
            "context_recall",
            "context_precision",
        }
        assert all(0.0 <= v <= 1.0 for v in report.metrics.values())

    def test_empty_samples_yield_zero_metrics(self):
        report = run_evaluation(samples=[])
        assert report.case_count == 0
        assert all(v == 0.0 for v in report.metrics.values())

    def test_query_fn_path_uses_injected_result(self):
        class FakeResult:
            answer = "贷前调查、贷中审查、贷后检查"
            context = "贷款三查指贷前调查、贷中审查和贷后检查"
            sources = [
                {
                    "content": "贷款三查指贷前调查、贷中审查和贷后检查",
                    "metadata": {"doc": "规范"},
                }
            ]

        calls = []

        def fake_query(question):
            calls.append(question)
            return FakeResult()

        case = EvalCase(
            id="e2e",
            question="贷前调查、贷中审查、贷后检查是什么？",
            ground_truth="贷前调查、贷中审查、贷后检查",
        )
        report = run_evaluation(samples=[case], query_fn=fake_query)

        assert calls == ["贷前调查、贷中审查、贷后检查是什么？"]
        assert report.case_count == 1
        assert report.per_case[0]["id"] == "e2e"
        assert report.metrics["faithfulness"] > 0
        assert report.metrics["context_recall"] > 0

    def test_report_serialization_roundtrip(self):
        report = run_evaluation(samples=DEFAULT_SAMPLES[:1])
        data = json.loads(report.to_json())
        assert data["case_count"] == 1
        assert "metrics" in data and "per_case" in data
