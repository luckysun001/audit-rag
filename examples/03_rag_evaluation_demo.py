"""示例3：RAG 离线评估演示（无需 API Key）。

运行::

    python examples/03_rag_evaluation_demo.py

用内置银行审计样本评估基础 RAG 指标；也可用 --samples 传入自定义 JSON 样本。
"""

import argparse

from bank_audit_rag.eval import run_evaluation


def main():
    parser = argparse.ArgumentParser(description="RAG 离线评估（无需 API Key）")
    parser.add_argument("--samples", help="自定义样本 JSON 路径（可选）")
    args = parser.parse_args()

    report = run_evaluation(sample_path=args.samples)
    print("=== RAG 评估结果 ===")
    print(f"样本数: {report.case_count}")
    for name, value in report.metrics.items():
        print(f"  {name:20s}: {value:.4f}")
    print("\n=== 逐条明细 ===")
    for case in report.per_case:
        print(f"[{case['id']}] {case['question']}")
        for name in ("answer_relevance", "faithfulness", "context_recall", "context_precision"):
            print(f"    {name}: {case[name]:.4f}")
    print("\nJSON:")
    print(report.to_json())


if __name__ == "__main__":
    main()
