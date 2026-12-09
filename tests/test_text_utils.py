"""文本清洗工具测试：锁死列表前缀剥离的边界。"""

from bank_audit_rag.utils.text import strip_list_prefix


def test_strip_numbered_prefix_keeps_year():
    """有序编号后紧跟年份时，年份不能被当成编号的一部分吃掉。"""
    assert strip_list_prefix("1. 2024 年营收异常") == "2024 年营收异常"
    assert strip_list_prefix("• 2025 年计划") == "2025 年计划"
    # str.lstrip("- •*12345. ") 会把这里错切成 "024 年营收异常"
    assert strip_list_prefix("2024 年营收异常") == "2024 年营收异常"


def test_strip_common_bullets():
    assert strip_list_prefix("- 标题") == "标题"
    assert strip_list_prefix("* 标题") == "标题"
    assert strip_list_prefix("• 标题") == "标题"
    assert strip_list_prefix("  2、复查结论") == "复查结论"
    assert strip_list_prefix("3) 客户投诉") == "客户投诉"


def test_strip_does_not_touch_plain_text():
    assert strip_list_prefix("  普通段落  ") == "普通段落"
    assert strip_list_prefix("") == ""
