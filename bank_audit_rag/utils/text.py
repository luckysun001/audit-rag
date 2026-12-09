"""文本清洗工具。

集中处理从 LLM 输出中剥离 Markdown 列表前缀的逻辑。
"""

import re

# 只匹配一个列表标记：无序符号 -/•/* 或有序编号 1. / 2、/ 3)
# 注意不能用 str.lstrip("- •*12345. ")：lstrip 的参数是「字符集」，
# 会把 "2024 年营收异常" 的开头数字也吞掉，只剩 "年营收异常"。
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-•*]|\d+[.、)])\s*")


def strip_list_prefix(line: str) -> str:
    """去掉行首的列表标记与序号，保留正文开头的数字。"""
    return _LIST_PREFIX_RE.sub("", line).strip()
