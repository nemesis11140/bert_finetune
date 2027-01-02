"""供评论校验和模型推理共用的文本清洗。"""
import re

_NEWLINES = re.compile(r"\\+[nr]|[\r\n\u0085\u2028\u2029]")


def clean_text(text: str) -> str:
    """删除真实换行和字面量换行转义，其他字符保持原样。"""
    return _NEWLINES.sub("", text)
