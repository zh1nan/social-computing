# -*- coding: utf-8 -*-
import re

# 去短链接
RE_SHORT_URL = re.compile(r"http[s]?://t\.cn/[A-Za-z0-9]+")
RE_URL = re.compile(r"http[s]?://\S+")

# 去转发链条格式：例如 "转发理由://@xxx:..."
# 常见形式：//@用户名:  或  // @用户名:
RE_FORWARD_PREFIX = re.compile(r"(//\s*@[\w\-_\u4e00-\u9fff]+:)+")
RE_FORWARD_ONCE = re.compile(r"//\s*@[\w\-_\u4e00-\u9fff]+:")

# 去多余空白
RE_WHITESPACE = re.compile(r"\s+")

def clean_weibo_text(text: str) -> str:
    """
    目标：
    - 去掉短链接/普通链接
    - 去掉转发链条的格式信息，保留正文
    - 保留 #话题#、[超话] 这类高信息密度符号
    - 对正文中 @提及 不强行删除（避免丢语义），但会把转发格式剥掉
    """
    if text is None:
        return ""
    text = str(text)

    # 去链接
    text = RE_SHORT_URL.sub(" ", text)
    text = RE_URL.sub(" ", text)

    # 去转发链条格式（多次前缀）
    text = RE_FORWARD_PREFIX.sub(" ", text)
    text = RE_FORWARD_ONCE.sub(" ", text)

    # 常见“转发理由:”也会引入格式，可保留其后的内容；这里简单去掉标签本身
    text = text.replace("转发理由:", " ")

    # 压缩空白
    text = RE_WHITESPACE.sub(" ", text).strip()
    return text
