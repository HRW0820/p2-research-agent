"""工具出错时的统一出口：哪一层出的错，都变成同一种格式的消息递回给模型"""
import json


class ToolError(Exception):
    """工具自己发现干不了时抛的错：kind 说哪一类，hint 告诉模型下一步怎么办"""

    def __init__(self, kind: str, message: str, hint: str):
        super().__init__(message)
        self.kind, self.message, self.hint = kind, message, hint


def error_message(kind: str, message: str, hint: str) -> str:
    """一段 JSON 文本：出了哪一类错、错在哪、怎么改"""
    return json.dumps({"error": kind, "message": message, "hint": hint}, ensure_ascii=False)