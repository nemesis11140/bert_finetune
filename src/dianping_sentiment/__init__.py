"""大众点评评论情感分析推理服务。"""

__version__ = "0.3.1"

ID2LABEL: dict[int, str] = {0: "负面", 1: "正面"}
LABEL2ID: dict[str, int] = {v: k for k, v in ID2LABEL.items()}
POSITIVE_ID = LABEL2ID["正面"]
NEGATIVE_ID = LABEL2ID["负面"]
