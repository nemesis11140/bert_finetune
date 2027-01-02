"""评论数据读取、文本清理与 Dataset 封装。"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import torch

from . import ID2LABEL


_NEWLINES = re.compile(r"\\+[nr]|[\r\n\u0085\u2028\u2029]")


def clean_text(text: str) -> str:
    """删除真实换行和字面量换行转义，其他字符保持原样。"""
    return _NEWLINES.sub("", text)


def validate_items(items: object, require_labels: bool = True) -> list[dict]:
    """训练/评估数据的共同约束；评估允许省略 gold 标签。"""
    if not isinstance(items, list) or not items:
        raise ValueError("数据必须是非空 JSON 数组")
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            raise ValueError(f"第 {index + 1} 条数据的 text 必须是非空字符串")
        label = item.get("label")
        if label is None and not require_labels:
            continue
        if type(label) is not int or label not in ID2LABEL:
            raise ValueError(f"第 {index + 1} 条数据的 label 只能是整数 0（负面）或 1（正面）")
    return items


def load_items(path: str | Path, require_labels: bool = True) -> list[dict]:
    """读取 id/review/star 或旧版 sentence/label CSV；兼容历史 JSON。"""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, strict=True)
            columns = reader.fieldnames or []
            text_column = "sentence" if "sentence" in columns else "review"
            label_column = "label" if text_column == "sentence" else "star"
            if text_column not in columns or (require_labels and label_column not in columns):
                raise ValueError(f"{path} 必须包含 sentence/label 或 review/star 列（无标签评估可省略标签）")
            items = []
            for record, row in enumerate(reader, start=2):
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"{path} 第 {record} 条 CSV 记录列数不一致")
                label = row.get(label_column)
                if label is not None and label.strip() not in ("0", "1"):
                    raise ValueError(f"{path} 第 {record} 条 CSV 记录的 label 只能是 0 或 1")
                item = {"text": clean_text(row[text_column])}
                if "id" in row:
                    item["id"] = row["id"]
                if "dataset" in row:
                    item["dataset"] = row["dataset"]
                elif "id" in row:
                    authored = re.match(r"^(authored_short_v\d+)-(train|dev|test)-", row["id"])
                    item["dataset"] = f"{authored[1]}_{authored[2]}" if authored else "origin_real_v1"
                if label is not None:
                    item["label"] = int(label.strip())
                items.append(item)
    else:
        with path.open(encoding="utf-8-sig") as f:
            items = validate_items(json.load(f), require_labels=require_labels)
        items = [{**item, "text": clean_text(item["text"])} for item in items]
    return validate_items(items, require_labels=require_labels)


def load_data(path: str | Path) -> tuple[list[str], list[int]]:
    """读取真实 CSV 或旧版 JSON，返回 (texts, labels)。"""
    items = load_items(path)
    return [item["text"] for item in items], [item["label"] for item in items]


class SentimentDataset(torch.utils.data.Dataset):
    """把文本 + 标签包装成 Trainer 能用的数据集，__getitem__ 时做 tokenize。

    单条 tokenize 后，由 DataCollatorWithPadding 在训练 batch 内动态补齐。
    推理在 model.py 里做动态 padding。
    """

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(self.texts[idx], truncation=True,
                                  max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "token_type_ids": encoding["token_type_ids"].flatten(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
