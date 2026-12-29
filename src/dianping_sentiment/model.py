"""模型加载与推理。

离线评估、训练抽查和在线服务共用 BERT 推理逻辑。
批内按原顺序动态补齐，服务层单独处理输入校验和待复核状态。
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput

from . import ID2LABEL, LABEL2ID
from .data import clean_text

# 短评单条推理的矩阵较小，过多线程的同步成本可能超过并行收益。
# 自动档优先降低单条延迟，吞吐优先的部署可显式指定 DS_NUM_THREADS。
_MAX_AUTO_THREADS = 4


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_num_threads(num_threads: int = 0) -> int:
    """把配置里的 torch 线程数解析成实际值；0 表示自动。"""
    if num_threads and num_threads > 0:
        return num_threads
    return max(1, min(_MAX_AUTO_THREADS, os.cpu_count() or 1))


def _require_local_dir(path: str | Path, what: str) -> str:
    """确认路径是个真实存在的目录，挡住 transformers 的静默联网下载。

    给 ``from_pretrained`` 传一个不存在的路径它不报错，而是把这串字符当成
    HuggingFace 上的 repo id 去下载——下到全局缓存 ``~/.cache/huggingface``，
    不是当前目录。本地目录一改名或删掉，就会变成"没人让它下、它自己下了整仓 1.6G"。
    所以在调用前先卡一道。
    """
    if not Path(path).is_dir():
        raise FileNotFoundError(
            f"找不到{what}: {path}\n"
            f"预训练权重见 README「准备预训练模型」；"
            f"训练好的模型请确认目录存在（或用 --model-dir / DS_MODEL_DIR 指定）。"
        )
    return str(path)


def load_tokenizer(path: str | Path) -> BertTokenizer:
    return BertTokenizer.from_pretrained(_require_local_dir(path, "分词器目录"),
                                         local_files_only=True)


def validate_classifier_config(config: BertConfig, max_len: int) -> None:
    """拒绝标签数量/语义不匹配的权重，避免上线后将标签错误解释。"""
    if config.num_labels != len(ID2LABEL):
        raise ValueError(f"模型必须是二分类，当前 num_labels={config.num_labels}")
    if config.id2label != ID2LABEL or config.label2id != LABEL2ID:
        raise ValueError("模型标签映射必须是 0=负面、1=正面，且 label2id 与之对应；"
                         "请使用本项目训练产物，不要直接修改标签来适配其他权重")
    if config.problem_type not in (None, "single_label_classification"):
        raise ValueError("模型必须使用 single_label_classification（单标签二分类）")
    if not 2 <= max_len <= config.max_position_embeddings:
        raise ValueError(f"max_len 必须在 2 到 {config.max_position_embeddings} 之间")
    if getattr(config, "sentiment_pooling", "pooler") not in ("pooler", "mean"):
        raise ValueError("不支持的 sentiment_pooling，只允许 pooler 或 mean")


class SentimentBertClassifier(BertForSequenceClassification):
    """兼容原 BERT 分类器，额外支持冻结特征实验的掩码均值池化。"""

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None, **kwargs):
        if getattr(self.config, "sentiment_pooling", "pooler") == "pooler":
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                   token_type_ids=token_type_ids, labels=labels, **kwargs)
        kwargs.pop("return_dict", None)
        kwargs.pop("num_items_in_batch", None)
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids, return_dict=True, **kwargs)
        mask = (attention_mask.unsqueeze(-1) if attention_mask is not None
                else torch.ones_like(output.last_hidden_state[:, :, :1]))
        pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
        logits = self.classifier(self.dropout(pooled))
        loss = torch.nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits,
                                        hidden_states=output.hidden_states, attentions=output.attentions)


def load_for_training(base_model: str, num_labels: int, device: torch.device):
    """从预训练权重造一个待微调的模型（分类头随机初始化）。

    把 id2label/label2id 写进 config，训练产物保存后自带标签语义。
    """
    model = SentimentBertClassifier.from_pretrained(
        _require_local_dir(base_model, "预训练权重目录"),
        local_files_only=True, num_labels=num_labels,
        id2label=ID2LABEL, label2id=LABEL2ID,
        problem_type="single_label_classification",
    ).to(device)
    # 主训练路线始终全参数微调：包括 embedding、全部 encoder 层、pooler 和分类头。
    model.requires_grad_(True)
    return model


@dataclass(frozen=True)
class Prediction:
    """单条预测结果。"""

    label: str                  # "正面" / "负面"
    label_id: int
    confidence: float           # 被选中类别的概率
    probs: dict[str, float]     # 各类别概率：{"负面": .., "正面": ..}
    original_token_count: int | None = None
    max_tokens: int | None = None

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "label_id": self.label_id,
            "confidence": round(self.confidence, 6),
            "probs": {k: round(v, 6) for k, v in self.probs.items()},
            "original_token_count": self.original_token_count,
            "max_tokens": self.max_tokens,
            "truncated": (self.original_token_count is not None and self.max_tokens is not None
                          and self.original_token_count > self.max_tokens),
        }


@dataclass
class InferenceResult:
    """一次推理调用的结果。

    ``latency_ms`` 是整批的墙钟耗时（含分词）。批量场景下要看 ``per_item_ms``——
    那才是分摊后的单条成本，别把整批耗时当成"一条要多少毫秒"。
    """

    items: list[Prediction] = field(default_factory=list)
    latency_ms: float = 0.0
    batch_size: int = 0

    @property
    def per_item_ms(self) -> float:
        return self.latency_ms / self.batch_size if self.batch_size else 0.0


@torch.inference_mode()
def run_inference(model, tokenizer, texts: list[str], device: torch.device,
                  max_len: int = 128) -> InferenceResult:
    """对任意已加载的模型做一次批量推理。

    抽成独立函数是为了让"训练结束后拿内存里的模型抽查几句"也走这条路径
    （``train.py`` 就是这么用的），不用再维护一份只用于抽查的推理实现。
    """
    texts = [clean_text(t) for t in texts]
    if not texts:
        return InferenceResult(items=[], latency_ms=0.0, batch_size=0)

    t0 = time.perf_counter()

    # 先按完整文本分词，计数不含 padding。单句 BERT 的首尾分别是 [CLS] 和 [SEP]。
    tokens = tokenizer(texts, truncation=False, padding=False, verbose=False)
    lengths = [len(ids) for ids in tokens["input_ids"]]
    for i, length in enumerate(lengths):
        if length > max_len:
            for rows in tokens.values():
                row = rows[i]
                rows[i] = row[:max_len - 1] + row[-1:]
    encoded = tokenizer.pad(dict(tokens), padding=True, return_tensors="pt", verbose=False)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    probs = torch.softmax(model(**encoded).logits, dim=-1).cpu()

    elapsed_ms = (time.perf_counter() - t0) * 1000

    items = []
    for row, length in zip(probs, lengths, strict=True):
        label_id = int(torch.argmax(row))
        items.append(Prediction(
            label=ID2LABEL[label_id],
            label_id=label_id,
            confidence=float(row[label_id]),
            original_token_count=length,
            max_tokens=max_len,
            probs={ID2LABEL[i]: float(row[i]) for i in range(len(row))},
        ))

    return InferenceResult(items=items, latency_ms=elapsed_ms, batch_size=len(texts))


class SentimentPredictor:
    """加载一个微调好的模型，提供单条 / 批量推理。

    在线 CPU 服务可预加载权重，避免空闲后重新从挂载目录按页读取。
    离线任务默认沿用 Transformers 的加载策略。
    """

    def __init__(self, model_dir: str | Path, max_len: int = 128,
                 num_threads: int = 0, device: torch.device | None = None, *,
                 preload_weights: bool = False) -> None:
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(f"{self.model_dir} 下没有 config.json，不是有效的模型目录")

        model_config = BertConfig.from_pretrained(str(self.model_dir), local_files_only=True)
        validate_classifier_config(model_config, max_len)

        torch.set_num_threads(resolve_num_threads(num_threads))
        self.num_threads = torch.get_num_threads()
        self.device = device or get_device()
        self.max_len = max_len

        self.tokenizer = load_tokenizer(self.model_dir)
        self.model = SentimentBertClassifier.from_pretrained(
            str(self.model_dir), config=model_config, local_files_only=True,
            disable_mmap=True if preload_weights and self.device.type == "cpu" else None,
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, texts: list[str]) -> InferenceResult:
        """批量预测，返回顺序与传入的 texts 一致。"""
        return run_inference(self.model, self.tokenizer, texts, self.device, self.max_len)

    def predict_one(self, text: str) -> InferenceResult:
        """单条预测。返回 InferenceResult 是为了和批量共用一套响应结构。"""
        return self.predict([text])

    def warmup(self) -> float:
        """按实际单条短评的长度预热分词和前向计算。"""
        t0 = time.perf_counter()
        self.predict_one("这家店上菜很快，菜品新鲜，服务也很周到。")
        return (time.perf_counter() - t0) * 1000

    def info(self) -> dict:
        """启动时读取一次，权重指纹可区分同一目录下的不同版本。"""
        for filename in ("model.safetensors", "pytorch_model.bin"):
            weights = self.model_dir / filename
            if weights.is_file():
                break
        else:
            raise FileNotFoundError("找不到用于计算版本的模型权重")
        with weights.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256")
        return {
            "model_name": self.model_dir.name,
            "model_version": digest.hexdigest()[:12],
            "device": str(self.device),
            "max_len": self.max_len,
            "num_threads": self.num_threads,
        }
