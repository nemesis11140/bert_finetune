"""加载推理配置，环境变量优先于 config.yaml。"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import get_type_hints

import yaml

from . import ID2LABEL

# 仓库根目录：src/dianping_sentiment/config.py → 上溯 3 层
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class ModelConfig:
    base_model: str
    num_labels: int
    max_len: int


@dataclass(frozen=True)
class ServingConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False
    threads: int = 8        # WSGI 工作线程数
    model_dir: str = ""     # 留空 = 取 models_dir 下最新
    models_dir: str = "models"
    num_threads: int = 0    # torch 线程数，0 = 自动
    warmup: bool = True
    max_batch_size: int = 64
    max_text_length: int = 4096
    max_content_length: int = 1048576  # JSON 请求体上限（字节）
    log_level: str = "INFO"


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    serving: ServingConfig


def _bool_env(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
        raise ValueError(f"布尔环境变量值不合法: {value!r}")
    return normalized in ("1", "true", "yes", "on")


def _apply_env(cfg: ServingConfig) -> ServingConfig:
    """环境变量 > config.yaml > 默认值。"""
    env = os.environ
    for key, attr, cast in (
        ("DS_HOST", "host", str),
        ("DS_PORT", "port", int),
        ("DS_DEBUG", "debug", _bool_env),
        ("DS_MODEL_DIR", "model_dir", str),
        ("DS_NUM_THREADS", "num_threads", int),
        ("DS_LOG_LEVEL", "log_level", lambda v: v.upper()),
    ):
        if key in env:
            # Compose 未指定模型时会传空字符串，应保留 YAML 中的显式模型。
            if key == "DS_MODEL_DIR" and not env[key].strip():
                continue
            cfg = replace(cfg, **{attr: cast(env[key])})
    return cfg


def load_config(path: str | Path | None = None) -> Config:
    """加载配置。path 为 None 时用仓库根目录的 config.yaml。"""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict) or "model" not in raw:
        raise ValueError(f"{path} 缺少必需的配置段: model")
    unknown = set(raw) - {"model", "serving", "data", "train", "run"}
    if unknown:
        raise ValueError(f"config.yaml 里有不认识的配置段: {sorted(unknown)}")

    serving_raw = raw.get("serving")
    if serving_raw is None:
        serving_raw = {}
    if not isinstance(serving_raw, dict) or not isinstance(raw["model"], dict):
        raise ValueError("model 和 serving 配置段必须为映射")
    # 兼容旧版挂载配置，只沿用其中的模型查找路径。
    legacy_run = raw.get("run")
    if isinstance(legacy_run, dict) and "models_dir" in legacy_run:
        serving_raw.setdefault("models_dir", legacy_run["models_dir"])

    unknown = set(serving_raw) - {f.name for f in fields(ServingConfig)}
    if unknown:
        raise ValueError(f"config.yaml 的 [serving] 里有不认识的配置项: {sorted(unknown)}")
    try:
        model = ModelConfig(**raw["model"])
    except TypeError as exc:
        raise ValueError(f"model 配置不完整或包含未知字段: {exc}") from None
    serving = _apply_env(ServingConfig(**serving_raw))

    for section, options in (("model", model), ("serving", serving)):
        expected = get_type_hints(type(options))
        for field in fields(options):
            value = getattr(options, field.name)
            if type(value) is not expected[field.name]:
                raise ValueError(f"config.yaml 的 [{section}.{field.name}] 类型不对: {value!r}")
    if model.num_labels != len(ID2LABEL):
        raise ValueError(f"[model.num_labels] 只支持 {len(ID2LABEL)}，当前 {model.num_labels}")
    for name in ("threads", "max_batch_size", "max_text_length", "max_content_length"):
        if getattr(serving, name) <= 0:
            raise ValueError(f"[serving.{name}] 必须大于 0")
    if not 2 <= model.max_len <= 512:
        raise ValueError("[model.max_len] 必须在 2 到 512 之间（BERT token 数）")
    if not 1 <= serving.port <= 65535 or serving.num_threads < 0:
        raise ValueError("serving.port 必须在 1 到 65535 之间，num_threads 必须非负")
    if serving.log_level.upper() not in logging.getLevelNamesMapping():
        raise ValueError(f"[serving.log_level] 不合法: {serving.log_level}")

    return Config(model=model, serving=serving)


def latest_model_dir(models_dir: str | Path) -> Path:
    """取模型根目录下最新的一个（时间戳目录名天然可排序）。

    只认含 config.json 的目录，models/ 下散落的日志/临时文件不会被误选。
    """
    models_root = Path(models_dir)
    candidates = sorted(p for p in models_root.glob("*")
                        if p.is_dir() and (p / "config.json").is_file())
    if not candidates:
        raise FileNotFoundError(
            f"{models_root} 下没有可用模型（需要含 config.json 的目录）。"
            "请用 DS_MODEL_DIR 指定模型目录。"
        )
    return candidates[-1]


def resolve_model_dir(cfg: Config, root: str | Path = PROJECT_ROOT) -> Path:
    """优先使用指定的版本，未指定时在模型根目录中查找最新版本。"""
    root = Path(root)
    if cfg.serving.model_dir:
        path = Path(cfg.serving.model_dir)
        return path if path.is_absolute() else root / path
    return latest_model_dir(root / cfg.serving.models_dir)
