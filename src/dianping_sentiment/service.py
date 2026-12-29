"""Flask 服务：REST API + 页面。

设计取舍：
- **页面不提供模型选择**。服务固定用配置指定的那一个模型（config.yaml 的
  ``serving.model_dir``，或环境变量 ``DS_MODEL_DIR``），模型版本由部署方控制。
- **模型在进程启动时加载一次并预热**，请求路径上没有磁盘 IO。
- 页面和 API 共用同一套推理，其他系统可以直接调 ``/api/predict``、``/api/predict_batch``。

请求校验（``_extract_*``）是纯函数、不碰 Flask，方便单测。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from . import ID2LABEL, NEGATIVE_ID, POSITIVE_ID, __version__
from .config import Config, load_config, resolve_model_dir
from .model import SentimentPredictor
from .review import REASONS, decision, precheck

APP_TITLE = "大众点评客户评价情感分析"

# 页面演示与训练、回归和选模用例分开维护。
SAMPLES = [
    "店面不大，现包的虾饺倒是鲜得很，下次还会来",
    "上菜真够快的，隔壁桌都吃完了我的汤还没来",
    "服务态度很差，问个菜名都嫌我烦",
    "中午点了一份牛肉面",
]

logger = logging.getLogger("dianping_sentiment")


# ==================== 请求校验 ====================

class ValidationError(ValueError):
    """请求参数不合法，路由层转成 400。"""


def _extract_single(payload: object, max_text_length: int = 4096) -> str:
    if not isinstance(payload, dict):
        raise ValidationError("请求体必须是 JSON 对象")
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("字段 text 不能为空")
    text = text.strip()
    if len(text) > max_text_length:
        raise ValidationError(f"单条文本最多 {max_text_length} 字符")
    return text


def _extract_batch(payload: object, max_batch_size: int, max_text_length: int = 4096) -> list[str]:
    """仅接收字符串数组，保留每一项的原始索引。"""
    if not isinstance(payload, dict):
        raise ValidationError("请求体必须是 JSON 对象")
    raw = payload.get("texts")

    if not isinstance(raw, list):
        raise ValidationError("字段 texts 必须是字符串数组")
    if any(not isinstance(x, str) for x in raw):
        raise ValidationError("texts 数组中的每一项必须是字符串")
    texts = [x.strip() for x in raw]
    if not any(texts):
        raise ValidationError("texts 里没有有效内容")
    if len(texts) > max_batch_size:
        raise ValidationError(f"一次最多分析 {max_batch_size} 条，当前 {len(texts)} 条")
    if any(len(text) > max_text_length for text in texts):
        raise ValidationError(f"单条文本最多 {max_text_length} 字符")
    return texts


# ==================== 响应构造 ====================

def _analyze(predictor, texts: list[str], *, single=False) -> dict:
    checks = [precheck(text) for text in texts]
    if single and checks[0] == "invalid":
        raise ValidationError(REASONS["invalid"])

    eligible = [t for t, status in zip(texts, checks) if status is None]
    result = predictor.predict(eligible) if eligible else None
    predictions = iter(result.items if result else [])
    items = [decision(status) if status else decision(prediction=next(predictions))
             for status in checks]
    latency = result.latency_ms if result else 0.0
    logger.info("分析 %d 条，模型推理 %d 条，耗时 %.1f ms", len(texts), len(eligible), latency)
    if single:
        return {"prediction": items[0], "latency_ms": round(latency, 2)}

    total = len(items)
    positive = sum(item["label_id"] == POSITIVE_ID for item in items)
    negative = sum(item["label_id"] == NEGATIVE_ID for item in items)
    review = sum(item["needs_review"] for item in items)
    invalid = sum(item["status"] == "invalid" for item in items)
    return {
        "items": [{"index": i, **item} for i, item in enumerate(items)],
        "summary": {
            "total": total, "positive": positive, "negative": negative,
            "needs_review": review, "invalid": invalid,
            "positive_ratio": round(positive / total, 4),
            "negative_ratio": round(negative / total, 4),
        },
        "latency_ms": round(latency, 2),
        "per_item_ms": round(latency / total, 2),
    }


def _setup_logging(level: str) -> None:
    """配置根 logger。服务进程只配一次，重复调用不会叠加 handler。"""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        root.addHandler(handler)
    root.setLevel(level.upper())


def create_app(config: Config | None = None, predictor: SentimentPredictor | None = None) -> Flask:
    """应用工厂。``predictor`` 可注入，测试里能塞假模型，不用真加载 400MB 权重。"""
    cfg = config or load_config()
    _setup_logging(cfg.serving.log_level)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.serving.max_content_length

    @app.context_processor
    def _template_limits():
        return {"max_batch_size": cfg.serving.max_batch_size,
                "max_text_length": cfg.serving.max_text_length}

    should_warmup = predictor is None and cfg.serving.warmup
    if predictor is None:
        model_dir = resolve_model_dir(cfg)
        logger.info("加载模型: %s", model_dir)
        predictor = SentimentPredictor(
            model_dir, max_len=cfg.model.max_len, num_threads=cfg.serving.num_threads,
            preload_weights=should_warmup,
        )

    info = predictor.info()
    if should_warmup:
        logger.info("预热完成，耗时 %.1f ms", predictor.warmup())
    app.extensions["predictor"] = predictor
    app.extensions["started_at"] = time.time()
    logger.info("服务就绪 | 模型=%s | 设备=%s | 线程=%s | max_len=%s",
                info["model_name"], info["device"], info["num_threads"], info["max_len"])

    # ---------- 请求日志 ----------

    @app.before_request
    def _start_timer() -> None:
        request._start = time.perf_counter()  # type: ignore[attr-defined]

    @app.after_request
    def _log_request(response):
        started = getattr(request, "_start", None)
        cost = (time.perf_counter() - started) * 1000 if started else -1
        logger.info("%s %s -> %s (%.1f ms)", request.method, request.path,
                    response.status_code, cost)
        return response

    # ---------- 错误处理 ----------

    @app.errorhandler(ValidationError)
    def _handle_validation_error(exc: ValidationError):
        return jsonify({"error": str(exc)}), 400

    @app.errorhandler(404)
    def _handle_404(_):
        if request.path.startswith("/api/"):
            return jsonify({"error": f"接口不存在: {request.path}"}), 404
        return render_template("index.html", app_title=APP_TITLE,
                               labels=list(ID2LABEL.values()), samples=SAMPLES), 404

    @app.errorhandler(413)
    def _handle_too_large(_):
        return jsonify({"error": f"请求体超过 {cfg.serving.max_content_length} 字节上限"}), 413

    @app.errorhandler(500)
    def _handle_500(exc):
        logger.exception("请求处理失败: %s", exc)
        return jsonify({"error": "服务内部错误，请查看服务日志"}), 500

    # ---------- 页面 ----------

    @app.get("/")
    def index():
        return render_template("index.html", app_title=APP_TITLE,
                               labels=list(ID2LABEL.values()), samples=SAMPLES)

    # ---------- API ----------

    @app.get("/api/health")
    def health():
        """存活探针：只证明进程还在，不碰模型。"""
        return jsonify({"status": "ok",
                        "uptime_seconds": round(time.time() - app.extensions["started_at"], 1)})

    @app.get("/api/meta")
    def meta():
        """当前生效的模型/运行环境，页面右上角展示的就是它。"""
        return jsonify({
            "app": APP_TITLE,
            "version": __version__,
            "model": Path(cfg.model.base_model).name,
            "model_version": info["model_version"],
            "task": "sentiment-classification",
            "device": info["device"],
            "labels": ID2LABEL,
            "max_tokens": info["max_len"],
            "max_batch_size": cfg.serving.max_batch_size,
            "max_text_length": cfg.serving.max_text_length,
        })

    @app.post("/api/predict")
    def predict_single():
        text = _extract_single(request.get_json(silent=True), cfg.serving.max_text_length)
        return jsonify({"text": text, **_analyze(predictor, [text], single=True)})

    @app.post("/api/predict_batch")
    def predict_batch():
        texts = _extract_batch(request.get_json(silent=True), cfg.serving.max_batch_size,
                               cfg.serving.max_text_length)
        return jsonify({"texts": texts, **_analyze(predictor, texts)})

    return app


def serve(cfg: Config) -> None:
    """按配置启动服务：默认 waitress，debug 时用 Flask 自带服务器（有自动重载）。"""
    app = create_app(config=cfg)
    host, port = cfg.serving.host, cfg.serving.port

    if cfg.serving.debug:
        app.run(host=host, port=port, debug=True, use_reloader=True)
        return

    # Flask 自带的开发服务器是单线程、无连接管理的，不适合对外提供服务。
    # waitress 是纯 Python WSGI，Windows 上也能跑（gunicorn 不支持 Windows）。
    from waitress import serve as waitress_serve

    waitress_serve(app, host=host, port=port, threads=cfg.serving.threads,
                   max_request_body_size=cfg.serving.max_content_length)
