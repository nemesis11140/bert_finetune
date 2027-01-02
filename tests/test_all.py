"""冒烟测试（不依赖 pytest，直接运行: uv run python tests/test_all.py）。

覆盖推理服务配置、模型加载、HTTP 接口和部署辅助功能。
"""
import os
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dianping_sentiment import config as config_mod
from dianping_sentiment import service
from dianping_sentiment.config import Config, ModelConfig, ServingConfig
from dianping_sentiment.data import clean_text
from dianping_sentiment.model import InferenceResult, Prediction

CONFIG_PATH = os.path.join(ROOT, "config.yaml")


def test_clean_text_preserves_review_content():
    assert clean_text('好吃,而且"便宜"\\n会再来') == '好吃,而且"便宜"会再来'
    assert clean_text("服务\r\n差\\\\r再也不来") == "服务差再也不来"
    assert clean_text("好 吃\u2028👍") == "好 吃👍"


def _fake_config(serving_model_dir=""):
    return Config(
        model=ModelConfig(base_model="m", num_labels=2, max_len=128),
        serving=ServingConfig(model_dir=serving_model_dir),
    )


def test_inference_thread_budget():
    from unittest.mock import patch
    from dianping_sentiment.model import resolve_num_threads

    for cpus, expected in [(None, 1), (2, 2), (12, 4)]:
        with patch("os.cpu_count", return_value=cpus):
            assert resolve_num_threads(0) == expected
            assert resolve_num_threads(8) == 8


def test_service_preloads_and_warms_only_its_own_predictor():
    from dataclasses import replace
    from unittest.mock import patch

    cfg = _fake_config(serving_model_dir="fake")
    for enabled in (True, False):
        cfg = replace(cfg, serving=replace(cfg.serving, warmup=enabled))
        with patch.object(service, "SentimentPredictor") as constructor:
            predictor = constructor.return_value
            predictor.info.return_value = dict(model_name="test", device="cpu",
                                               num_threads=4, max_len=128)
            predictor.warmup.return_value = 12.3
            service.create_app(cfg)
            assert constructor.call_args.kwargs["preload_weights"] is enabled
            assert predictor.warmup.call_count == int(enabled)
            service.create_app(cfg, predictor)
            assert predictor.warmup.call_count == int(enabled)


def test_config_loads_and_env_overrides_win():
    cfg = config_mod.load_config(CONFIG_PATH)
    assert cfg.serving.port == 8000
    assert cfg.serving.max_batch_size == 64
    assert cfg.model.max_len == 384

    # 环境变量优先级最高（容器部署靠它切模型）
    os.environ["DS_PORT"] = "9001"
    os.environ["DS_MODEL_DIR"] = "models/whatever"
    os.environ["DS_LOG_LEVEL"] = "debug"
    try:
        override = config_mod.load_config(CONFIG_PATH)
        assert override.serving.port == 9001, override.serving
        assert override.serving.model_dir == "models/whatever"
        assert override.serving.log_level == "DEBUG", override.serving
    finally:
        for k in ("DS_PORT", "DS_MODEL_DIR", "DS_LOG_LEVEL"):
            os.environ.pop(k, None)


def test_config_tolerates_partial_serving_section():
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        minimal = "model: {base_model: m, num_labels: 2, max_len: 128}\n"
        path.write_text(minimal, encoding="utf-8")
        assert config_mod.load_config(path).serving == ServingConfig()

        # 已部署的旧配置只提供 run.models_dir 时，保留原模型查找路径。
        path.write_text(minimal + "data: {}\ntrain: {}\nrun: {models_dir: old_models}\n"
                        "serving: {port: 8123}\n", encoding="utf-8")
        cfg = config_mod.load_config(path)
        assert cfg.serving.port == 8123
        assert cfg.serving.models_dir == "old_models"
        assert cfg.serving.max_batch_size == 64
        assert not hasattr(cfg, "train") and not hasattr(cfg, "data")


def test_config_rejects_missing_section_and_typo():
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        for content, expected in (
            ("serving: {}", "缺少必需的配置段"),
            ("model: {base_model: m, num_labels: 2, max_len: 128}\nserving: {prot: 8000}", "不认识的配置项"),
        ):
            path.write_text(content, encoding="utf-8")
            try:
                config_mod.load_config(path)
            except ValueError as exc:
                assert expected in str(exc), exc
            else:
                raise AssertionError(f"应拒绝错误配置 {content}")


def test_resolve_model_dir_picks_latest_with_config_json():
    with tempfile.TemporaryDirectory() as tmp:
        models = os.path.join(tmp, "models")
        for name in ("20260101-000000", "20260202-000000"):
            os.makedirs(os.path.join(models, name))
            open(os.path.join(models, name, "config.json"), "w").close()
        # 混一个没有 config.json 的目录进来，不应该被选中
        os.makedirs(os.path.join(models, "logs"))

        picked = config_mod.resolve_model_dir(_fake_config(), root=tmp)
        assert picked.name == "20260202-000000", picked

        # 配置里写死了就优先用写死的（上线固定版本靠这个）
        explicit = config_mod.resolve_model_dir(
            _fake_config(serving_model_dir="models/20260101-000000"), root=tmp)
        assert explicit.name == "20260101-000000", explicit


def test_resolve_model_dir_raises_when_no_model():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "models"))
        try:
            config_mod.resolve_model_dir(_fake_config(), root=tmp)
        except FileNotFoundError as exc:
            assert "没有可用模型" in str(exc)
        else:
            raise AssertionError("模型目录为空时应该报错")


def test_cli_only_serves():
    import runpy
    from contextlib import redirect_stderr
    from io import StringIO
    from unittest.mock import patch

    cli = runpy.run_path(os.path.join(ROOT, "scripts", "cli.py"))["main"]
    argv = ["cli.py", "--config", CONFIG_PATH, "serve", "--host", "localhost", "--port", "8123"]
    with patch.dict(os.environ), patch.object(sys, "argv", argv), patch.object(service, "serve") as serve:
        cli()
        serve.assert_called_once()
        cfg = serve.call_args.args[0]
        assert (cfg.serving.host, cfg.serving.port) == ("localhost", 8123)
    for command in ("train", "finetune-irony", "evaluate"):
        with patch.object(sys, "argv", ["cli.py", command]), redirect_stderr(StringIO()):
            try:
                cli()
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError(f"应拒绝已移除的命令 {command}")


def test_extract_single_validation():
    assert service._extract_single({"text": " 好吃 "}) == "好吃"
    for bad in ({}, {"text": ""}, {"text": "   "}, {"text": 123}, None, "字符串"):
        try:
            service._extract_single(bad)
        except service.ValidationError:
            pass
        else:
            raise AssertionError(f"应当拒绝: {bad!r}")


def test_extract_batch_requires_array_and_preserves_indices():
    assert service._extract_batch({"texts": ["a", " b ", ""]}, 10) == ["a", "b", ""]

    for bad in ({}, {"texts": []}, {"texts": "好吃\n难吃"}, {"texts": "好吃"}, {"texts": 5}):
        try:
            service._extract_batch(bad, 10)
        except service.ValidationError:
            pass
        else:
            raise AssertionError(f"应当拒绝: {bad!r}")

    # 超过上限要拒绝，而不是静默截断
    try:
        service._extract_batch({"texts": ["a"] * 11}, 10)
    except service.ValidationError as exc:
        assert "最多" in str(exc)
    else:
        raise AssertionError("超出 max_batch_size 应当报错")


def test_response_shape_and_summary():
    items = [
        Prediction(label="正面", label_id=1, confidence=0.9, probs={"负面": 0.1, "正面": 0.9}),
        Prediction(label="负面", label_id=0, confidence=0.8, probs={"负面": 0.8, "正面": 0.2}),
    ]
    result = InferenceResult(items=items, latency_ms=40.0, batch_size=2)

    from unittest.mock import Mock
    predictor = Mock()
    predictor.predict.return_value = InferenceResult(items=items[:1], latency_ms=40, batch_size=1)
    single = service._analyze(predictor, ["好吃"], single=True)
    assert single["prediction"]["label"] == "正面"
    assert single["latency_ms"] == 40.0

    predictor.predict.return_value = result
    batch = service._analyze(predictor, ["好吃", "难吃"])
    assert batch["summary"] == {"total": 2, "positive": 1, "negative": 1,
                                "positive_ratio": 0.5, "negative_ratio": 0.5,
                                "invalid": 0, "needs_review": 0}
    assert batch["per_item_ms"] == 20.0
    assert [x["index"] for x in batch["items"]] == [0, 1]


def test_review_decisions():
    from unittest.mock import Mock
    from dianping_sentiment.review import precheck
    for t in ["今天去了这家店", "我昨天和朋友去了这家餐厅。", "点了一碗面，人均30元。",
              "你好", "这是一家火锅店", "今天是星期三", "这家店在二楼", "今天吃了火锅", "这家店几点开门？", "这家店上午九点营业"]:
        assert precheck(t) == "unclear", t
    for t in ["好", "差", "今天去了这家店，服务真差", "点了一份难吃的面", "吃了拉肚子",
              "这家店环境一般，不过菜是真好吃", "服务态度真是太好了，好到让我想投诉"]:
        assert precheck(t) is None, t
    fake = Mock()
    fake.info.return_value = dict(model_name="m", model_version="v", max_len=384,
                                  device="cpu", num_threads=1)
    client = service.create_app(config_mod.load_config(CONFIG_PATH), fake).test_client()
    for t in ["12345", "？！...", "😞", "https://example.com", "１２３", "  "]:
        assert client.post("/api/predict", json={"text": t}).status_code == 400
    r = client.post("/api/predict", json={"text": "今天去了这家店"}).get_json()["prediction"]
    assert r["needs_review"] and r["confidence"] is None and r["label_id"] is None
    fake.predict.assert_not_called()
    fake.predict.return_value = InferenceResult(items=[
        Prediction("正面", 1, .59, {"正面": .59, "负面": .41}),
        Prediction("负面", 0, .98, {"正面": .02, "负面": .98}),
    ], latency_ms=5, batch_size=2)
    texts = ["这家店在二楼", "", "还行吧", "123", "难吃", "hello"]
    r = client.post("/api/predict_batch", json={"texts": texts}).get_json()
    fake.predict.assert_called_once_with(["还行吧", "难吃"])
    assert [it["status"] for it in r["items"]] == [
        "unclear", "invalid", "low_confidence", "invalid", "classified", "unsupported"]
    assert r["items"][2]["needs_review"] and r["items"][2]["label_id"] is None
    assert r["items"][4]["index"] == 4 and r["items"][4]["label"] == "负面"
    assert r["summary"] == dict(total=6, positive=0, negative=1, needs_review=3,
                                invalid=2, positive_ratio=0, negative_ratio=.1667)


def test_http_routes_with_injected_fake_predictor():
    """用假模型跑一遍路由：不加载 400MB 权重，也能确认页面里没有模型选择控件。"""

    class FakePredictor:
        def info(self):
            return {"model_dir": "fake", "model_name": "fake", "device": "cpu",
                    "model_version": "123456abcdef", "max_len": 128, "num_threads": 1}

        def predict(self, texts):
            return InferenceResult(
                items=[Prediction(label="正面", label_id=1, confidence=0.9,
                                  probs={"负面": 0.1, "正面": 0.9}) for _ in texts],
                latency_ms=1.0, batch_size=len(texts))

        def predict_one(self, text):
            return self.predict([text])

        def warmup(self):
            return 0.0

    app = service.create_app(config=config_mod.load_config(CONFIG_PATH),
                             predictor=FakePredictor())
    c = app.test_client()
    assert {rule.rule for rule in app.url_map.iter_rules() if rule.rule.startswith("/api/")} == {
        "/api/health", "/api/meta", "/api/predict", "/api/predict_batch",
    }

    html = c.get("/").get_data(as_text=True)
    assert "大众点评客户评价情感分析" in html
    assert "select" not in html.lower(), "页面不应提供模型选择控件"

    assert c.get("/api/health").status_code == 200
    assert c.get("/api/meta").get_json() == {
        "app": service.APP_TITLE, "version": service.__version__,
        "model": "bert-base-chinese", "model_version": "123456abcdef",
        "task": "sentiment-classification", "device": "cpu",
        "labels": {"0": "负面", "1": "正面"},
        "max_tokens": 128, "max_batch_size": 64, "max_text_length": 4096,
    }
    assert c.get("/api/nope").status_code == 404
    assert c.get("/nope").status_code == 404, "非 API 的 404 也要能正常渲染页面"

    # 参数不合法一律 400，且带可读的 error
    for body in ({}, {"text": ""}):
        resp = c.post("/api/predict", json=body)
        assert resp.status_code == 400, resp
        assert resp.get_json()["error"]
    assert c.post("/api/predict_batch", json={"texts": ["x"] * 65}).status_code == 400

    ok = c.post("/api/predict", json={"text": "好吃"})
    assert ok.status_code == 200
    assert ok.get_json()["prediction"]["label"] == "正面"

    rejected = c.post("/api/predict_batch", json={"texts": "好吃\n难吃"})
    assert rejected.status_code == 400 and "数组" in rejected.get_json()["error"]
    batch = c.post("/api/predict_batch", json={"texts": ["好吃", "难吃"]})
    assert batch.status_code == 200
    assert batch.get_json()["summary"]["positive"] == 2
    assert batch.get_json()["texts"] == ["好吃", "难吃"]


# ---------- 服务日志 ----------

def test_container_log_encoding_on_upgrade_append_and_rotation():
    import codecs
    import subprocess
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "api.log"
        previous = Path(tmp) / "api.log.1"
        log.write_bytes("加载模型\n".encode())
        previous.write_bytes("旧记录\n".encode())
        output = "\x1b[32m服务就绪\x1b[0m\r\n0%\r100% █\n".encode()
        command = [
            sys.executable, os.path.join(ROOT, "scripts", "log_container.py"), str(log),
            sys.executable, "-c", f"import sys; sys.stdout.buffer.write({output!r})",
        ]
        for run in (1, 2):
            result = subprocess.run(command, check=True, capture_output=True)
            assert result.stdout == output
            raw = log.read_bytes()
            assert raw.startswith(codecs.BOM_UTF8) and raw.count(codecs.BOM_UTF8) == 1
            assert log.read_text(encoding="utf-8-sig") == "加载模型\n" + "服务就绪\n0%\n100% █\n" * run
        assert previous.read_bytes() == "旧记录\n".encode("utf-8-sig")

        with log.open("ab") as f:
            f.write(b"x" * (10 * 1024 * 1024))
        subprocess.run(command, check=True, capture_output=True)
        for path in (log, previous, Path(tmp) / "api.log.2"):
            raw = path.read_bytes()
            assert raw.startswith(codecs.BOM_UTF8) and raw.count(codecs.BOM_UTF8) == 1
        assert log.read_text(encoding="utf-8-sig") == "服务就绪\n0%\n100% █\n"


def test_windows_log_upgrade_preserves_file_permissions():
    if os.name != "nt":
        return
    import runpy
    import subprocess
    from pathlib import Path

    upgrade_log = runpy.run_path(os.path.join(ROOT, "scripts", "log_container.py"))["upgrade_log"]
    with tempfile.TemporaryDirectory() as tmp:
        # 模拟项目目录继承给读者的权限，以及日志文件自身额外设置的权限。
        def icacls(*args):
            subprocess.run(["icacls", *args], check=True, capture_output=True)

        icacls(tmp, "/grant", "*S-1-5-19:(OI)(CI)(R)")
        log = Path(tmp) / "api.log"
        log.write_bytes("加载模型\n".encode())
        icacls(log, "/grant", "*S-1-5-18:(R)")

        acl_file = Path(tmp) / "saved.acl"
        icacls(log, "/save", acl_file)
        original_acl = acl_file.read_bytes()
        upgrade_log(log)
        icacls(log, "/save", acl_file)
        assert acl_file.read_bytes() == original_acl, "日志编码迁移改变了 Windows 文件访问权限"


def test_loaders_refuse_missing_dir_instead_of_downloading():
    from dianping_sentiment.model import SentimentPredictor, load_tokenizer

    with tempfile.TemporaryDirectory() as tmp:
        missing = os.path.join(tmp, "missing")
        for loader in (load_tokenizer, SentimentPredictor):
            try:
                loader(missing)
            except FileNotFoundError:
                continue
            raise AssertionError(f"{loader.__name__} 应拒绝不存在的模型目录")


def _load_predictor_and_sentences():
    try:
        model_dir = config_mod.resolve_model_dir(config_mod.load_config(CONFIG_PATH))
    except FileNotFoundError:
        return None, None
    from dianping_sentiment.model import SentimentPredictor

    if not (model_dir / "config.json").is_file():
        return None, None
    sentences = ["好吃", "味道不错，服务周到", *service.SAMPLES, "上菜很慢" * 40]
    return SentimentPredictor(model_dir, max_len=128), sentences


def test_dynamic_padding_does_not_change_predictions():
    """提速的核心风险：动态 padding 是否会改变预测。

    用内置样例把"补齐到 max_len=128"和"动态 padding"两种方式跑一遍，
    标签必须完全一致，置信度允许浮点级误差。
    """
    predictor, sentences = _load_predictor_and_sentences()
    if predictor is None:
        print("    （跳过：未找到本地分类模型）")
        return

    import torch

    dynamic = predictor.predict(sentences)

    padded = []
    for text in sentences:
        encoded = predictor.tokenizer(text, truncation=True, padding="max_length",
                                      max_length=128, return_tensors="pt")
        encoded = {k: v.to(predictor.device) for k, v in encoded.items()}
        with torch.inference_mode():
            probs = torch.softmax(predictor.model(**encoded).logits, dim=-1)[0]
        label_id = int(torch.argmax(probs))
        padded.append((label_id, float(probs[label_id])))

    for text, dy, (padded_id, padded_conf) in zip(sentences, dynamic.items, padded):
        assert dy.label_id == padded_id, f"标签变了：{text} 动态={dy.label} 补齐={padded_id}"
        assert abs(dy.confidence - padded_conf) < 1e-3, \
            f"置信度偏差过大：{text} {dy.confidence} vs {padded_conf}"


def test_batch_order_preserved_and_matches_single():
    """批量预测应与逐条预测一致，并保留原顺序。"""
    predictor, sentences = _load_predictor_and_sentences()
    if predictor is None:
        print("    （跳过：未找到本地分类模型）")
        return

    # 故意把长短句混在一起，检查不同长度下的动态补齐
    mixed = [sentences[0], sentences[1], sentences[2], sentences[0][:6], sentences[3]]
    batch = predictor.predict(mixed)
    assert len(batch.items) == len(mixed)

    for text, pred in zip(mixed, batch.items):
        single = predictor.predict_one(text).items[0]
        assert pred.label == single.label, f"批量与单条结果不一致：{text}"
        assert abs(pred.confidence - single.confidence) < 1e-3, text


def test_irony_and_literal_praise_predictions():
    """Known irony regressions must stay negative without reversing literal praise."""
    predictor, _ = _load_predictor_and_sentences()
    if predictor is None:
        print("    （跳过：未找到本地分类模型）")
        return
    examples = [
        ("服务态度真是太好了，好到让我想投诉", 0),
        ("这电影真好看，看得我昏昏欲睡", 0),
        ("服务态度真是太好了，好到让我想再来", 1),
        ("这电影真好看，看得我意犹未尽", 1),
    ]
    result = predictor.predict([text for text, _ in examples])
    for (text, expected), prediction in zip(examples, result.items):
        assert prediction.label_id == expected, f"反讽/正常赞美识别错误：{text} -> {prediction.label}"


def test_empty_input_returns_empty_result():
    predictor, _ = _load_predictor_and_sentences()
    if predictor is None:
        print("    （跳过：未找到本地分类模型）")
        return

    result = predictor.predict([])
    assert result.items == []
    assert result.batch_size == 0
    assert result.per_item_ms == 0.0


def test_classifier_refuses_wrong_label_semantics_and_task():
    from transformers import BertConfig
    from dianping_sentiment import ID2LABEL, LABEL2ID
    from dianping_sentiment.model import validate_classifier_config

    valid = BertConfig(id2label=ID2LABEL, label2id=LABEL2ID,
                       problem_type="single_label_classification")
    validate_classifier_config(valid, 128)
    invalid = [
        BertConfig(num_labels=3),
        BertConfig(id2label={0: "正面", 1: "负面"}, label2id={"正面": 0, "负面": 1}),
        BertConfig(num_labels=2),  # LABEL_0/LABEL_1 语义未知
        BertConfig(id2label=ID2LABEL, label2id=LABEL2ID, problem_type="multi_label_classification"),
    ]
    for cfg in invalid:
        try:
            validate_classifier_config(cfg, 128)
        except ValueError:
            pass
        else:
            raise AssertionError("不兼容的模型必须在启动时拒绝")
    try:
        validate_classifier_config(valid, 513)
    except ValueError:
        pass
    else:
        raise AssertionError("不能超出模型位置编码上限")


def test_config_limits_and_empty_model_env():
    from dataclasses import asdict
    from unittest.mock import patch
    import yaml

    raw = asdict(config_mod.load_config(CONFIG_PATH))
    raw["serving"]["model_dir"] = "models/pinned"
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DS_MODEL_DIR": ""}):
        path = os.path.join(tmp, "config.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f)
        assert config_mod.load_config(path).serving.model_dir == "models/pinned"
        for section, key, value in (
            ("model", "num_labels", 3), ("model", "max_len", 513),
            ("serving", "models_dir", 1), ("serving", "num_threads", -1),
            ("serving", "threads", 0), ("serving", "max_batch_size", -1),
            ("serving", "debug", "false"), ("serving", "max_text_length", True),
        ):
            original = raw[section][key]
            raw[section][key] = value
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(raw, f)
            try:
                config_mod.load_config(path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"应拒绝配置 {section}.{key}={value!r}")
            raw[section][key] = original
    try:
        config_mod._bool_env("flase")
    except ValueError:
        pass
    else:
        raise AssertionError("布尔环境变量拼写错误不能静默变成 False")


def test_http_limits_non_string_batch_and_configured_page():
    from dataclasses import replace
    from unittest.mock import Mock

    fake = Mock()
    fake.info.return_value = {"model_name": "fake", "model_version": "123456abcdef",
                              "device": "cpu", "num_threads": 1, "max_len": 128}
    cfg = config_mod.load_config(CONFIG_PATH)
    cfg = replace(cfg, serving=replace(cfg.serving, max_batch_size=2,
                                      max_text_length=8, max_content_length=256))
    app = service.create_app(cfg, fake)
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert 'data-max-batch="2"' in html and "最多 2 条" in html
    assert client.get("/api/meta").get_json()["labels"] == {"0": "负面", "1": "正面"}
    for body in ({"texts": [None]}, {"texts": [123]}, {"texts": [{}]},
                 {"texts": ["x"] * 3}, {"texts": ["x" * 9]}):
        assert client.post("/api/predict_batch", json=body).status_code == 400
    assert client.post("/api/predict", json={"text": "x" * 9}).status_code == 400
    large = client.post("/api/predict", json={"text": "x" * 300})
    assert large.status_code == 413 and large.get_json()["error"]
    fake.predict.assert_not_called()
    fake.predict_one.assert_not_called()


def test_mean_pooling_roundtrip_and_padding():
    import torch
    from pathlib import Path
    from transformers import BertConfig, BertTokenizer
    from dianping_sentiment import ID2LABEL, LABEL2ID
    from dianping_sentiment.model import SentimentBertClassifier, SentimentPredictor

    with tempfile.TemporaryDirectory() as tmp:
        tokenizer=BertTokenizer(vocab={t:i for i,t in enumerate(
            ['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','好','吃','服','务','差'])})
        cfg=BertConfig(vocab_size=10,hidden_size=16,num_hidden_layers=1,
                       num_attention_heads=2,intermediate_size=32,max_position_embeddings=32,
                       id2label=ID2LABEL,label2id=LABEL2ID)
        cfg.sentiment_pooling='mean'
        model=SentimentBertClassifier(cfg).eval()
        inputs=tokenizer(['好吃','服务差'],padding=True,return_tensors='pt')
        with torch.inference_mode():
            expected=model(**inputs).logits.softmax(-1)
            single=model(**tokenizer(['好吃'],return_tensors='pt')).logits.softmax(-1)
        assert torch.allclose(expected[0],single[0],atol=1e-6)
        model.save_pretrained(tmp); tokenizer.save_pretrained(tmp)
        predictor=SentimentPredictor(Path(tmp),max_len=16,num_threads=1,preload_weights=True)
        assert predictor.warmup() > 0
        boundary = predictor.predict(["好"*43, "好吃", "好"*14, "好"*15]).items
        assert [p.original_token_count for p in boundary] == [45, 4, 16, 17]
        assert [p.to_dict()["truncated"] for p in boundary] == [True, False, False, True]
        assert all(p.max_tokens == 16 for p in boundary)
        assert abs(boundary[0].confidence - boundary[2].confidence) < 1e-6
        result=predictor.predict(['好吃','服务差'])
        for i,pred in enumerate(result.items):
            assert abs(pred.probs['正面']-expected[i,1].item())<1e-6
        assert predictor.predict([]).items == []


if __name__ == "__main__":
    from unittest.mock import patch

    # 测试默认 YAML 时隔离容器/宿主机 DS_* 配置，避免 Dockerfile 的
    # DS_HOST=0.0.0.0 等部署参数干扰默认值断言；退出后恢复原环境。
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.startswith("DS_"):
                os.environ.pop(key)
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print(f"  ✅ {name}")
    print("全部通过")
