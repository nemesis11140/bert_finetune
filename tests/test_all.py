"""冒烟测试（不依赖 pytest，直接运行: uv run python tests/test_all.py）。

覆盖数据读取、配置、模型训练与推理、HTTP 服务和部署辅助功能。
"""
import os
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dianping_sentiment import data as dg


def test_csv_loading_preserves_text_labels_and_rejects_bad_records():
    import csv
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reviews.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sentence", "label", "dataset"])
            writer.writerows([['好吃,而且"便宜"\\n会再来', "1", "dianping"],
                              ["服务\r\n差\\\\r再也不来", "0", "dianping"]])
        assert dg.load_data(path) == (['好吃,而且"便宜"会再来', "服务差再也不来"], [1, 0])
        for bad in ("sentence,label\n评论,2\n", "sentence,label\n评论,1,多余列\n",
                    "sentence,label\n评论\n", "sentence,label\n\\n,0\n"):
            path.write_text(bad, encoding="utf-8")
            try:
                dg.load_data(path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"应拒绝非法 CSV: {bad!r}")


# ==================== 服务层 ====================

from dianping_sentiment import config as config_mod  # noqa: E402
from dianping_sentiment import service  # noqa: E402
from dianping_sentiment.config import (  # noqa: E402
    Config, DataConfig, ModelConfig, RunConfig, ServingConfig, TrainConfig,
)
from dianping_sentiment.model import InferenceResult, Prediction  # noqa: E402

CONFIG_PATH = os.path.join(ROOT, "config.yaml")
TEST_SENTENCES = os.path.join(ROOT, "data", "test.csv")


def _fake_config(models_dir="models", serving_model_dir=""):
    """造一个只用于测路径解析的 Config，不读磁盘。"""
    return Config(
        data=DataConfig(processed_path="x", test_sentences_path="y",
                        val_ratio=0.2, seed=42),
        model=ModelConfig(base_model="m", num_labels=2, max_len=128),
        train=TrainConfig(batch_size=1, epochs=1, learning_rate=1e-5,
                          weight_decay=0.0, logging_steps=1, seed=42),
        run=RunConfig(runs_dir="runs", models_dir=models_dir),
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
    """旧配置可继续挂载，已删除的生成参数不进入运行时配置。"""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "config.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                "data: {processed_path: a, test_sentences_path: b, num_per_class: 200,"
                " val_ratio: 0.2, seed: 1}\n"
                "model: {base_model: m, num_labels: 2, max_len: 128}\n"
                "train: {batch_size: 1, epochs: 1, learning_rate: 0.00001,"
                " weight_decay: 0.0, logging_steps: 1, seed: 1}\n"
                "run: {runs_dir: runs, models_dir: models}\n"
                "serving: {port: 8123}\n"
            )
        cfg = config_mod.load_config(path)
        assert cfg.serving.port == 8123
        assert not hasattr(cfg.data, "num_per_class")
        assert cfg.serving.host == "127.0.0.1"
        assert cfg.serving.max_batch_size == 64


def test_config_rejects_missing_section_and_typo():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "config.yaml")
        # 少一整段 → 报错要指出缺哪段，而不是抛裸 KeyError
        with open(path, "w", encoding="utf-8") as f:
            f.write("data: {processed_path: a, test_sentences_path: b,"
                    " val_ratio: 0.2, seed: 1}\n")
        try:
            config_mod.load_config(path)
        except ValueError as exc:
            assert "缺少必需的配置段" in str(exc), exc
        else:
            raise AssertionError("缺配置段时应该报错")

        # serving 段里写错字段名 → 明确报错，而不是被静默忽略
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                "data: {processed_path: a, test_sentences_path: b,"
                " val_ratio: 0.2, seed: 1}\n"
                "model: {base_model: m, num_labels: 2, max_len: 128}\n"
                "train: {batch_size: 1, epochs: 1, learning_rate: 0.00001,"
                " weight_decay: 0.0, logging_steps: 1, seed: 1}\n"
                "run: {runs_dir: runs, models_dir: models}\n"
                "serving: {prot: 8000}\n"
            )
        try:
            config_mod.load_config(path)
        except ValueError as exc:
            assert "不认识的配置项" in str(exc), exc
        else:
            raise AssertionError("serving 段写错字段名时应该报错")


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


def test_cli_training_commands():
    import runpy
    from pathlib import Path
    from unittest.mock import patch
    from dianping_sentiment import finetune_irony, training_report

    cli = runpy.run_path(os.path.join(ROOT, "scripts", "cli.py"))["main"]
    with patch.object(training_report, "train_with_report") as report, \
            patch.object(sys, "argv", ["cli.py", "--config", CONFIG_PATH, "train", "--report"]):
        cli()
        report.assert_called_once_with(CONFIG_PATH)
    with patch.object(finetune_irony, "run") as irony, \
            patch.object(sys, "argv", ["cli.py", "finetune-irony", "--source-model", "base",
                                       "--blend-from", "candidate", "--output", "merged"]):
        cli()
        irony.assert_called_once_with(config=None, source_model=Path("base"), output=Path("merged"),
                                      epochs=3, learning_rate=5e-6, blend_from=Path("candidate"),
                                      blend_alpha=.65)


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


# ---------- 训练日志的可读性 ----------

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


def test_flatten_progress_strips_tqdm_control_sequences():
    """console.log 得能用普通编辑器打开——tqdm 的重画控制序列必须压平。

    tqdm 靠 ``\\r`` 回车 + ``ESC[A`` 上移光标在终端里原地重画进度条。这套东西
    原样落盘就是满屏控制字符（实测一次训练 507 个 \\r、70 个 ESC），加上 Windows
    文本模式还会把 \\n 写成 \\r\\n，两种 \\r 混在一起，打开就是乱码。
    """
    from dianping_sentiment.train import _flatten_progress

    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False,
                                     encoding="utf-8", newline="") as f:
        path = f.name
        f.write("数据: 共 400 条\n")
        # 同一行反复重画，末尾跟一个光标上移 + 回车（tqdm 的典型写法）
        f.write("\r  0%|          | 0/100"
                "\r 50%|#####     | 50/100"
                "\r100%|##########| 100/100\x1b[A\r\n")
        f.write("{'loss': '0.59'}\n")
    try:
        _flatten_progress(path)
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
    finally:
        os.unlink(path)

    assert "\x1b" not in text, "ANSI 转义没清干净"
    assert "\r" not in text, "回车符没清干净"
    assert "100%|##########| 100/100" in text, "进度条的最终状态被误删"
    assert "数据: 共 400 条" in text and "{'loss': '0.59'}" in text, "正文内容丢失"


# ---------- 模型加载的守卫 ----------

def test_loaders_refuse_missing_dir_instead_of_downloading():
    """路径不存在时必须报错，不能变成静默联网下载。

    历史坑：``base_model`` 写的是裸名字 ``bert-base-chinese``，而这恰好也是
    HuggingFace 上真实存在的 repo id。目录一旦不在，transformers 不报错，
    而是去 Hub 下载，且下到全局缓存 ``~/.cache/huggingface`` 而不是当前目录——
    表现就是"没人让它下、它自己下了 1.6G"。
    """
    import torch

    from dianping_sentiment.model import load_for_training, load_tokenizer

    missing = os.path.join(ROOT, "bert-base-chinese-这个目录不存在")
    calls = {
        "load_tokenizer": lambda: load_tokenizer(missing),
        "load_for_training": lambda: load_for_training(missing, 2, torch.device("cpu")),
    }
    for name, call in calls.items():
        try:
            call()
        except FileNotFoundError:
            continue
        raise AssertionError(f"{name}() 在路径不存在时没有报错——守卫失效，会静默联网下载")


# ---------- 推理（需要真实模型，没有就跳过） ----------

def test_demo_examples_are_not_training_examples():
    from pathlib import Path
    from dianping_sentiment.finetune_irony import supplemental_examples, development_examples
    from dianping_sentiment.training_report import normalized

    seen = supplemental_examples() + development_examples()
    for name in ("train.csv", "dev.csv", "test.csv"):
        path = Path(ROOT, "data", name)
        if path.is_file():
            seen.extend(dg.load_items(path))
    assert set(map(normalized, service.SAMPLES)).isdisjoint(normalized(it["text"]) for it in seen)


def _load_predictor_and_sentences():
    try:
        model_dir = config_mod.resolve_model_dir(config_mod.load_config(CONFIG_PATH))
    except FileNotFoundError:
        return None, None
    from dianping_sentiment.model import SentimentPredictor

    if not (model_dir / "config.json").is_file():
        return None, None
    if os.path.isfile(TEST_SENTENCES):
        texts = sorted((it["text"] for it in dg.load_items(TEST_SENTENCES)), key=len)
        sentences = [texts[round(i * (len(texts) - 1) / 11)] for i in range(12)]
    else:
        sentences = ["好吃", "味道不错，服务周到", *service.SAMPLES, "上菜很慢" * 40]
    return SentimentPredictor(model_dir, max_len=128), sentences


def test_dynamic_padding_does_not_change_predictions():
    """提速的核心风险：动态 padding 是否会改变预测。

    用测试集把"补齐到 max_len=128"和"动态 padding"两种方式跑一遍，
    标签必须完全一致，置信度允许浮点级误差。
    """
    predictor, sentences = _load_predictor_and_sentences()
    if predictor is None:
        print("    （跳过：models/ 下没有模型，先跑 cli.py train）")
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
        print("    （跳过：models/ 下没有模型，先跑 cli.py train）")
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
        print("    （跳过：models/ 下没有模型，先跑 cli.py train）")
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
        print("    （跳过：models/ 下没有模型，先跑 cli.py train）")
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
            ("data", "val_ratio", 1.0), ("train", "batch_size", 0),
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


def test_data_refuses_non_binary_labels_and_empty_data():
    invalid = ([], {}, [{"text": "好吃", "label": 2}],
               [{"text": "好吃", "label": True}], [{"text": "好吃", "label": "1"}],
               [{"text": " ", "label": 1}], [{"text": None, "label": 0}])
    for items in invalid:
        try:
            dg.validate_items(items)
        except ValueError:
            pass
        else:
            raise AssertionError(f"应拒绝数据: {items!r}")
    assert dg.validate_items([{"text": "好吃"}], require_labels=False)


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


def test_evaluation_handles_single_class_and_rejects_empty_set():
    import io
    import json
    from contextlib import redirect_stdout
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import Mock, patch
    from dianping_sentiment.evaluate import batch_evaluate

    fake = Mock(device="cpu")
    fake.predict.return_value = InferenceResult(
        items=[Prediction("负面", 0, 0.9, {"负面": 0.9, "正面": 0.1})],
        batch_size=1, latency_ms=1.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.json")
        cfg = config_mod.load_config(CONFIG_PATH)
        cfg = replace(cfg, data=replace(cfg.data, test_sentences_path=path))
        with open(path, "w", encoding="utf-8") as f:
            json.dump([{"text": "难吃", "label": 0}], f)
        with patch("dianping_sentiment.evaluate.SentimentPredictor", return_value=fake), redirect_stdout(io.StringIO()):
            batch_evaluate(cfg, Path(tmp))
        with open(os.path.join(tmp, "eval_results.json"), encoding="utf-8") as f:
            assert json.load(f)[0]["pred_label_id"] == 0
        with open(path, "w", encoding="utf-8") as f:
            json.dump([], f)
        with patch("dianping_sentiment.evaluate.SentimentPredictor", return_value=fake), redirect_stdout(io.StringIO()):
            try:
                batch_evaluate(cfg, Path(tmp))
            except ValueError:
                pass
            else:
                raise AssertionError("空评估集应给出明确错误")


def test_evaluation_batches_csv_and_keeps_order():
    import csv
    import io
    import json
    from contextlib import redirect_stdout
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import Mock, patch
    from dianping_sentiment.evaluate import batch_evaluate

    def predict(texts):
        return InferenceResult(items=[Prediction("正面", 1, .8, {"负面": .2, "正面": .8})
                                      for _ in texts], latency_ms=1, batch_size=len(texts))

    fake = Mock(device="cpu")
    fake.predict.side_effect = predict
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.csv"
        texts = ["好吃" + str(i) for i in range(5)]
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sentence", "label", "dataset"])
            writer.writerows([[t, 1, "dianping"] for t in texts])
        cfg = config_mod.load_config(CONFIG_PATH)
        cfg = replace(cfg, data=replace(cfg.data, test_sentences_path=str(path)),
                      train=replace(cfg.train, batch_size=2))
        with patch("dianping_sentiment.evaluate.SentimentPredictor", return_value=fake), redirect_stdout(io.StringIO()):
            batch_evaluate(cfg, Path(tmp))
        assert [call.args[0] for call in fake.predict.call_args_list] == [texts[:2], texts[2:4], texts[4:]]
        results = json.loads((Path(tmp) / "eval_results.json").read_text(encoding="utf-8"))
        assert [r["text"] for r in results] == texts
        assert [r["label"] for r in results] == [1] * 5


def test_synthetic_short_reviews_stay_out_of_validation():
    from dianping_sentiment.train import split_training_items

    real = [{"text": f"真实评论{i}", "label": i % 2, "dataset": "dianping"} for i in range(20)]
    synthetic = [{"text": f"人工短评{i}", "label": i % 2, "dataset": "synthetic_short_v1"} for i in range(4)]
    train, val = split_training_items(real + synthetic, val_ratio=.2, seed=42)
    assert len(train) == 20 and len(val) == 4
    assert all(item["dataset"] == "dianping" for item in val)
    assert all(item in train for item in synthetic)
    assert {item["text"] for item in train}.isdisjoint(item["text"] for item in val)
    assert (train, val) == split_training_items(real + synthetic, val_ratio=.2, seed=42)


def test_review_csv_preserves_sources_and_explicit_validation():
    import csv
    from pathlib import Path
    from dianping_sentiment.train import split_training_items

    with tempfile.TemporaryDirectory() as tmp:
        train_path, val_path = Path(tmp)/'train.csv', Path(tmp)/'dev.csv'
        def write(path, rows):
            with path.open('w', encoding='utf-8-sig', newline='') as f:
                writer=csv.writer(f);writer.writerow(['id','review','star']);writer.writerows(rows)
        write(train_path, [['17','味道不错',1],['authored_short_v2-train-0-001','难吃',0]])
        write(val_path, [['18','服务很好',1],['authored_short_v2-dev-0-091','餐具没洗干净',0]])
        items=dg.load_items(train_path)
        assert items[0]=={'id':'17','text':'味道不错','label':1,'dataset':'origin_real_v1'}
        assert items[1]['dataset']=='authored_short_v2_train'
        train,val=split_training_items(items,.2,42,str(val_path))
        assert train==items and [r['text'] for r in val]==['服务很好','餐具没洗干净']
        assert val[1]['dataset']=='authored_short_v2_dev'
        write(val_path, [['19','味道不错',1]])
        try:split_training_items(items,.2,42,str(val_path))
        except ValueError:pass
        else:raise AssertionError('Explicit validation CSV must reject cross-split overlap')
        write(train_path, [['17','中性',3]])
        try:dg.load_items(train_path)
        except ValueError:pass
        else:raise AssertionError('CSV star must already be binary')


def test_fixed_split_survives_relabel_and_rejects_missing_text():
    import hashlib
    import json
    from pathlib import Path
    from dianping_sentiment.train import split_training_items

    rows = [{"text": f"固定评论{i}", "label": i % 2} for i in range(10)]
    digest = lambda row: hashlib.sha256(row["text"].encode()).hexdigest()
    plan = {"train": [digest(r) for r in rows[:8]], "validation": [digest(r) for r in rows[8:]]}
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "split.json"
        manifest.write_text(json.dumps(plan), encoding="utf-8")
        changed = [dict(r, label=1-r["label"]) for r in reversed(rows)]
        train, val = split_training_items(changed, .2, 73, str(manifest))
        assert [r["text"] for r in train + val] == [r["text"] for r in rows]
        assert [r["label"] for r in train + val] == [1-r["label"] for r in rows]
        try:
            split_training_items(changed[:-1], .2, 73, str(manifest))
        except ValueError:
            pass
        else:
            raise AssertionError("固定划分必须拒绝缺失文本")


def test_training_uses_configured_seed_in_trainer():
    import io
    import torch
    from contextlib import redirect_stdout
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import Mock, patch
    from dianping_sentiment.train import _train

    cfg = config_mod.load_config(CONFIG_PATH)
    cfg = replace(cfg, data=replace(cfg.data, split_manifest=""), train=replace(cfg.train, seed=73))
    with tempfile.TemporaryDirectory() as tmp, \
            patch("dianping_sentiment.train.load_items", return_value=[{"text": "文本", "label": i % 2} for i in range(20)]), \
            patch("dianping_sentiment.train.load_tokenizer", return_value=Mock()), \
            patch("dianping_sentiment.train.load_for_training", return_value=torch.nn.Linear(2, 2)), \
            patch("dianping_sentiment.train.Trainer") as trainer, redirect_stdout(io.StringIO()):
        _train(cfg, Path(tmp), torch.device("cpu"))
        args = trainer.call_args.kwargs["args"]
        assert args.seed == 73 and args.data_seed == 73
        assert args.save_strategy == "epoch"
        assert args.save_total_limit == 2 and args.load_best_model_at_end
        assert args.metric_for_best_model == "f1"
        assert args.train_sampling_strategy == cfg.train.sampling_strategy


def test_run_directory_collision_does_not_overwrite():
    import datetime
    from unittest.mock import patch
    from dianping_sentiment.train import create_run_dir

    frozen = datetime.datetime(2026, 1, 1)
    with tempfile.TemporaryDirectory() as tmp, patch("dianping_sentiment.train.datetime.datetime") as clock:
        clock.now.return_value = frozen
        first, _ = create_run_dir(tmp)
        assert first.is_dir()
        try:
            create_run_dir(tmp)
        except FileExistsError:
            pass
        else:
            raise AssertionError("同名 run 不能静默复用")


def test_small_bert_training_and_saved_model_roundtrip():
    """使用随机初始化的小 BERT 跑完整训练/保存/加载，无需下载权重。"""
    import io
    import json
    import torch
    from contextlib import redirect_stdout
    from dataclasses import replace
    from pathlib import Path
    from transformers import BertConfig, BertModel, BertTokenizer
    from unittest.mock import patch
    from safetensors.torch import load_file, save_file
    from dianping_sentiment.model import SentimentPredictor
    from dianping_sentiment.train import _train

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            vocab = {token: index for index, token in enumerate(
                ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "好", "吃", "差", "服", "务"])}
            tokenizer = BertTokenizer(vocab=vocab)
            tokenizer.save_pretrained(base)
            BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16,
                                 num_hidden_layers=1, num_attention_heads=2,
                                 intermediate_size=32, max_position_embeddings=32)).save_pretrained(base)
            # 模拟真实本地 BERT 的 LayerNorm.gamma/beta 名称，覆盖最佳检查点恢复。
            original_state = load_file(str(base / 'model.safetensors'))
            legacy = {(k.replace('LayerNorm.weight', 'LayerNorm.gamma').replace('LayerNorm.bias', 'LayerNorm.beta')):v.clone()
                      for k,v in original_state.items()}
            del original_state
            save_file(legacy, str(base / 'model.safetensors'), metadata={'format':'pt'})
            data_path = root / "train.csv"
            data_path.write_text(
                "review,star\n好,1\n好吃,1\n服务好,1\n好好吃,1\n差,0\n服务差,0\n差差,0\n服务差差,0\n",
                encoding="utf-8",
            )
            cfg = config_mod.load_config(CONFIG_PATH)
            cfg = replace(cfg, data=replace(cfg.data, processed_path=str(data_path), val_ratio=0.25, split_manifest=""),
                          model=replace(cfg.model, base_model=str(base), max_len=16),
                          train=replace(cfg.train, batch_size=2, epochs=2))
            with redirect_stdout(io.StringIO()), patch('dianping_sentiment.train.compute_metrics',
                    side_effect=[{'accuracy':.5,'f1':.9},{'accuracy':.5,'f1':.1}]):
                trainer, saved_tokenizer, _, n_train, n_val = _train(cfg, root / "run", torch.device("cpu"))
            assert (n_train, n_val) == (6, 2)
            audit = json.loads((root / "run" / "parameter_audit.json").read_text())
            assert audit["trainable_parameters"] == audit["total_parameters"]
            assert audit["frozen_parameter_names"] == []
            assert all(p.requires_grad for p in trainer.model.bert.parameters())
            from dianping_sentiment.model import load_for_training
            best_model = load_for_training(trainer.state.best_model_checkpoint, 2, torch.device('cpu'))
            assert all(torch.equal(value, best_model.state_dict()[name])
                       for name,value in trainer.model.state_dict().items())
            # 除分类头之外，encoder 权重也必须实际更新。
            before = BertModel.from_pretrained(base, local_files_only=True)
            assert not torch.equal(before.encoder.layer[0].attention.self.query.weight,
                                   trainer.model.bert.encoder.layer[0].attention.self.query.weight)
            trained = root / "trained"
            trainer.model.save_pretrained(trained)
            saved_tokenizer.save_pretrained(trained)
            predictor = SentimentPredictor(trained, max_len=16, num_threads=1)
            result = predictor.predict(["好吃", "服务差"])
            assert len(result.items) == 2
            assert all(pred.label_id in (0, 1) and set(pred.probs) == {"负面", "正面"}
                       and abs(sum(pred.probs.values()) - 1) < 1e-5 for pred in result.items)
    finally:
        torch.set_num_threads(previous_threads)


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


def test_summary_selects_same_f1_metric_as_training():
    import io
    from contextlib import redirect_stdout
    from dianping_sentiment.train import _print_summary
    out=io.StringIO()
    with redirect_stdout(out):
        _print_summary([{'epoch':1,'eval_loss':.2,'eval_f1':.6},
                        {'epoch':2,'eval_loss':.4,'eval_f1':.8}])
    assert 'epoch 2.0, f1=0.8000' in out.getvalue()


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
