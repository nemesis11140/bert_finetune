# 大众点评评论情感分析

本项目面向大众点评用户评论做情感二分类，判断每条评论表达的是正面还是负面态度。基础微调使用 1,998 条真实大众点评评论和 240 条 AI 编写的短评，在 `bert-base-chinese` 上训练分类模型，随后用反讽等补充样例进一步微调。

微调后的模型通过 Web 页面和 REST API 提供 CPU 推理服务。支持单条分析、批量筛选和 CSV 导入导出。

[快速开始](#快速开始) · [示例 CSV](data/example.csv) · [REST API 文档](docs/api.md) · [模型效果与取舍](#模型效果与取舍) · [Docker 部署](#docker-部署)

## 页面演示

三个标签页分别保留最近一次分析结果。切换标签页后，筛选条件、排序和当前页码都会保留。刷新或关闭网页会清空结果，请提前导出需要保存的记录。

### 单条分析

输入「菜品口味不错，分量稍微少了点」，模型判断整体偏正面。下方的概率条同时展示正面（94.1%）和负面（5.9%）的预测概率。

![单条评价分析结果，绿色和红色概率条分别展示正面与负面概率](docs/screenshot-single.png)

### 批量分析与筛选

选择「待复核」，可以集中查看模型未给出明确结论的评论。下面的 7 条评论中，第 2 条只描述了点餐内容，第 5 条的模型置信度低于 80%。表格保留原序号，便于回查。

![批量分析结果，筛选出一条无明显情感倾向的评论和一条低置信度评论](docs/screenshot-batch.png)

### CSV 导入与导出

导入 [示例 CSV](data/example.csv) 后，点击负面评价高频词「服务态度」，即可从 8 条评论中筛出第 3 条和第 7 条。点击「导出筛选结果 CSV」可单独保存这两条负评及其分析结果。

![CSV 文件分析完成，点击服务态度后匹配两条负面评价，可导出筛选结果](docs/screenshot-csv.png)

## 快速开始

在项目根目录操作。运行本地服务需要 uv、Python 3.12 和已微调的模型。

**1. 准备模型。** 默认配置加载 `models/origin384_v4/20261102-140716/`。如果工作区已有该目录，可以直接启动。新克隆的仓库需要从已有训练环境复制整个模型目录，包括 `model.safetensors`、`config.json` 和分词器文件，并保留相同路径。Git 仓库和 Docker 镜像均不含权重。如果手头只有基础预训练模型，可按下文的[训练与评估](#训练与评估)生成自己的分类模型。

**2. 启动服务。**

```bash
uv run python scripts/cli.py serve
```

打开 [本地演示页面](http://127.0.0.1:8000)，输入「这家的面很好吃」，默认模型会返回「正面」。

**3. 导入与导出 CSV。** 打开「CSV 文件」下载示例模板，选择 UTF-8 编码、逗号分隔的文件，点击「开始分析」。表头须有唯一的 `review` 列，其他列可选。浏览器只把评论分批发送给预测接口，默认每批 64 条。空白行会被忽略，评论为空或超长时会提示修正。

可以直接导入 [8 条演示评论](data/example.csv)，体验负面高频词、待复核与无效输入筛选。这些示例不用于计算模型指标。

批量文本和 CSV 结果都能按正面、负面、待复核、低置信度或无效筛选，再按评论关键词搜索。低置信度属于待复核。表格每页 100 条，保留原序号，筛选覆盖全部记录，顶部统计始终显示整批数据。置信度可升序或降序排列，无分数的记录排在最后。导出包含按当前顺序排列的所有匹配记录，点击「重置」可恢复全部记录和原始顺序。

点击「导出全部结果 CSV」下载带 UTF-8 BOM 的文件。原始列和记录顺序保留，末尾追加「情感标签」「置信度」（0 到 1）和「说明」。未经模型推理的记录留空置信度。同名列自动加编号。为避免表格软件执行公式，可能被识别为公式的文本会加单引号前缀。「批量分析」中粘贴的评论也能导出。

**4. 调用预测接口。** 保持服务运行，在另一个 PowerShell 窗口执行以下命令。

```powershell
$body = '{"text":"这家的面很好吃"}'
$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/predict' -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$result.prediction
```

响应中的 `prediction.label` 为 `正面`，`label_id` 为 `1`（负面为 `0`）。其他常用接口如下。

| 接口 | 用途 |
|---|---|
| `POST /api/predict_batch` | 发送 `{"texts":["面很好吃","上菜太慢了"]}`，从 `items` 读取与输入顺序一致的结果，从 `summary` 读取数量和占比。默认每批最多 64 条。 |
| `GET /api/meta` | 查看当前加载的模型信息，切换权重后可用它核对版本。 |
| `GET /api/health` | 检查服务健康状态。 |

`GET /api/meta` 的默认模型响应示例

```json
{
  "app": "大众点评客户评价情感分析",
  "version": "0.3.1",
  "model": "bert-base-chinese",
  "model_version": "539be8981367",
  "task": "sentiment-classification",
  "device": "cpu",
  "labels": {"0": "负面", "1": "正面"},
  "max_tokens": 384,
  "max_batch_size": 64,
  "max_text_length": 4096
}
```

`version` 是应用版本，`model` 取自配置中的基础模型名称，`model_version` 是服务启动时计算的权重 SHA-256 前 12 位。更换权重后请重启服务。`max_text_length` 限制输入字符数，`max_tokens` 限制模型实际处理的 token 数（含特殊标记）。

旧客户端请将 `model_name` 改为 `model`，将 `max_len` 改为 `max_tokens`。接口不再返回 `model_dir` 和 `num_threads`。

## 输入校验与待复核结果

评论长度超过模型的 token 上限时，页面和导出 CSV 的「说明」列会提示截断。选择「已截断」可筛出这类评论，检查未参与判断的末尾内容。

单条接口的 `prediction` 和批量接口的每个 `items` 元素都有 `status`、`needs_review` 和 `reason`。调用方应先检查状态，不能把所有非正面结果算作负面。

| status | 处理方式 |
|---|---|
| classified | 模型输出正面或负面，保留标签、置信度及两类概率。 |
| invalid | 纯数字、标点、表情或链接等缺少评论文字的输入。单条返回 HTTP 400，批量标为「无效」。 |
| unsupported | 不含汉字的外文输入标为「待复核」。 |
| unclear | 规则匹配到店铺位置、到店、点餐等常见客观陈述，标为「待复核」。 |
| low_confidence | 模型最高类别概率低于 0.80，标为「待复核」，保留概率供参考。 |

待复核或无效时 `label_id` 为 null。跳过模型的记录中 `confidence` 和 `probs` 也为 null。批量汇总的 `needs_review` 与 `invalid` 是独立计数，正负面占比的分母为全部输入条数。数组内的空项保留原位置并标为无效，全空请求返回 400。批量 API 的 `texts` 只接受字符串数组。网页仍可粘贴多行文本，浏览器会忽略空行并转成数组，CSV 的空评论仍在导入时提示修正。

[应用层规则](src/dianping_sentiment/review.py) 只覆盖部分表达，无法保证识别所有中性文本。当前二分类模型没有中性类别。在默认模型的 560 条验证样本中，0.80 阈值标出 8 条，其中 3 条原预测错误。其余 31 条错误仍高于该阈值。下方离线指标按原始二分类预测计算，未排除待复核记录。

## 模型效果与取舍

默认模型先在 2,238 条训练评论上全参数微调 3 轮，输入上限为 384 token。随后用反讽、正常赞美等补充样例做增量微调，最终权重由 65% 增量模型和 35% 基础微调模型融合得到。

| 固定评估集 | 样本数 | 准确率 | 正类 F1 |
|---|---:|---:|---:|
| 验证集 | 560 | 93.93% | 93.97% |
| 测试集（回归比较） | 560 | 92.14% | 91.94% |
| 其中：真实评论 | 500 | 91.60% | 91.36% |
| 其中：AI 编写短评 | 60 | 96.67% | 96.67% |

从差评筛选的角度看，在固定测试回归集的 280 条负面评价中，模型识别出 265 条，漏掉 15 条，另有 29 条正面评价被判为负面。负类精确率为 **90.14%**，召回率为 **94.64%**，F1 为 **92.33%**。这些指标基于原始二分类输出，页面的待复核策略会改变实际展示的数量。

反讽修正后，验证集正类 F1 提高了 0.78 个百分点，测试集正类 F1 下降了 0.45 个百分点。测试结果来自清洗后的固定样本，正负评论各半。完整指标、反讽用例和错例见[训练报告](docs/training_report.md)，输入长度分布见[评论长度报告](docs/review_length_report.md)。

## 技术栈

| 用途 | 技术 |
|---|---|
| 模型微调与推理 | Python 3.12、PyTorch（CPU）、Hugging Face Transformers |
| 评估与训练曲线 | scikit-learn、Matplotlib |
| Web 页面与 API | HTML、CSS、原生 JavaScript、Flask，默认由 Waitress 提供 HTTP 服务 |
| 环境与部署 | uv 管理依赖，Docker 构建镜像，Docker Compose 配置服务和模型挂载 |

## 项目目录结构

```text
bert_finetune/
├── src/dianping_sentiment/        # 核心 Python 包
│   ├── config.py                  # 读取配置和环境变量
│   ├── data.py                    # 评论读取与清洗
│   ├── train.py                   # 模型微调与导出
│   ├── training_report.py         # 按来源分组评估与报告
│   ├── finetune_irony.py          # 反讽增量微调与权重融合
│   ├── evaluate.py                # 模型评估
│   ├── model.py                   # 模型加载与预测
│   ├── service.py                 # Flask 页面和 API 路由
│   ├── templates/                 # HTML 模板
│   └── static/                    # JavaScript 和 CSS
├── scripts/                       # 训练、评估和部署辅助脚本
│   └── cli.py                     # train、finetune-irony、evaluate、serve 统一入口
├── tests/                         # 自动化测试
├── docs/                          # 训练报告、评论长度分析和图表
├── data/                          # 演示 CSV 和本地准备的训练、验证、测试集
├── bert-base-chinese/             # 本地准备的预训练模型与分词器
├── models/                        # 训练导出或从已有环境复制的分类模型
├── runs/                          # 训练生成的配置快照、检查点和指标
├── logs/                          # 容器服务日志
├── config.yaml                    # 训练参数、模型路径与服务设置
├── pyproject.toml                 # 项目元数据与依赖声明
├── uv.lock                        # 依赖版本锁定文件
├── Dockerfile                     # 镜像构建
├── docker-compose.yml             # 容器服务配置
└── docker-compose.local.yml       # 本地开发与热重载配置
```

## 训练与评估

在根目录准备本地预训练模型 `bert-base-chinese/`（含权重和分词器）。原始评论数据和模型权重不随公开仓库或镜像分发。仅运行推理时只需分类模型和分词器。使用自己的评论训练时，按 [数据准备说明](data/README.md) 创建 `data/train.csv`、`data/dev.csv`、`data/test.csv`，换用其他数据得到的指标会与本页记录不同。

```bash
uv run python scripts/cli.py train
```

训练按验证集正类 F1 选择最佳权重，结束时打印模型保存路径。将下面的 `<本次模型目录>` 替换为该路径，评估刚训练的模型。

```bash
uv run python scripts/cli.py evaluate --model-dir "<本次模型目录>"
```

要在网页或 API 中使用新模型，将 [config.yaml](config.yaml) 中的 `serving.model_dir` 改为同一路径，再启动或重启服务。如果已设置 `DS_MODEL_DIR`，该环境变量优先。上述 `train` 命令完成基础微调。默认模型额外使用的反讽样例、增量微调和权重融合流程见[反讽微调模块](src/dianping_sentiment/finetune_irony.py)。

| 开发任务 | 命令 |
|---|---|
| 后端测试（缺少分类模型时跳过真实权重测试） | `uv run python tests/test_all.py` |
| CSV、筛选和高频词测试（Node.js 22.7+） | `node --test tests/csv.test.mjs` |
| 从检查点续训 | `uv run python scripts/cli.py train --resume-from-checkpoint "<检查点目录>"` |
| 重新训练并按真实评论和编写短评分组评估 | `uv run python scripts/cli.py train --report` |

如需复现反讽修正，使用同一个基础微调目录执行以下两步。候选模型与融合结果分别写入两个新目录，输出目录不能已存在。反讽实验使用项目的固定 CSV 划分和 384 token 上限。

```bash
uv run python scripts/cli.py finetune-irony --source-model "<本次模型目录>" --output models/irony_candidate
uv run python scripts/cli.py finetune-irony --source-model "<本次模型目录>" --blend-from models/irony_candidate --blend-alpha 0.65 --output models/irony_blended
```

### 单条推理延迟

启动服务后运行 `python tests/benchmark_single.py --count 40 --idle 10`。脚本串行调用 `/api/predict`，单独记录本轮首条、连续 40 条短评以及空闲 10 秒后的第一条。要测服务启动后的首条，请在服务就绪后直接运行脚本。推理时间取接口返回的 `latency_ms`，HTTP 时间还包括连接、请求处理和响应传输。

CPU 推理默认最多使用 4 个计算线程，优先降低短评延迟。可以通过 `DS_NUM_THREADS` 在目标机器上对比不同线程数。它与处理 HTTP 请求的 `serving.threads` 相互独立。

`serving.warmup` 默认开启。CPU 服务启动时先把权重读入进程内存，再用一条短评预热，减少长时间空闲后重新从挂载盘读取权重的开销。代价是启动时间和加载时的峰值内存增加。内存受限时可设为 `false`，恢复默认的权重加载方式并跳过预热。

## Docker 部署

从旧版升级到 0.3.0 时，请同步更新 `docker-compose.yml` 和 `config.yaml`，核对实际挂载的模型路径、输入上限和日志目录。旧版批量客户端需将 `texts` 改为字符串数组。

推理容器只读挂载宿主机的 `models/` 和 `config.yaml`。先按快速开始准备分类模型。使用原生 Linux 文件权限时，首次启动前在项目根目录运行 `sudo install -d -m 0750 -o 10001 -g 10001 logs`，让服务用户能够写入日志。

**从源码构建并启动。**

```bash
docker compose up -d --build api
docker compose ps
```

**在服务器使用已发布镜像。** 将 `docker-compose.yml`、`config.yaml` 和准备好的 `models/` 放在同一目录。默认镜像为 `zcong11140/dianping-sentiment:latest`，宿主机默认监听 `0.0.0.0:8000`。可在同目录的 `.env` 中用 `DS_IMAGE`、`DS_BIND_ADDRESS` 和 `DS_PORT` 覆盖。仅供本机访问时设 `DS_BIND_ADDRESS=127.0.0.1`。

```bash
docker compose pull api
docker compose up -d --no-build api
```

**本地开发与热重载。** 先构建或拉取镜像，再使用 Docker Compose 2.24.4 或更新版本加载开发配置。服务绑定到本机，源码和配置修改会触发重载。

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --no-build api
```

**换模型与查日志。** 修改挂载的配置或模型后执行 `docker compose restart api`。通过 `.env` 切换模型时，`DS_MODEL_DIR` 填容器内的 `/app/models/...` 路径，再执行 `docker compose up -d --no-build api`。用 `docker compose logs -f api` 跟踪输出。日志同时写入宿主机 `logs/api.log`，按 10 MiB 轮转并保留两份归档。
