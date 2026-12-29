# 大众点评评论情感分析 API

本地地址为 `http://127.0.0.1:8000`，浏览器访问 [演示页](http://127.0.0.1:8000/) 可以直接体验。POST 请求使用 UTF-8 编码的 JSON 对象，并设置 `Content-Type: application/json`。成功返回 HTTP 200。

| 方法与路径 | 用途 |
|---|---|
| `GET /api/health` | 检查进程是否存活 |
| `GET /api/meta` | 读取模型版本、标签和长度限制 |
| `POST /api/predict` | 提交一条评论 |
| `POST /api/predict_batch` | 提交多条评论，返回逐条结果和汇总 |

## 快速调用

在 PowerShell 中执行以下示例。模型概率、推理耗时、版本和服务运行时间以实际返回为准。

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/api/health"
Invoke-RestMethod "$base/api/meta"

function Invoke-ReviewAnalysis($Route, $Payload) {
    $json = ConvertTo-Json -InputObject $Payload -Compress
    Invoke-RestMethod -Method Post -Uri "$base/api/$Route" -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($json))
}
(Invoke-ReviewAnalysis 'predict' @{text='服务很差'}).prediction
$result = Invoke-ReviewAnalysis 'predict_batch' @{texts=@('服务很差','今天去了这家店','123')}
$result.summary
$result.items | Format-Table index, label, status, confidence, truncated
```

## GET /api/health

无需参数。`status` 为 `ok` 表示服务能响应请求，`uptime_seconds` 是服务运行秒数。此接口不执行模型推理。

```json
{"status":"ok","uptime_seconds":42.5}
```

## GET /api/meta

无需参数。`version` 是应用版本，`model` 为配置的基础模型名，`model_version` 为启动时计算的权重指纹。`task` 表示任务类型，`device` 表示推理设备。`labels` 仅列出模型训练的类别。

```json
{
  "app": "大众点评客户评价情感分析",
  "device": "cpu",
  "labels": {
    "0": "负面",
    "1": "正面"
  },
  "max_batch_size": 64,
  "max_text_length": 4096,
  "max_tokens": 384,
  "model": "bert-base-chinese",
  "model_version": "539be8981367",
  "task": "sentiment-classification",
  "version": "0.3.1"
}
```

## POST /api/predict

必填字段 `text` 为字符串。服务去除首尾空白后检查字符上限，空文本或纯数字、标点、表情等无效内容返回 400。

```json
{"text":"服务很差"}
```

响应中的 `text` 为去除首尾空白的原文，`latency_ms` 是分词及模型推理耗时（毫秒），未执行推理时为 0。

```json
{
  "latency_ms": 69.09,
  "prediction": {
    "confidence": 0.999645,
    "label": "负面",
    "label_id": 0,
    "max_tokens": 384,
    "needs_review": false,
    "original_token_count": 6,
    "probs": {
      "正面": 0.000354,
      "负面": 0.999645
    },
    "reason": null,
    "status": "classified",
    "truncated": false
  },
  "text": "服务很差"
}
```

### 预测对象

| 字段 | 类型与含义 |
|---|---|
| `status` | 字符串，状态取值见下表 |
| `label` | 正面、负面、待复核或无效 |
| `label_id` | 正面为 1，负面为 0，其他为 null |
| `confidence` | 两类中较大的概率，范围为 0 到 1。跳过推理时为 null |
| `probs` | 正负面各自的概率，跳过推理时为 null |
| `needs_review` | 布尔值，是否建议人工复核 |
| `reason` | 待复核或无效的说明，正常分类时为 null |
| `original_token_count` | 清洗后、截断前的 token 总数，计入 [CLS] 和 [SEP]，不含补齐部分 |
| `max_tokens` | 本次 BERT 推理的 token 上限。跳过推理时此字段及原始 token 数为 null |
| `truncated` | 布尔值，原始 token 数超过上限时为 true，跳过推理时为 false |

| status | 如何处理 |
|---|---|
| `classified` | 使用正面或负面标签 |
| `unclear` | 规则识别到可能缺少情感的表述，待复核 |
| `unsupported` | 缺少中文内容，待复核 |
| `low_confidence` | 最高类别概率低于 0.80，保留概率，待复核 |
| `invalid` | 批量中的无效记录，无需模型推理 |

处理结果时分别检查 `status` 和 `truncated`。截断是独立标记，已分类和低置信度结果都可能被截断。比如输入 400 个连续的「好」，默认共 402 个 token，BERT 只接收前 382 个正文 token 和两个特殊标记。末尾的转折可能改变含义，建议查看原文。概率不能直接当作正确率，待复核也不是模型学到的第三个类别。

## POST /api/predict_batch

必填字段 `texts` 必须是字符串数组。每项保留自己的位置，允许重复。直接传入多行字符串会返回 400。网页会先把粘贴的多行文本拆成数组，再提交给接口。

```json
{"texts":["服务很差","今天去了这家店","123"]}
```

```json
{
  "items": [
    {
      "confidence": 0.999645,
      "index": 0,
      "label": "负面",
      "label_id": 0,
      "max_tokens": 384,
      "needs_review": false,
      "original_token_count": 6,
      "probs": {
        "正面": 0.000354,
        "负面": 0.999645
      },
      "reason": null,
      "status": "classified",
      "truncated": false
    },
    {
      "confidence": null,
      "index": 1,
      "label": "待复核",
      "label_id": null,
      "max_tokens": null,
      "needs_review": true,
      "original_token_count": null,
      "probs": null,
      "reason": "未检测到明显情感倾向，请补充具体感受或人工复核",
      "status": "unclear",
      "truncated": false
    },
    {
      "confidence": null,
      "index": 2,
      "label": "无效",
      "label_id": null,
      "max_tokens": null,
      "needs_review": false,
      "original_token_count": null,
      "probs": null,
      "reason": "请输入评论文字，不能仅包含数字、符号、表情或链接",
      "status": "invalid",
      "truncated": false
    }
  ],
  "latency_ms": 52.74,
  "per_item_ms": 17.58,
  "summary": {
    "invalid": 1,
    "needs_review": 1,
    "negative": 1,
    "negative_ratio": 0.3333,
    "positive": 0,
    "positive_ratio": 0.0,
    "total": 3
  },
  "texts": [
    "服务很差",
    "今天去了这家店",
    "123"
  ]
}
```

- `texts` 为整理后的输入，`items` 中每条包含上述预测对象的字段和从 0 开始的 `index`。混合数组中的空项按无效记录处理。全空数组、非字符串元素或单项超长会使整批返回 400。
- `summary.total` 等于 `positive`、`negative`、`needs_review`、`invalid` 四项计数之和。`positive_ratio` 与 `negative_ratio` 分别除以总数并保留四位小数，两项之和可能小于 1。
- `latency_ms` 是整批推理耗时，`per_item_ms` 是按全部输入条数分摊的平均耗时，单位均为毫秒。

### 限制与错误

默认每批最多 64 条，单条最多 4096 个字符，模型上限 384 个 token。客户端可从 `/api/meta` 读取 `max_batch_size`、`max_text_length` 和 `max_tokens`。请求体默认最多 1 MiB，包含 JSON 编码开销。超出批量或字节限制时应拆批提交，各批 `index` 独立编号。

| HTTP 状态 | 常见原因与处理 |
|---|---|
| 400 | JSON 无效、字段错误、超出字符或条数限制。根据 `error` 修正请求 |
| 404 | API 路径不存在，检查拼写 |
| 405 | 方法错误，检查 GET 或 POST |
| 413 | 请求体太大，减少单次提交量 |
| 500 | 服务内部错误，检查运行日志 |

例如向单条接口提交 `{"text":""}` 会得到 HTTP 400 和以下响应。

```json
{"error":"字段 text 不能为空"}
```

应用返回的错误通常包含 `error` 字符串。由于服务器也可能直接拒绝请求（例如 405 或 413），客户端应先检查 HTTP 状态与 Content-Type，再解析 JSON。

## 页面统计与导出

CSV 解析、筛选和高频词计算在浏览器中完成。服务不接收整份文件，也不需要额外的关键词接口。页面合并所有批次后统计 `label_id === 0` 的完整原文，包含可能被模型截断的部分。同一条评论内相同词只计一次，按涉及评论数降序展示前 8 个词。先识别常见餐饮词组，再用浏览器的 `Intl.Segmenter` 中文分词并过滤停用词。不支持分词的浏览器仅统计预设词组。没有可用词语时不显示该区域。

点击词语可以筛选并导出对应的负面评价。高频词只代表评论中提到了该词，不能据此推断投诉原因。导出的「说明」列同时保留复核原因和截断提示。
