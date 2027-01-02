import { test } from "node:test";
import assert from "node:assert/strict";
import { filterResults, negativeKeywords, truncationNote } from "../src/dianping_sentiment/static/results.js";
import { parseReviews, encodeCsv, templateCsv, analyzeReviews, resultCsv } from "../src/dianping_sentiment/static/csv.js";

test("downloadable template imports the eight demo reviews in order", () => {
  const file = parseReviews(templateCsv(), 4096);
  assert.deepEqual(file.header, ["id", "review"]);
  assert.deepEqual(file.rows.map(row => row[0]), ["1", "2", "3", "4", "5", "6", "7", "8"]);
  assert.match(file.texts[2], /服务态度/);
  assert.match(file.texts[6], /服务态度/);
  assert.equal(file.texts[7], "12345");
});

test("CSV preserves IDs, quoted fields and order across batches", async () => {
  const file = parseReviews('\uFEFFid,review,置信度\r\n01,"好吃, ""赞""",a\r\n\r\n02,"太慢\r\n失望",b\r\n03,好,c', 20);
  assert.deepEqual(file.texts, ['好吃, "赞"', "太慢\r\n失望", "好"]);
  const progress = [];
  const result = await analyzeReviews(file.texts, 2, async texts => ({
    latency_ms: texts.length * 10,
    items: texts.map((text, index) => ({
      index, label_id: Number(text.startsWith("好")), label: text.startsWith("好") ? "正面" : "负面", confidence: 0.92,
    })),
  }), n => progress.push(n));
  assert.deepEqual(progress, [2, 3]);
  assert.deepEqual(result.items.map(it => it.index), [0, 1, 2]);
  assert.equal(result.summary.positive, 2);
  assert.equal(result.per_item_ms, 10);
  const output = parseReviews(resultCsv(file, result.items), 20);
  assert.deepEqual(output.header, ["id", "review", "置信度", "情感标签", "置信度_2", "说明"]);
  assert.deepEqual(output.rows.map(row => row.slice(0, 3)), file.rows);
  assert.deepEqual(output.rows[1].slice(-3), ["负面", "0.92", ""]);
});

test("reject malformed input and misaligned responses", async () => {
  for (const source of ["", "id\n1", "review,review\na,b", "review\n", "id,review\n1, ",
    "review\na,b", 'review\n"a', 'review\n"a"b', "review\nabcd"]) {
    assert.throws(() => parseReviews(source, 3));
  }
  await assert.rejects(analyzeReviews(["a"], 1, async () => ({ items: [] }), () => {}), /不匹配/);
});

test("export guards spreadsheet formulas and includes a BOM", () => {
  assert.equal(encodeCsv([[" =1+2", "@a", "普通文本"]]), '\uFEFF"\' =1+2","\'@a","普通文本"\r\n');
});

test("unclassified rows keep their reason and never count as negative", async () => {
  const file = parseReviews("review\n今天去了这家店\n123\n还行吧", 20);
  const result = await analyzeReviews(file.texts, 3, async () => ({
    items: [
      { index: 0, label: "待复核", label_id: null, needs_review: true, confidence: null, reason: "客观陈述" },
      { index: 1, label: "无效", label_id: null, status: "invalid", confidence: null, reason: "纯数字" },
      { index: 2, label: "待复核", label_id: null, needs_review: true, confidence: .6, reason: "置信度低" },
    ], latency_ms: 1,
  }), () => {});
  assert.equal(result.summary.negative, 0);
  assert.equal(result.summary.needs_review, 2);
  assert.equal(result.summary.invalid, 1);
  const csv = parseReviews(resultCsv(file, result.items), 20);
  assert.deepEqual(csv.rows[0], ["今天去了这家店", "待复核", "", "客观陈述"]);
});
test("filter across pages, sort and export by original row index", () => {
  const texts = Array.from({length: 505}, (_, i) => i >= 500 ? "VIP 服务" : "其他");
  const items = texts.map((_, index) => ({index, label_id: 0, label: "负面", confidence: .9}));
  items[503].confidence = .99;
  items[504].label_id = 1;
  const data = {texts, items};
  const filtered = filterResults(data, "negative", " vip ", "desc");
  assert.deepEqual(filtered.map(x => x.index), [503, 500, 501, 502]);
  assert.deepEqual(filterResults(data, "positive", "", "original").map(x => x.index), [504]);
  assert.equal(filterResults(data, "all", "不存在", "asc").length, 0);
  assert.deepEqual(filterResults(data, "all", "", "original"), items);
  const file = { header: ["id", "review"], rows: texts.map((t,i) => [String(i),t]) };
  const csv = parseReviews(resultCsv(file, filtered), 100);
  assert.deepEqual(csv.rows.map(row => row[0]), ["503", "500", "501", "502"]);
  assert.equal(csv.rows[0][3], "0.99");
});

test("review subsets and missing confidence in both sort directions", () => {
  const items = ["unclear", "invalid", "classified", "low_confidence"].map((status, index) =>
    ({index, status, needs_review: index === 0 || index === 3, confidence: [null,null,.96,.6][index]}));
  const indices = (category, order) => filterResults({items}, category, "", order).map(it => it.index);
  assert.deepEqual(indices("review", "asc"), [3, 0]);
  assert.deepEqual(indices("low", "original"), [3]);
  assert.deepEqual(indices("invalid", "original"), [1]);
  assert.deepEqual(indices("all", "desc"), [2, 3, 0, 1]);
  assert.deepEqual(indices("all", "asc"), [3, 2, 0, 1]);
});
test("negative keywords count unique reviews across batches", () => {
  const texts = ["服务态度很差，服务态度太差", "服务态度差，上菜慢", "服务态度很好", "服务态度"];
  const items = [0, 0, 1, null].map((label_id, index) => ({index, label_id}));
  const keywords = new Map(negativeKeywords({texts, items}));
  assert.deepEqual([...keywords.get("服务态度")], [0, 1]);
  assert.deepEqual([...keywords.get("上菜")], [1]);
  assert.equal(keywords.has("服务"), false);
  assert.deepEqual(negativeKeywords({texts, items: items.slice(2)}), []);
});

test("truncation stays visible on review and filtered CSV export", () => {
  const file = parseReviews("review\n好吃\n" + "好".repeat(400), 4096);
  const items = [{index: 0, truncated: false}, {index: 1, label: "待复核", reason: "需要复核",
    truncated: true, original_token_count: 402, max_tokens: 384}];
  const matched = filterResults({items}, "truncated", "", "original");
  assert.deepEqual(matched, [items[1]]);
  assert.equal(truncationNote(items[0]), "");
  assert.match(resultCsv(file, matched), /需要复核.*已截断.*402.*384/);
});
