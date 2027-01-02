import { truncationNote } from "./results.js";

// 逐字段解析，保留引号内的换行、逗号和双引号。
export function parseReviews(source, maxChars) {
  const text = source.replace(/^\uFEFF/, "");
  const rows = [];
  let row = [], field = "", quoted = false, closed = false;
  for (let i = 0; i <= text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === undefined) throw new Error("CSV 引号未闭合");
      if (ch !== '"') field += ch;
      else if (text[i + 1] === '"') { field += '"'; i++; }
      else { quoted = false; closed = true; }
    } else if (ch === "," || ch === "\n" || ch === "\r" || ch === undefined) {
      if (ch !== "," && !row.length && !field && !closed) continue;
      row.push(field);
      field = "";
      closed = false;
      if (ch !== ",") {
        rows.push(row);
        row = [];
        if (ch === "\r" && text[i + 1] === "\n") i++;
      }
    } else if (closed || (ch === '"' && field)) {
      throw new Error("CSV 第 " + (rows.length + 1) + " 条记录的引号格式有误");
    } else if (ch === '"') quoted = true;
    else field += ch;
  }

  const header = rows.shift() || [];
  const names = header.map(name => name.trim().toLowerCase());
  const column = names.indexOf("review");
  if (column < 0 || column !== names.lastIndexOf("review")) {
    throw new Error("表头须包含唯一的 review 列，请参考示例模板");
  }
  if (!rows.length) throw new Error("文件中没有评论");
  const texts = rows.map((fields, index) => {
    const prefix = "第 " + (index + 1) + " 条数据";
    if (fields.length !== header.length) throw new Error(prefix + "的列数与表头不一致");
    const review = fields[column].trim();
    if (!review) throw new Error(prefix + "的 review 为空");
    if ([...review].length > maxChars) throw new Error(prefix + "超过 " + maxChars + " 字符");
    return review;
  });
  return { header, rows, texts };
}

export function encodeCsv(rows) {
  function cell(value) {
    let text = String(value);
    // 防止表格软件把外部输入解释为公式。
    if (/^\s*[=+@\-＝＋＠－]|^[\t\r\n]/u.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  }
  return "\uFEFF" + rows.map(row => row.map(cell).join(",")).join("\r\n") + "\r\n";
}

export function templateCsv() {
  return encodeCsv([
    ["id", "review"],
    ["1", "店面不大，现包的虾饺倒是鲜得很，下次还会来"],
    ["2", "上菜真够快的，隔壁桌都吃完了我的汤还没来"],
    ["3", "服务态度很差，问个菜名都嫌我烦"],
    ["4", "中午点了一份牛肉面"],
    ["5", "服务态度很好，给孩子准备了小碗和勺子"],
    ["6", "上菜太慢，等到米饭凉了才端来第一道菜"],
    ["7", "服务态度冷淡，催了三次才拿到菜单"],
    ["8", "12345"],
  ]);
}

export function resultCsv(file, items) {
  const header = [...file.header];
  for (const name of ["情感标签", "置信度", "说明"]) {
    let column = name;
    for (let n = 2; header.includes(column); n++) column = name + "_" + n;
    header.push(column);
  }
  return encodeCsv([header, ...items.map(item =>
    [...file.rows[item.index], item.label, item.confidence ?? "",
      [item.reason, truncationNote(item)].filter(Boolean).join(" ")])]);
}

export async function analyzeReviews(texts, batchSize, predict, progress) {
  const items = [];
  let latency = 0;
  for (let start = 0; start < texts.length; start += batchSize) {
    const batch = texts.slice(start, start + batchSize);
    const data = await predict(batch);
    if (data.items.length !== batch.length || data.items.some((it, i) => it.index !== i)) {
      throw new Error("返回结果与输入行不匹配，请重新分析");
    }
    for (const item of data.items) items.push({ ...item, index: items.length });
    latency += data.latency_ms;
    progress(items.length);
  }
  const total = items.length;
  const negative = items.filter(it => it.label_id === 0).length;
  const needs_review = items.filter(it => it.needs_review).length;
  const invalid = items.filter(it => it.status === "invalid").length;
  const positive = items.filter(it => it.label_id === 1).length;
  return {
    texts, items, per_item_ms: latency / total,
    summary: { total, positive, negative, needs_review, invalid,
      positive_ratio: positive / total, negative_ratio: negative / total },
  };
}
