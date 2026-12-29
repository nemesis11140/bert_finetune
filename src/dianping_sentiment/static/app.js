/* 大众点评客户评价情感分析 —— 页面交互
   纯原生 JS：切页签、调 API、渲染结果。没有构建步骤，改完刷新即可。 */

import { parseReviews, encodeCsv, resultCsv, analyzeReviews } from "./csv.js";
import { filterResults, negativeKeywords, truncationNote } from "./results.js";

const $ = (sel) => document.querySelector(sel);

const POS_LABEL = "正面";
const NEG_LABEL = "负面";
const MAX_BATCH = Number(document.body.dataset.maxBatch);
const MAX_TEXT_LENGTH = Number(document.body.dataset.maxTextLength);

/* ---------- 工具 ---------- */

const escapeHtml = (s) =>
  String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const pct = (v) => `${(v * 100).toFixed(1)}%`;

const polarityClass = (label) => (label === POS_LABEL ? "is-pos" : label === NEG_LABEL ? "is-neg" : "is-review");

async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.error || `请求失败（HTTP ${resp.status}）`);
  return data;
}

function setHint(el, message, isError = false) {
  el.textContent = message;
  el.classList.toggle("is-error", isError);
}

/* 按钮加载态：禁用 + 转圈 + 文案切换 */
async function withLoading(btn, loadingText, fn) {
  const original = btn.innerHTML;
  btn.disabled = true;
  const tabs = document.querySelectorAll(".tab");
  tabs.forEach(tab => tab.disabled = true);
  btn.innerHTML = `<span class="loading"></span>${loadingText}`;
  try {
    return await fn();
  } finally {
    btn.disabled = false;
    tabs.forEach(tab => tab.disabled = false);
    btn.innerHTML = original;
  }
}

function clearResult() {
  const box = $("#result");
  box.hidden = true;
  box.replaceChildren();
}

function showError(message) {
  const box = $("#result");
  box.hidden = false;
  box.className = "result";
  box.innerHTML = `<div class="error-box">⚠️ ${escapeHtml(message)}</div>`;
}

/* ---------- 渲染：单条 ---------- */

function truncationWarning(item) {
  return item.truncated ? `<p class="review-note">${escapeHtml(truncationNote(item))}</p>` : "";
}

function renderSingle(data) {
  const p = data.prediction;
  if (p.needs_review) {
    const box = $("#result");
    box.hidden = false;
    box.className = "result";
    box.innerHTML = `
      <div class="verdict">
        <div class="verdict-head">
          <span class="verdict-label is-review">待复核</span>
          ${p.confidence == null ? "" : `<span class="verdict-meta">最高类别概率 ${pct(p.confidence)}</span>`}
        </div>
        <p class="review-note">${escapeHtml(p.reason)}</p>
        ${truncationWarning(p)}
      </div>`;
    return;
  }
  const cls = polarityClass(p.label);
  const bars = Object.entries(p.probs)
    .map(([name, value]) => `
      <div class="bar-row">
        <span class="bar-name">${escapeHtml(name)}</span>
        <span class="bar-track"><span class="bar-fill ${polarityClass(name)}" style="width:${(value * 100).toFixed(1)}%"></span></span>
        <span class="bar-value">${pct(value)}</span>
      </div>`)
    .join("");

  const box = $("#result");
  box.hidden = false;
  box.className = "result";
  box.innerHTML = `
    <div class="verdict">
      <div class="verdict-head">
        <span class="verdict-label ${cls}">${p.label === POS_LABEL ? "😄" : "😞"} ${escapeHtml(p.label)}</span>
        <div class="verdict-meta">
          置信度 <b>${pct(p.confidence)}</b><br>
          推理耗时 <b>${data.latency_ms.toFixed(1)} ms</b>
        </div>
      </div>
      <div class="bars">${bars}</div>
      ${truncationWarning(p)}
    </div>`;
}

/* ---------- 渲染：批量 ---------- */

function renderBatch(data, file, filename = "评论分析.csv") {
  const s = data.summary;
  const truncated = data.items.filter(it => it.truncated).length;
  const keywords = negativeKeywords(data);
  const keywordCard = keywords.length ? `
    <section class="keyword-card" aria-label="负面评价高频词">
      <strong>负面评价高频词</strong>
      <div class="keyword-list">
        ${keywords.map(([word, hits], i) => `
          <button data-keyword="${i}" aria-pressed="false">
            ${escapeHtml(word)} <b>${hits.size} 条</b>
            <span style="width:${100 * hits.size / keywords[0][1].size}%"></span>
          </button>`).join("")}
      </div>
      <div class="hint">按整批负面评论原文统计，每条评论中相同词只计一次。点击查看相关评论，词语本身不代表投诉原因。</div>
    </section>` : "";
  const renderRow = (it) => `
      <tr>
        <td class="col-index">${it.index + 1}</td>
        <td>${escapeHtml(data.texts[it.index])}
          ${truncationWarning(it)}
          ${it.reason ? `<div class="review-note">${escapeHtml(it.reason)}</div>` : ""}
        </td>
        <td class="col-label"><span class="tag ${polarityClass(it.label)}">${escapeHtml(it.label)}</span></td>
        <td class="col-conf">${it.confidence == null ? "—" : pct(it.confidence)}</td>
      </tr>`;

  const box = $("#result");
  box.hidden = false;
  box.className = "result";
  box.innerHTML = `
    <div class="stat-grid">
      <div class="stat"><div class="stat-value">${s.total}</div><div class="stat-label">总条数</div></div>
      <div class="stat"><div class="stat-value is-pos">${s.positive}</div><div class="stat-label">正面</div></div>
      <div class="stat"><div class="stat-value is-neg">${s.negative}</div><div class="stat-label">负面</div></div>
      <div class="stat"><div class="stat-value">${data.per_item_ms.toFixed(1)}<span style="font-size:14px"> ms</span></div><div class="stat-label">单条均摊耗时</div></div>
    </div>
    ${s.needs_review || s.invalid ? `<p class="review-note">待复核 ${s.needs_review} 条 · 无效 ${s.invalid} 条（灰色部分）。占比按全部输入计算。</p>` : ""}
    <div class="ratio-bar">
      <div class="ratio-pos" style="width:${(s.positive_ratio * 100).toFixed(1)}%">${s.positive ? `正面 ${pct(s.positive_ratio)}` : ""}</div>
      <div class="ratio-neg" style="width:${(s.negative_ratio * 100).toFixed(1)}%">${s.negative ? `负面 ${pct(s.negative_ratio)}` : ""}</div>
    </div>
    ${keywordCard}
    <div class="table-card">
      <div class="result-tools">
        <div class="filter-options" role="group" aria-label="筛选分析结果">
          <button data-filter="all">全部 ${s.total}</button>
          <button data-filter="positive">正面 ${s.positive}</button>
          <button data-filter="negative">负面 ${s.negative}</button>
          <button data-filter="review">待复核 ${s.needs_review}</button>
          <button data-filter="low">低置信度 ${data.items.filter(it => it.status === "low_confidence").length}</button>
          ${truncated ? `<button data-filter="truncated">已截断 ${truncated}</button>` : ""}
          <button data-filter="invalid">无效 ${s.invalid}</button>
        </div>
        <div class="result-controls">
          <input id="result-search" type="search" placeholder="搜索评价内容" aria-label="搜索评价内容">
          <select id="result-sort" aria-label="结果排序">
            <option value="original">原始顺序</option>
            <option value="asc">置信度从低到高</option>
            <option value="desc">置信度从高到低</option>
          </select>
          <button class="btn-ghost" id="reset-results">重置</button>
          <button class="btn-primary" id="export-csv"></button>
        </div>
        <div class="result-controls">
          <span class="hint" id="result-count" role="status"></span>
          <div id="result-pages">
            <button class="btn-ghost" id="prev-page">上一页</button>
            <button class="btn-ghost" id="next-page">下一页</button>
          </div>
        </div>
      </div>
      <div class="result-scroll">
        <table>
          <thead><tr><th>原序号</th><th>评价内容</th><th>情感</th><th style="text-align:right">置信度</th></tr></thead>
          <tbody id="result-rows"></tbody>
        </table>
      </div>
    </div>`;

  const search = $("#result-search");
  const order = $("#result-sort");
  const filters = box.querySelectorAll("[data-filter]");
  const download = $("#export-csv");
  const pageSize = 100;
  const wordButtons = box.querySelectorAll("[data-keyword]");
  let keywordIndex = null;
  let category = "all";
  let matches = [];
  let start = 0;

  function showPage() {
    const end = Math.min(start + pageSize, matches.length);
    $("#result-rows").innerHTML = matches.slice(start, end).map(renderRow).join("") ||
      '<tr><td colspan="4" class="empty-results">没有符合条件的评价，试试其他关键词或重置筛选。</td></tr>';
    $("#result-count").textContent = `匹配 ${matches.length} / ${s.total} 条` +
      (matches.length > pageSize ? ` · 当前显示 ${start + 1}–${end} 条` : "");
    $("#result-pages").hidden = matches.length <= pageSize;
    $("#prev-page").disabled = start === 0;
    $("#next-page").disabled = end === matches.length;
  }

  function refresh() {
    filters.forEach(btn => btn.setAttribute("aria-pressed", String(btn.dataset.filter === category)));
    wordButtons.forEach((btn, i) => btn.setAttribute("aria-pressed", String(i === keywordIndex)));
    matches = filterResults(data, category, search.value, order.value);
    if (keywordIndex !== null) {
      const hits = keywords[keywordIndex][1];
      matches = matches.filter(item => hits.has(item.index));
    }
    start = 0;
    download.disabled = matches.length === 0;
    download.textContent = `导出${matches.length === s.total ? "全部" : "筛选"}结果 CSV（${matches.length} 条）`;
    showPage();
  }

  wordButtons.forEach((btn, i) => btn.addEventListener("click", () => {
    keywordIndex = keywordIndex === i ? null : i;
    category = "negative";
    search.value = "";
    refresh();
  }));
  filters.forEach(btn => btn.addEventListener("click", () => {
    keywordIndex = null;
    category = btn.dataset.filter;
    refresh();
  }));
  search.addEventListener("input", refresh);
  order.addEventListener("change", refresh);
  $("#reset-results").addEventListener("click", () => {
    search.value = "";
    order.value = "original";
    category = "all";
    keywordIndex = null;
    refresh();
  });
  $("#prev-page").addEventListener("click", () => { start -= pageSize; showPage(); });
  $("#next-page").addEventListener("click", () => { start += pageSize; showPage(); });
  download.addEventListener("click", () => {
    const source = file || { header: ["review"], rows: data.texts.map(t => [t]) };
    const name = matches.length === s.total ? filename : filename.replace(/\.csv$/i, "_筛选.csv");
    downloadCsv(name, resultCsv(source, matches));
  });
  refresh();
}

function downloadCsv(name, content) {
  const url = URL.createObjectURL(new Blob([content], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function bindCsv() {
  const input = $("#csv-file");
  const run = $("#csv-run");
  const status = $("#csv-status");
  const progress = $("#csv-progress");
  let file;
  $("#csv-template").addEventListener("click", () => {
    downloadCsv("评论模板.csv", encodeCsv([
      ["id", "review"], ["1", "菜品新鲜，服务周到"], ["2", "等了很久也没上菜"],
    ]));
  });
  input.addEventListener("change", async () => {
    const source = input.files[0];
    file = null;
    run.disabled = true;
    progress.hidden = true;
    clearResult();
    if (!source) return setHint(status, "请选择 CSV 文件");
    input.disabled = true;
    setHint(status, "正在读取文件…");
    try {
      const bytes = await source.arrayBuffer();
      const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
      file = parseReviews(text, MAX_TEXT_LENGTH);
      setHint(status, `已读取 ${file.texts.length} 条评论，分 ${Math.ceil(file.texts.length / MAX_BATCH)} 批分析`);
      run.disabled = false;
    } catch (err) {
      setHint(status, err instanceof TypeError ? "请将文件另存为 UTF-8 编码的 CSV" : err.message, true);
      input.value = "";
    } finally {
      input.disabled = false;
    }
  });
  run.addEventListener("click", () => withLoading(run, "分析中…", async () => {
    input.disabled = true;
    clearResult();
    progress.max = file.texts.length;
    progress.hidden = false;
    const update = count => {
      progress.value = count;
      setHint(status, `已分析 ${count} / ${file.texts.length} 条`);
    };
    update(0);
    try {
      const data = await analyzeReviews(file.texts, MAX_BATCH,
        texts => postJSON("/api/predict_batch", { texts }), update);
      renderBatch(data, file, input.files[0].name.replace(/\.csv$/i, "") + "_分析结果.csv");
    } catch (err) {
      setHint(status, `第 ${progress.value + 1} 条起的批次分析失败，${err.message}`, true);
    } finally {
      input.disabled = false;
    }
  }));
}

/* ---------- 事件绑定 ---------- */

function bindTabs() {
  const tabs = document.querySelectorAll(".tab");
  const initialResult = $("#result");
  tabs.forEach((tab) => {
    // 每个页签保留自己的结果节点和事件。只挂载当前节点，避免表格控件 ID 冲突。
    const result = tab.classList.contains("is-active") ? initialResult : initialResult.cloneNode(false);
    tab.addEventListener("click", () => {
      if (tab.classList.contains("is-active")) return;
      tabs.forEach((t) => t.classList.toggle("is-active", t === tab));
      document.querySelectorAll(".panel").forEach((p) => {
        p.classList.toggle("is-active", p.id === `panel-${tab.dataset.tab}`);
      });
      $("#result").replaceWith(result);
    });
  });
}

function bindSingle() {
  const input = $("#input-single");
  const hint = $("#hint-single");

  input.addEventListener("input", clearResult);
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      clearResult();
      input.value = chip.dataset.sample;
      input.focus();
      setHint(hint, "");
    });
  });

  $("#btn-single").addEventListener("click", () => {
    const text = input.value.trim();
    if (!text) return setHint(hint, "请先输入要分析的评论文本", true);
    if (text.length > MAX_TEXT_LENGTH) return setHint(hint, `单条文本最多 ${MAX_TEXT_LENGTH} 字符`, true);
    setHint(hint, "");
    withLoading($("#btn-single"), "分析中…", async () => {
      try {
        const data = await postJSON("/api/predict", { text });
        if (input.value.trim() === text) renderSingle(data);
      } catch (err) {
        if (input.value.trim() === text) showError(err.message);
      }
    });
  });

  // Ctrl/Cmd + Enter 快捷提交
  input.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") $("#btn-single").click();
  });
}

function bindBatch() {
  const input = $("#input-batch");
  const hint = $("#hint-batch");

  const countLines = () => input.value.split("\n").map((s) => s.trim()).filter(Boolean).length;

  const refresh = () => {
    const n = countLines();
    setHint(hint, `已输入 ${n} 条${n > MAX_BATCH ? `（超出上限 ${MAX_BATCH} 条）` : ""}`, n > MAX_BATCH);
  };
  input.addEventListener("input", () => {
    refresh();
    clearResult();
  });

  $("#btn-clear").addEventListener("click", () => {
    input.value = "";
    refresh();
    clearResult();
  });

  $("#btn-batch").addEventListener("click", () => {
    const lines = input.value.split("\n").map((s) => s.trim()).filter(Boolean);
    if (!lines.length) return setHint(hint, "请先粘贴要分析的评论，每行一条", true);
    if (lines.length > MAX_BATCH) return setHint(hint, `一次最多 ${MAX_BATCH} 条`, true);
    if (lines.some((text) => text.length > MAX_TEXT_LENGTH)) return setHint(hint, `单条文本最多 ${MAX_TEXT_LENGTH} 字符`, true);
    setHint(hint, `已输入 ${lines.length} 条`);
    withLoading($("#btn-batch"), "分析中…", async () => {
      input.disabled = $("#btn-clear").disabled = true;
      clearResult();
      try {
        renderBatch(await postJSON("/api/predict_batch", { texts: lines }));
      } catch (err) {
        showError(err.message);
      } finally {
        input.disabled = $("#btn-clear").disabled = false;
      }
    });
  });

  refresh();
}

/* 顶栏展示当前生效的模型（只读，页面不提供切换） */
async function loadMeta() {
  try {
    const response = await fetch("/api/meta");
    if (!response.ok) throw new Error("模型信息不可用");
    const meta = await response.json();
    $("#model-badge-text").textContent = `${meta.model} · ${meta.device}`;
    $("#model-badge").title = `模型版本 ${meta.model_version}｜最多 ${meta.max_tokens} tokens`;
  } catch {
    $("#model-badge-text").textContent = "模型信息不可用";
    document.querySelector(".model-badge .dot").style.background = "#ffd0d0";
  }
}

bindTabs();
bindSingle();
bindBatch();
bindCsv();
loadMeta();
