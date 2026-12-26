// 始终保留原始 index，用于显示行号和关联 CSV 中的其他列。
export function filterResults({ items, texts }, category, keyword, order) {
  const query = keyword.trim().toLowerCase();
  const matches = items.filter(item => {
    if (category === "positive" && item.label_id !== 1) return false;
    if (category === "negative" && item.label_id !== 0) return false;
    if (category === "review" && !item.needs_review) return false;
    if (category === "invalid" && item.status !== "invalid") return false;
    if (category === "low" && item.status !== "low_confidence") return false;
    if (category === "truncated" && !item.truncated) return false;
    return !query || texts[item.index].toLowerCase().includes(query);
  });
  if (order === "original") return matches;
  const direction = order === "asc" ? 1 : -1;
  return matches.sort((a, b) => {
    if (a.confidence == null || b.confidence == null) {
      return Number(a.confidence == null) - Number(b.confidence == null);
    }
    return direction * (a.confidence - b.confidence);
  });
}

export function truncationNote(item) {
  if (!item.truncated) return "";
  return "已截断 · 原文 " + item.original_token_count + " 个 token，模型仅处理前 " +
    item.max_tokens + " 个（含特殊标记），末尾内容未参与判断。";
}

// 将餐饮领域常见的复合词作为整体，其余文本用浏览器的中文分词器处理。
const phrases = /服务态度|上菜速度|等待时间|排队时间|食品安全|卫生状况|性价比|停车位|服务员|上菜|排队|卫生|环境|味道|价格|分量|份量|口味|菜品|服务|停车|出餐|油烟|食材|餐具|装修|噪音|外卖|配送|包装/g;
const ignored = new Set("我们 你们 他们 自己 这家 这个 那个 一家 这里 那里 这种 那种 真的 实在 一直 还是 但是 可是 而且 因为 所以 然后 就是 没有 非常 比较 特别 有点 一个 一点 一次 一下 什么 怎么 为什么 这么 那么 今天 昨天 已经 觉得 感觉 只是 不是 可以 不能 不会 再也 下次 以后 时候 之前 之后 这样 起来 结果 还有 也是 根本 直接 一般".split(" "));

export function negativeKeywords({items, texts}) {
  const segmenter = typeof Intl.Segmenter === "function"
    ? new Intl.Segmenter("zh-CN", {granularity: "word"}) : null;
  const hits = new Map();
  for (const item of items) {
    if (item.label_id !== 0) continue;
    const text = texts[item.index];
    const words = new Set(text.match(phrases));
    if (segmenter) {
      for (const {segment, isWordLike} of segmenter.segment(text.replace(phrases, " "))) {
        if (isWordLike && /^\p{Script=Han}{2,8}$/u.test(segment) && !ignored.has(segment)) {
          words.add(segment);
        }
      }
    }
    for (const word of words) {
      if (!hits.has(word)) hits.set(word, new Set());
      hits.get(word).add(item.index);
    }
  }
  return [...hits].sort((a, b) => b[1].size - a[1].size).slice(0, 8);
}
