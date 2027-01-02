"""复核固定 CSV 的标签、长度与重复情况，只输出汇总统计和柱状图。"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"
SPLITS = ("train", "dev", "test")
BOUNDS = [8, 16, 32, 64, 128, 192, 256, 320, 384]
BINS = [f"{lo + 1}-{hi}" for lo, hi in zip([0, *BOUNDS], BOUNDS)] + [f">{BOUNDS[-1]}"]


def describe(values):
    xs = sorted(values)
    n = len(xs)

    def percentile(q):
        if not n:
            return None
        position = (n - 1) * q
        lo = int(position)
        hi = min(lo + 1, n - 1)
        return round(xs[lo] + (xs[hi] - xs[lo]) * (position - lo), 2)

    counts = Counter(bisect.bisect_left(BOUNDS, x) for x in xs)
    return dict(
        n=n, min=min(xs, default=None), max=max(xs, default=None),
        mean=round(statistics.mean(xs), 2) if n else None,
        median=statistics.median(xs) if n else None,
        p90=percentile(.9), p95=percentile(.95), p99=percentile(.99),
        bins={
            name: dict(count=counts[i], percentage=round(100 * counts[i] / n, 2) if n else None)
            for i, name in enumerate(BINS)
        },
    )


def summarize(items):
    labels = Counter(r["label"] for r in items)
    return dict(
        labels={label: labels[label] for label in (0, 1)},
        characters=describe(r["characters"] for r in items),
        tokens=describe(r["tokens"] for r in items),
        short_le32_chars=sum(r["characters"] <= 32 for r in items),
        short_le64_chars=sum(r["characters"] <= 64 for r in items),
    )


def collect():
    from tokenizers import Tokenizer
    from dianping_sentiment.data import load_items
    from dianping_sentiment.training_report import normalized

    tokenizer = Tokenizer.from_file(str(ROOT / "bert-base-chinese/tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    paths = {s: DATA / f"{s}.csv" for s in SPLITS}

    def fingerprints():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}

    hashes = fingerprints()
    rows = {s: load_items(path) for s, path in paths.items()}
    rows["all"] = [r for s in SPLITS for r in rows[s]]
    for row in rows["all"]:
        row["characters"] = len(row["text"])
        row["tokens"] = len(tokenizer.encode(row["text"]).ids)

    splits = {}
    for split, items in rows.items():
        ids = [r.get("id", "").strip() for r in items]
        valid_ids = [value for value in ids if value]
        texts = [normalized(r["text"]) for r in items]
        authored = [r for r in items if r.get("dataset", "").startswith("authored_short_")]
        real = [r for r in items if r.get("dataset", "origin_real_v1") == "origin_real_v1"]
        if len(authored) + len(real) != len(items):
            raise ValueError(f"{split} 含未知来源，请先核对 dataset 字段")
        splits[split] = dict(
            share_pct=round(100 * len(items) / len(rows["all"]), 2),
            missing_ids=ids.count(""),
            duplicate_ids=len(valid_ids) - len(set(valid_ids)),
            duplicate_texts=len(texts) - len(set(texts)),
            placeholders=sum(t in {"nan", "null", "none", "na", "n/a"} for t in texts),
            no_chinese=sum(not any("\u3400" <= c <= "\u4dbf" or "\u4e00" <= c <= "\u9fff" for c in t) for t in texts),
            replacement_chars=sum("\ufffd" in t for t in texts),
            all=summarize(items), real=summarize(real), authored_short=summarize(authored),
        )

    if hashes != fingerprints():
        raise RuntimeError("统计期间 CSV 发生变化，请重新运行")
    return dict(
        character_definition="Python len(text), including punctuation, internal spaces and omission markers",
        token_definition="local bert-base-chinese tokenizer.json, includes CLS/SEP; no padding or truncation",
        unit="one review record, not punctuation-delimited sentences",
        percentile_method="linear interpolation at (n-1)*q",
        source_sha256=hashes, datasets_unchanged=True, splits=splits,
    )


def plot(result, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    for family in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Micro Hei"):
        if family in font_manager.get_font_names():
            plt.rcParams["font.family"] = family
            break
    else:
        raise RuntimeError("绘制中文图表需要安装中文字体，例如 Noto Sans CJK SC")

    output_dir.mkdir(parents=True, exist_ok=True)
    splits = result["splits"]
    ink, muted = "#172e45", "#496078"

    def format_axis(ax, title, maximum):
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=ink, pad=20)
        ax.set_ylim(0, max(1, maximum * 1.18))
        ax.set_ylabel("评论数（条）", color=muted)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color="#e4ebf2")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=muted, pad=7)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015),
                  ncols=2, frameon=False, labelcolor=ink, handlelength=1.3)

    fig, ax = plt.subplots(figsize=(10.4, 4.3), layout="constrained")
    for label, name, color, offset in [(1, "正面", "#108474", -.16), (0, "负面", "#d36341", .16)]:
        counts = [splits[s]["all"]["labels"][label] for s in SPLITS]
        bars = ax.bar([i + offset for i in range(3)], counts, width=.29,
                      color=color, label=f"{name}  {sum(counts):,} 条")
        ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4, color=ink, fontsize=11)
    names = ["训练集", "验证集", "测试集"]
    ax.set_xticks(range(3), [f"{name}  ·  {splits[s]['share_pct']:.2f}%"
                              for name, s in zip(names, SPLITS)])
    maximum = max(max(splits[s]["all"]["labels"].values()) for s in SPLITS)
    format_axis(ax, "各集合的正负标签分布", maximum)
    fig.savefig(output_dir / "label_distribution.png", dpi=160, pad_inches=.15, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.5), layout="constrained")
    groups = splits["all"]
    for ax, measure, title in zip(axes, ("characters", "tokens"),
                                  ("评论长度（字符）", "模型输入长度（token，含特殊标记）")):
        def counts_for(source):
            return [groups[source][measure]["bins"][name]["count"] for name in BINS]

        real = counts_for("real")
        total = counts_for("all")
        ax.bar(BINS, real, width=.68, color="#236583", label="真实评论")
        bars = ax.bar(BINS, counts_for("authored_short"), width=.68, bottom=real,
                      color="#e69a3c", label="AI 编写短评")
        ax.bar_label(bars, labels=[f"{n:,}" for n in total], padding=3, color=ink, fontsize=10)
        format_axis(ax, title, max(total))
    fig.savefig(output_dir / "review_length_distribution.png", dpi=160,
                pad_inches=.15, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA, help="两张柱状图的输出目录")
    args = parser.parse_args()
    result = collect()
    plot(result, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
