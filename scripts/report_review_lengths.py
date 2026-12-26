"""Describe cleaned review lengths without changing datasets or resuming training."""
from __future__ import annotations

import bisect
import collections
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
DATA = ROOT / 'data'
DOCS = ROOT / 'docs'
BOUNDS = [8, 16, 32, 64, 128, 192, 256, 320, 384]
BINS = ['1-8', '9-16', '17-32', '33-64', '65-128', '129-192', '193-256', '257-320', '321-384', '>384']


def describe(values):
    xs = sorted(values)
    def percentile(q):
        position = (len(xs)-1)*q
        lo = int(position)
        hi = min(lo+1, len(xs)-1)
        return round(xs[lo]+(xs[hi]-xs[lo])*(position-lo), 2)
    counts = collections.Counter(bisect.bisect_left(BOUNDS, n) for n in values)
    return dict(n=len(values), min=min(values), mean=round(statistics.mean(values), 2),
                median=statistics.median(values), p90=percentile(.9), p95=percentile(.95),
                p99=percentile(.99), max=max(values),
                bins={name:dict(count=counts[i],percentage=round(counts[i]/len(values)*100,2))
                      for i,name in enumerate(BINS)})


def main():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(ROOT/'bert-base-chinese/tokenizer.json'))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    from dianping_sentiment.data import load_items
    paths=[DATA/f'{s}.csv' for s in ('train','dev','test')]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    rows={s:load_items(DATA/f'{s}.csv') for s in ('train','dev','test')}
    for items in rows.values():
        for r in items:
            r['characters']=len(r['text'])
            r['tokens']=len(tokenizer.encode(r['text']).ids)
    rows['all']=sum((rows[s] for s in ('train','dev','test')),[])
    result=dict(character_definition='Python len(text), including punctuation, internal spaces and omission markers',
                token_definition='local bert-base-chinese tokenizer.json, includes CLS/SEP; no padding or truncation',
                unit='one review record, not punctuation-delimited sentences',
                percentile_method='linear interpolation at (n-1)*q',source_sha256=hashes,splits={})
    for split,items in rows.items():
        summary={}
        for source,selected in [('all',items),('real',[r for r in items if r['dataset']=='origin_real_v1']),
                                ('authored_short',[r for r in items if r['dataset'].startswith('authored_short_')])]:
            summary[source]=dict(labels=dict(collections.Counter(r['label'] for r in selected)),
                characters=describe([r['characters'] for r in selected]),tokens=describe([r['tokens'] for r in selected]),
                short_le32_chars=sum(r['characters']<=32 for r in selected),
                short_le64_chars=sum(r['characters']<=64 for r in selected))
        result['splits'][split]=summary
    assert hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    result['datasets_unchanged']=True
    plot(result)
    report(result)
    print(json.dumps(result['splits'],ensure_ascii=False,indent=2))


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        from matplotlib import font_manager
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    colors={'train':'#287f97','dev':'#c18432','test':'#8b699a'}
    titles={'characters':'字符长度','tokens':'BERT token 长度（含特殊 token）'}
    fig,axes=plt.subplots(2,2,figsize=(15,8),layout='constrained')
    for row,source in enumerate(('all','real')):
        for col,measure in enumerate(('characters','tokens')):
            ax=axes[row,col]
            for j,split in enumerate(('train','dev','test')):
                stat=result['splits'][split][source][measure]
                ax.bar([i+(j-1)*.25 for i in range(len(BINS))],
                       [stat['bins'][name]['percentage'] for name in BINS],width=.25,
                       label=f'{split} (n={stat["n"]:,})',color=colors[split])
            ax.set_xticks(range(len(BINS)),BINS,rotation=35,ha='right')
            ax.set_ylabel('占各集合样本比例 (%)')
            ax.set_title(('全部样本' if source=='all' else '仅真实评论')+' · '+titles[measure],fontsize=12)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            ax.legend(fontsize=9)
    fig.suptitle('清洗后评论长度分布',fontsize=18)
    fig.savefig(DOCS/'review_length_distribution.png',dpi=160)
    plt.close(fig)


def report(result):
    lines=['# 清洗后评论长度统计','',
           '统计单位为一条评论，并非按标点拆分后的单句。字符数包含标点、内部空格及抽取省略标记；token 长度包含 [CLS]/[SEP]，统计时不补齐、不截断。',
           '统计基于当前 data/train.csv、dev.csv、test.csv，数据文件未改动。','',
           '| 集合 | n | 字符均值 | 字符中位数 | 字符P90 | 字符P95 | 字符范围 | token均值 | token中位数 | tokenP95 | token范围 |',
           '|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|']
    for split,groups in result['splits'].items():
        c=groups['all']['characters'];t=groups['all']['tokens']
        lines.append(f'| {split} | {c["n"]} | {c["mean"]} | {c["median"]} | {c["p90"]} | {c["p95"]} | {c["min"]}–{c["max"]} | {t["mean"]} | {t["median"]} | {t["p95"]} | {t["min"]}–{t["max"]} |')
    for measure,title in [('characters','字符'),('tokens','token')]:
        lines+=['',f'## {title}长度分布','', '| 区间 | train | dev | test | 合计 |','|---|---:|---:|---:|---:|']
        for name in BINS:
            cells=[]
            for split in result['splits']:
                b=result['splits'][split]['all'][measure]['bins'][name]
                cells.append(f'{b["count"]} ({b["percentage"]:.2f}%)')
            lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines+=['','## 真实评论与编写短评','',
            '| 集合 | 来源 | n | 字符均值 | 字符中位数 | ≤32字符 | ≤64字符 | token均值 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for split,groups in result['splits'].items():
        for source in ('real','authored_short'):
            g=groups[source];c=g['characters']
            lines.append(f'| {split} | {source} | {c["n"]} | {c["mean"]} | {c["median"]} | {g["short_le32_chars"]} | {g["short_le64_chars"]} | {g["tokens"]["mean"]} |')
    all_stats=result['splits']['all']['all']
    lines+=['','![评论长度分布](review_length_distribution.png)','',
        f'共 {all_stats["characters"]["n"]} 条；最长 {all_stats["characters"]["max"]} 字符、{all_stats["tokens"]["max"]} token。当前 max_len=384 下，没有因 token 长度超限而必须截断的样本。',
        '字符数和 token 数不能混用；例如非中文字符和省略标记可能采用不同的切分方式。',
        '≤32字符包含原有AI编写短评，也包含清洗后变短的真实评论，应按来源分别解读。',
        '分位数采用线性插值。',
        '本次未启动或恢复训练。','']
    (DOCS/'review_length_report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    import sys
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    main()
