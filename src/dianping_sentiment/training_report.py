"""Train on the configured CSV data and evaluate real reviews and authored short reviews."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata

from .config import DEFAULT_CONFIG, PROJECT_ROOT as ROOT

OUTPUT = ROOT / 'data'
TAG = 'authored_short_v2'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold()


def scores(y, prob):
    import numpy as np
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
        recall_score, roc_auc_score, average_precision_score, log_loss, confusion_matrix, classification_report)
    y=np.asarray(y); p=np.asarray(prob); pred=(p>.5).astype(int)
    both_classes = len(np.unique(y)) == 2
    return dict(n=len(y), accuracy=accuracy_score(y,pred), balanced_accuracy=balanced_accuracy_score(y,pred),
        precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0), macro_f1=f1_score(y,pred,average='macro',zero_division=0),
        roc_auc=roc_auc_score(y,p) if both_classes else None,
        average_precision=average_precision_score(y,p) if both_classes else None, log_loss=log_loss(y,p,labels=[0,1]),
        confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist(),
        classification_report=classification_report(y,pred,labels=[0,1],target_names=['negative','positive'],output_dict=True,zero_division=0))


def evaluate(run_dir, model_dir, data_root=OUTPUT, max_len=384, expected_data_hashes=None):
    import torch
    from safetensors import safe_open
    from dianping_sentiment.model import SentimentPredictor
    predictor = SentimentPredictor(model_dir, max_len=max_len, num_threads=8)
    results = {'max_len': max_len}
    expected_data_hashes = expected_data_hashes or {str(data_root/f'{s}.csv'):sha(data_root/f'{s}.csv') for s in ('train','dev','test')}
    from dianping_sentiment.data import load_items
    data_dir = data_root
    for split in ('train', 'dev', 'test'):
        items=load_items(data_dir / f'{split}.csv')
        predictions=[None]*len(items); start=time.perf_counter()
        order=sorted(range(len(items)),key=lambda i:len(items[i]['text']))
        for i in range(0,len(items),8):
            indices=order[i:i+8]
            batch=[items[j] for j in indices]
            pred=predictor.predict([r['text'] for r in batch])
            for j,r,p in zip(indices,batch,pred.items):
                predictions[j]=dict(r,p_positive=p.probs['正面'],pred_label=p.label_id)
            if i%160==0: print(f'EVALUATE {split}: {min(i+8,len(items))}/{len(items)}',flush=True)
        save(run_dir/f'{split}_predictions.json',predictions)
        slices = {}
        for name, subset in [('all',predictions),('real', [r for r in predictions if not r.get('dataset','').startswith(TAG)]),
                              ('authored_short', [r for r in predictions if r.get('dataset','').startswith(TAG)])]:
            if not subset:
                continue
            slices[name]=scores([r['label'] for r in subset],[r['p_positive'] for r in subset])
        results[split]=dict(metrics=slices, wall_seconds=time.perf_counter()-start)
        print(split,json.dumps(results[split],ensure_ascii=False),flush=True)
    states=[read(p) for p in run_dir.glob('checkpoint-*/trainer_state.json')]
    best=max(states,key=lambda s:s['global_step'])['best_model_checkpoint']
    best_path=ROOT/Path(best)
    with safe_open(str(model_dir/'model.safetensors'),framework='pt',device='cpu') as a, safe_open(str(best_path/'model.safetensors'),framework='pt',device='cpu') as b:
        assert set(a.keys())==set(b.keys()) and all(torch.equal(a.get_tensor(k),b.get_tensor(k)) for k in a.keys())
    best_f1=max(h['eval_f1'] for h in read(run_dir/'metrics.json') if 'eval_f1' in h)
    assert abs(results['dev']['metrics']['all']['f1']-best_f1)<1e-10
    results['verification']=dict(export_matches_best_checkpoint=True, dev_f1_matches_training=True,
        source_files_unchanged=all(sha(Path(p))==h for p,h in expected_data_hashes.items()))
    assert results['verification']['source_files_unchanged']
    save(run_dir/'evaluation_summary.json',results)
    report(run_dir,model_dir,results)
    return results


def report(run_dir, model_dir, results):
    history=read(run_dir/'metrics.json')
    counts=[]
    for split,title in [('train','训练'),('dev','验证'),('test','测试')]:
        m=results[split]['metrics']
        authored = m.get('authored_short', {}).get('n', 0)
        counts.append(f'{title} {m["all"]["n"]} 条（其中编写短评 {authored} 条）')
    lines=[f'# BERT 微调结果（最大长度 {results["max_len"]} token）','',
        f'模型目录 `{model_dir.name}`，运行目录 `{run_dir.name}`。完整配置见 `train.yaml`。','',
        '，'.join(counts)+'。',
        '根据验证集正类 F1 选择最佳轮次。单类别分组的 ROC-AUC 以横线表示。','',
        '| epoch | 验证loss | Accuracy | Precision | Recall | F1 | Macro-F1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for h in history:
        if 'eval_loss' in h:
            lines.append(f'| {h["epoch"]:.0f} | {h["eval_loss"]:.4f} | {h["eval_accuracy"]:.4f} | {h["eval_precision"]:.4f} | {h["eval_recall"]:.4f} | {h["eval_f1"]:.4f} | {h["eval_macro_f1"]:.4f} |')
    lines += ['', '| 集合 | 来源 | n | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in ('train','dev','test'):
        for group,m in results[split]['metrics'].items():
            auc = '—' if m["roc_auc"] is None else f'{m["roc_auc"]:.4f}'
            lines.append(f'| {split} | {group} | {m["n"]} | {m["accuracy"]:.4f} | {m["precision"]:.4f} | {m["recall"]:.4f} | {m["f1"]:.4f} | {m["macro_f1"]:.4f} | {auc} |')
    lines += ['', 'Precision/Recall/F1 默认以正类1计算；混淆矩阵行=真实、列=预测，顺序均为负类0、正类1。', '',
              '## 测试混淆矩阵','']
    for group,m in results['test']['metrics'].items():
        lines.append(f'- {group}: `{m["confusion_matrix"]}`')
    lines += ['', '## 解释与验证', '',
              '- 已核对导出权重、最佳检查点、验证集 F1 和源数据摘要。',
              '- 默认服务配置未切换。', '', '完整指标和耗时见 `evaluation_summary.json`，逐条预测见 `test_predictions.json`。', '']
    (run_dir/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')


def train_with_report(config_path=None):
    config_path = Path(config_path or DEFAULT_CONFIG).resolve()
    os.chdir(ROOT)
    os.environ.update(TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', HF_HUB_OFFLINE='1')
    import torch
    torch.set_num_threads(8)
    from dianping_sentiment.config import load_config
    from dianping_sentiment.data import load_items
    from dianping_sentiment.train import split_training_items
    config=load_config(config_path)
    data_root = Path(config.data.processed_path).resolve().parent
    dataset_hashes={str(data_root/f'{s}.csv'):sha(data_root/f'{s}.csv') for s in ('train','dev','test')}
    if (Path(config.data.processed_path).resolve() != data_root/'train.csv' or
            Path(config.data.split_manifest).resolve() != data_root/'dev.csv' or
            Path(config.data.test_sentences_path).resolve() != data_root/'test.csv'):
        raise ValueError("train --report 需要同一目录中的 train.csv、dev.csv 和 test.csv")
    items=load_items(config.data.processed_path)
    train,dev=split_training_items(items,config.data.val_ratio,config.data.seed,config.data.split_manifest)
    test=load_items(config.data.test_sentences_path)
    sets=[{normalized(r['text']) for r in rows} for rows in (train,dev,test)]
    assert all(len(s)==len(rows) for s,rows in zip(sets,(train,dev,test)))
    assert all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i))
    status_root = ROOT / config.run.runs_dir
    status=dict(state='training',config=str(config_path),started=time.time(),dataset_sha256=dataset_hashes)
    save(status_root/'job_status.json',status)
    print(f'PREFLIGHT PASS: train={len(train)} dev={len(dev)} test={len(test)}; max_len={config.model.max_len}; source hashes and split independence verified.',flush=True)
    try:
        from dianping_sentiment.train import main as train_main
        run_dir, model_dir = train_main(config_path)
        run_dir, model_dir = run_dir.resolve(), model_dir.resolve()
        status.update(state='evaluating',run_dir=str(run_dir),model_dir=str(model_dir))
        save(status_root/'job_status.json',status)
        evaluate(run_dir,model_dir,data_root,config.model.max_len,dataset_hashes)
        status.update(state='complete',finished=time.time())
        save(status_root/'job_status.json',status)
    except BaseException as exc:
        status.update(state='failed',error=repr(exc),finished=time.time())
        save(status_root/'job_status.json',status)
        raise
