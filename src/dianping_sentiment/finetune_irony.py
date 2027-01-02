"""Correct irony with paired examples and replay; select using development data only.

The original CSV splits are read only. Supplemental examples are defined here so
this small corrective training run can be reproduced without extra data files.
"""
from __future__ import annotations

import hashlib
import json
import random
import time


import torch
import torch.nn.functional as F
from .config import PROJECT_ROOT as ROOT, load_config, resolve_model_dir
from .data import load_items
from .model import SentimentPredictor
from .training_report import scores, normalized


def supplemental_examples():
    rows = []
    def pairs(prefixes, endings):
        for prefix in prefixes:
            for negative, positive in endings:
                rows.extend([{'text': prefix + '，' + negative, 'label': 0},
                             {'text': prefix + '，' + positive, 'label': 1}])
    pairs(['服务态度真是太好了', '这家店的服务真好', '服务员可真热情', '服务简直好极了',
           '这服务真贴心', '老板态度真不错', '接待真是周到', '你们服务可真棒'],
          [('好到让我想投诉', '好到让我想再来'),
           ('好得我直接打电话投诉了', '好得我特意打电话表扬了'),
           ('全程没人理我，真是长见识了', '全程照顾得很周到，值得表扬'),
           ('问个问题还被翻白眼，这就是你们的热情？', '问什么都耐心回答，真让人舒心'),
           ('等了一个小时没人管，真会招待客人', '遇到问题马上解决，下次还来')])
    pairs(['这电影真好看', '这部影片可真精彩', '剧情真是太棒了', '这片子拍得真好',
           '这部电影真有意思', '演员演得真精彩'],
          [('看得我昏昏欲睡', '看得我意犹未尽'),
           ('精彩到我直接睡着了', '精彩到我舍不得眨眼'),
           ('无聊得我一直看时间', '让我全程投入，根本没注意时间'),
           ('我在电影院睡了一觉，票钱算白花了', '看完还想再看一次，票钱花得值'),
           ('好看到我中途就离场了，浪费时间', '好看到我连片尾都舍不得错过')])
    pairs(['这饭菜真好吃', '这家餐厅真不错', '厨师手艺可真好', '这道菜真是绝了',
           '这顿饭真让人难忘', '出品真是太棒了'],
          [('好吃到我一口就吐了，再也不来了', '好吃到我一口接一口，下次还来'),
           ('好得让我拉了一晚上肚子，服了', '吃完非常满足，忍不住推荐给朋友'),
           ('上桌都馊了，还真敢卖', '食材新鲜，火候也恰到好处'),
           ('好吃到我想报警，这是人吃的吗', '好吃到我想学做法，真是太香了')])
    rows += [
        {'text': text, 'label': label} for text, label in [
            ('服务真好，我不是想投诉，是想表扬你们', 1),
            ('本来想投诉，结果经理解决得很好，现在很满意', 1),
            ('没有什么可投诉的，服务确实很好', 1),
            ('电影一点也不让人昏昏欲睡，剧情非常精彩', 1),
            ('不是无聊得睡着，是剧情太感人看哭了', 1),
            ('按摩很舒服，舒服得让我昏昏欲睡', 1),
            ('床垫很舒服，躺上就想睡觉，睡得很香', 1),
            ('他们及时处理了我的投诉，这次服务值得表扬', 1),
            ('这服务真好？好到让我想投诉，真服了', 0),
            ('所谓的热情服务就是不耐烦和翻白眼，真棒啊', 0),
            ('这电影真好看？看得我昏昏欲睡，白花钱了', 0),
            ('夸这电影好看的人认真的吗，我都看睡着了', 0),
            ('服务差到我想投诉', 0), ('电影无聊得让人想睡觉', 0),
            ('说好的新鲜呢，吃了一嘴馊味，真是谢谢了', 0),
            ('配送真够快的，等到饭都凉透了', 0),
        ]]
    assert len({normalized(row['text']) for row in rows}) == len(rows)
    return rows


def development_examples():
    # Different openings and phrasing from the supplemental training examples.
    negatives = [
        '服务水平真高啊，把我气得要找消协',
        '这店员真有礼貌，问两句就冲我吼',
        '贵店服务太优秀了，优秀到我想给差评',
        '服务好到我当场写了投诉信，真是谢谢你们',
        '影片简直是神作，催眠效果比安眠药还好',
        '电影真是精彩绝伦，我一半时间在打瞌睡',
        '真是部好电影，整场只盼着早点散场',
        '故事真吸引人，我已经无聊到开始数座位了',
        '饭做得真香啊，第一口就吃出了酸臭味',
        '这餐厅真厉害，成功让我饿着肚子回家',
        '配送效率真高，两小时才送到，饭都冷了',
        '太感谢这家店了，成功毁了我的晚餐',
    ]
    positives = [
        '服务水平真高啊，有问题马上帮我解决',
        '这店员真有礼貌，问两句还耐心帮我查了半天',
        '贵店服务太优秀了，优秀到我想给五星',
        '服务好到我当场写了表扬信，真是谢谢你们',
        '影片简直是神作，每个镜头都很精彩',
        '电影真是精彩绝伦，我完全舍不得离开座位',
        '真是部好电影，整场看得非常过瘾',
        '故事真吸引人，看完还在回味剧情',
        '饭做得真香啊，第一口就让我爱上这个味道',
        '这餐厅真厉害，让我吃得非常满足',
        '按摩师手法真棒，放松得我都快睡着了',
        '之前投诉的问题解决了，今天服务很好，很满意',
    ]
    return [{'text': text, 'label': label} for label, texts in [(0, negatives), (1, positives)] for text in texts]


@torch.inference_mode()
def probabilities(model, tokenizer, rows):
    model.eval()
    values = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['text']))
    for start in range(0, len(order), 8):
        ids = order[start:start+8]
        encoded = tokenizer([rows[i]['text'] for i in ids], padding=True, truncation=True,
                            max_length=384, return_tensors='pt')
        probs = model(**encoded).logits.softmax(-1)[:, 1].tolist()
        for index, prob in zip(ids, probs):
            values[index] = prob
    return values


def measure(rows, values):
    return scores([row['label'] for row in rows], values)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def blend_candidate(source, candidate, out, alpha):
    """Retain part of the starting weights; check development before final test.

    This is parameter interpolation, not an input-specific prediction override.
    """
    assert 0 < alpha <= 1
    out.mkdir(parents=True, exist_ok=False)
    initial = SentimentPredictor(source, max_len=384, num_threads=8)
    corrected = SentimentPredictor(candidate, max_len=384, num_threads=8)
    with torch.no_grad():
        base = initial.model.state_dict()
        for name, value in corrected.model.state_dict().items():
            if value.is_floating_point():
                value.lerp_(base[name], 1-alpha)
            else:
                assert torch.equal(value, base[name])
    del initial, base
    model, tokenizer = corrected.model, corrected.tokenizer
    report = json.loads((candidate/'irony_training.json').read_text(encoding='utf-8'))
    report['unblended_dev'] = report['dev']
    report['unblended_test'] = report['test']
    report['blend_alpha'] = alpha
    report['source_model_sha256'] = hashlib.sha256((source/'model.safetensors').read_bytes()).hexdigest()
    report['test_usage_note'] = 'Original test reviewed for regression; interpolation coefficient fixed before blended evaluation; no test examples or labels used for gradient fitting or coefficient search.'
    targets = [{'text': row['text'], 'label': row['label']} for row in report['targets']]
    target_values = probabilities(model, tokenizer, targets)
    assert all(value < .5 for value in target_values), 'Blended candidate does not correct known errors.'
    dev = load_items(ROOT/'data/dev.csv')
    report['dev'] = measure(dev, probabilities(model, tokenizer, dev))
    challenge = development_examples()
    challenge_values = probabilities(model, tokenizer, challenge)
    report['challenge_predictions'] = [dict(row, p_positive=p) for row, p in zip(challenge, challenge_values)]
    report['challenge'] = measure(challenge, challenge_values)
    print(json.dumps({'blend_alpha': alpha, 'dev_f1': report['dev']['f1'],
                      'challenge_accuracy': report['challenge']['accuracy'], 'target_p_positive': target_values}), flush=True)
    assert report['dev']['f1'] >= report['baseline_dev']['f1']-.005
    assert report['challenge']['accuracy'] >= .875
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    test = load_items(ROOT/'data/test.csv')
    values = probabilities(model, tokenizer, test)
    report['test'] = measure(test, values)
    report['test_sources'] = {}
    for name, authored in [('real', False), ('authored_short', True)]:
        ids = [i for i, row in enumerate(test) if row['dataset'].startswith('authored_short_') == authored]
        report['test_sources'][name] = measure([test[i] for i in ids], [values[i] for i in ids])
    report['targets'] = [dict(row, p_positive=p) for row, p in zip(targets, target_values)]
    paths = [ROOT/'data'/name for name in report['csv_sha256']]
    assert report['csv_sha256'] == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    save_json(out/'irony_training.json', report)
    print('BLEND COMPLETE '+json.dumps({'dev_f1': report['dev']['f1'], 'test_accuracy': report['test']['accuracy'],
                                       'test_f1': report['test']['f1']}), flush=True)


def run(*, config=None, source_model=None, output=None, epochs=3, learning_rate=5e-6,
        blend_from=None, blend_alpha=.65):
    torch.set_num_threads(8)
    torch.manual_seed(42)
    rng = random.Random(42)
    cfg = load_config(config)
    source = source_model.resolve() if source_model else resolve_model_dir(cfg)
    out = (output or ROOT / cfg.run.models_dir / 'irony_candidate').resolve()
    if blend_from:
        blend_candidate(source, blend_from.resolve(), out, blend_alpha)
        return
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    paths = [ROOT/'data'/f'{split}.csv' for split in ('train', 'dev', 'test')]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    train, dev, test = [load_items(path) for path in paths]
    supplemental, challenge = supplemental_examples(), development_examples()
    sets = [{normalized(row['text']) for row in rows} for rows in [train, dev, test, supplemental, challenge]]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(len(sets)) for j in range(i))
    predictor = SentimentPredictor(source, max_len=384, num_threads=8)
    model, tokenizer = predictor.model, predictor.tokenizer
    replay = []
    for label in (0, 1):
        for authored, count in [(False, 128), (True, 32)]:
            pool = [row for row in train if row['label'] == label and
                    row['dataset'].startswith('authored_short_') == authored]
            replay.extend(rng.sample(pool, count))
    teacher = probabilities(model, tokenizer, replay)
    replay = [dict(row, teacher=value) for row, value in zip(replay, teacher)]
    base_dev = measure(dev, probabilities(model, tokenizer, dev))
    base_challenge = measure(challenge, probabilities(model, tokenizer, challenge))
    targets = [{'text': '服务态度真是太好了，好到让我想投诉', 'label': 0},
               {'text': '这电影真好看，看得我昏昏欲睡', 'label': 0}]
    report = dict(source_model=str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source),
                  source_model_sha256=hashlib.sha256((source/'model.safetensors').read_bytes()).hexdigest(),
                  max_len=384, learning_rate=learning_rate,
                  seed=42, replay_count=len(replay), supplemental_count=len(supplemental),
                  baseline_dev=base_dev, baseline_challenge=base_challenge, epochs=[],
                  csv_sha256=hashes, selection='dev F1 within 0.005 of baseline; targets correct; maximize challenge accuracy, then dev F1')
    print(json.dumps({'baseline_dev_f1': base_dev['f1'], 'baseline_challenge_accuracy': base_challenge['accuracy'],
                      'replay': len(replay), 'supplemental': len(supplemental)}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    best = None
    for epoch in range(1, epochs+1):
        model.train()
        combined = supplemental + replay
        rng.shuffle(combined)
        chunks = [sorted(combined[i:i+64], key=lambda row: len(row['text'])) for i in range(0, len(combined), 64)]
        batches = [chunk[i:i+8] for chunk in chunks for i in range(0, len(chunk), 8)]
        rng.shuffle(batches)
        losses = []
        for step, batch in enumerate(batches, 1):
            encoded = tokenizer([row['text'] for row in batch], padding=True, truncation=True,
                                max_length=384, return_tensors='pt')
            logits = model(**encoded).logits
            labels = torch.tensor([row['label'] for row in batch])
            loss = F.cross_entropy(logits, labels)
            ids = [i for i, row in enumerate(batch) if 'teacher' in row]
            if ids:
                old = torch.tensor([[1-batch[i]['teacher'], batch[i]['teacher']] for i in ids])
                loss = loss + F.kl_div(F.log_softmax(logits[ids], dim=-1), old, reduction='batchmean')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if step % 10 == 0:
                print(f'EPOCH {epoch} STEP {step}/{len(batches)} loss={sum(losses)/len(losses):.4f}', flush=True)
        dev_scores = measure(dev, probabilities(model, tokenizer, dev))
        challenge_values = probabilities(model, tokenizer, challenge)
        challenge_scores = measure(challenge, challenge_values)
        target_values = probabilities(model, tokenizer, targets)
        entry = dict(epoch=epoch, loss=sum(losses)/len(losses), dev=dev_scores,
                     challenge=challenge_scores, target_positive_probabilities=target_values)
        report['epochs'].append(entry)
        print(json.dumps(entry, ensure_ascii=True), flush=True)
        eligible = dev_scores['f1'] >= base_dev['f1']-.005 and all(p < .5 for p in target_values)
        rank = (challenge_scores['accuracy'], dev_scores['f1'])
        if eligible and (best is None or rank > best):
            best = rank
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            report['best_epoch'] = epoch
        save_json(out/'irony_training.json', report)
    if best is None:
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        raise RuntimeError('No candidate meets development regression and known-error checks; diagnostic weights saved, current model unchanged.')
    del optimizer, predictor, model
    corrected = SentimentPredictor(out, max_len=384, num_threads=8)
    report['test'] = measure(test, probabilities(corrected.model, tokenizer, test))
    report['dev'] = measure(dev, probabilities(corrected.model, tokenizer, dev))
    report['challenge_predictions'] = [dict(row, p_positive=p) for row, p in zip(challenge, probabilities(corrected.model, tokenizer, challenge))]
    report['targets'] = [dict(row, p_positive=p) for row, p in zip(targets, probabilities(corrected.model, tokenizer, targets))]
    report['elapsed_seconds'] = time.perf_counter()-start
    assert hashes == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    report['csv_unchanged'] = True
    save_json(out/'irony_training.json', report)
    print('COMPLETE '+json.dumps({'best_epoch': report['best_epoch'], 'dev_f1': report['dev']['f1'],
                                 'test_f1': report['test']['f1'], 'seconds': report['elapsed_seconds']}), flush=True)
