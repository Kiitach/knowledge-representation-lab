"""安全解析课程 JSON 包装数据，保持输入与标签分离。"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261201


def age_group(age):
    """按教程的四个年龄区间离散化。"""
    return '未成年' if age < 18 else '18–39' if age < 40 else '40–64' if age < 65 else '65+'


def load_course(path=None):
    """返回课程数据包；只用 json.loads，不执行 JavaScript。"""
    source = Path(path or ROOT / 'data/ddxplus.js').read_text(encoding='utf-8')
    _, marker, payload = source.partition('window.DDXPLUS =')
    if not marker:
        raise ValueError('缺少 window.DDXPLUS JSON 包装')
    raw = json.loads(payload.strip().removesuffix(';'))
    features = {f['k']: {'name': f['n'], 'domain': [0, 1], 'type': 'B',
                         'risk': f['type'] == 'risk'} for f in raw['features']}
    labels = {d['k']: d['n'] for d in raw['diseases']}
    keys = list(labels)
    splits = {}
    for split in ('train', 'test'):
        rows = []
        for i, (age, sex, label, mask) in enumerate(raw[split]):
            if not 0 <= label < len(keys) or sex not in (0, 1) or not 0 <= mask < 2 ** len(features):
                raise ValueError('课程数据编码越界')
            x = {key: (mask >> bit) & 1 for bit, key in enumerate(features)}
            x.update(age=age_group(age), sex='男' if sex else '女')
            rows.append({'id': f'{split}-{i}', 'x': x, 'label': keys[label],
                         'age': age, 'sex': '男' if sex else '女'})
        splits[split] = rows
    return dict(splits, features=features, labels=labels, meta=raw['meta'])


def split_validation(rows, fraction=0.2, seed=SEED):
    """仅在训练来源内分层划分验证集，固定种子并保留记录标识。"""
    groups = defaultdict(list)
    for row in rows:
        groups[row['label']].append(row)
    rng = random.Random(seed)
    train, validation = [], []
    for label in sorted(groups):
        group = list(groups[label])
        rng.shuffle(group)
        n = max(1, int(len(group) * fraction))
        validation.extend(group[:n])
        train.extend(group[n:])
    return train, validation


def dump_json(path, value):
    """以 UTF-8 保存可复核结果。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
