"""流式读取官方合成病例；二元、类别、多选证据分别编码。"""
import ast
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random

from .data_loader import ROOT, SEED, age_group, split_validation
from .decision_tree import information_gain

CANDIDATES = {'GERD': '胃食管反流', 'Stable angina': '稳定型心绞痛',
              'Unstable angina': '不稳定型心绞痛', 'Pericarditis': '心包炎'}
OTHER = '__OTHER__'


def locate_raw(path=None):
    """支持环境变量或课程目录相对路径，不绑定个人电脑路径。"""
    root = Path(path or os.environ.get('DDXPLUS_DIR', ROOT.parent / 'ddxplus-raw'))
    if not (root / 'train.csv').exists() and (root / 'ddxplus-raw/train.csv').exists():
        root = root / 'ddxplus-raw'
    if not (root / 'train.csv').exists():
        raise FileNotFoundError('请通过 DDXPLUS_DIR 指向含 train.csv 和 test.csv 的目录')
    return root


def read_definitions(root):
    """读取证据与疾病字典。"""
    return tuple(json.loads((root / name).read_text(encoding='utf-8'))
                 for name in ('release_evidences.json', 'release_conditions.json'))


def parse_evidences(text, definitions):
    """只解析 Python 字面量；M 保留整组选项，C 拒绝多个互斥值。"""
    tokens = ast.literal_eval(text)
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise ValueError('EVIDENCES 必须是字符串列表')
    grouped = {}
    for token in tokens:
        code, sep, value = token.partition('_@_')
        if code not in definitions:
            raise ValueError(f'未定义证据 {code}')
        spec = definitions[code]
        if spec['data_type'] == 'B':
            if sep:
                raise ValueError('二元项不应带类别值')
            grouped[code] = 1
        else:
            if not sep or value not in [str(v) for v in spec['possible-values']]:
                raise ValueError(f'类别证据越域 {token}')
            grouped.setdefault(code, set()).add(value)
    for code, value in list(grouped.items()):
        kind = definitions[code]['data_type']
        if kind == 'C':
            if len(value) != 1:
                raise ValueError('单选类别存在多个值')
            grouped[code] = next(iter(value))
        elif kind == 'M':
            grouped[code] = '|'.join(sorted(value))
    return grouped


def encode_row(raw, row_number, split, definitions, codes):
    """官方完整合成快照：未合成 B=0，C/M=定义默认值；UI 未知另用省略键。"""
    grouped = parse_evidences(raw['EVIDENCES'], definitions)
    x = {code: grouped.get(code, 0 if definitions[code]['data_type'] == 'B'
                            else str(definitions[code]['default_value'])) for code in codes}
    x.update(age=age_group(float(raw['AGE'])), sex={'M': '男', 'F': '女'}[raw['SEX']])
    # 不解析或输入 DIFFERENTIAL_DIAGNOSIS、INITIAL_EVIDENCE，也不把行号作为特征。
    signature = json.dumps([raw['AGE'], raw['SEX'], sorted(ast.literal_eval(raw['EVIDENCES']))])
    return {'id': f'{split}.csv:row-{row_number}', 'source': f'{split}.csv',
            'data_row': row_number, 'csv_line': row_number + 1,
            'x': x, 'label': raw['PATHOLOGY'], 'age': int(float(raw['AGE'])),
            'sex': x['sex'], 'evidences': ast.literal_eval(raw['EVIDENCES']),
            'fingerprint': hashlib.sha256(signature.encode()).hexdigest()}


def reservoir_sample(path, per_class, seed, keep_first=False):
    """完整扫描文件，每类等概率蓄水池抽样；附首个合格病例用于事先固定的展示。"""
    rng = random.Random(seed)
    pools = {label: [] for label in CANDIDATES}
    counts = Counter()
    first = None
    with Path(path).open(encoding='utf-8', newline='') as f:
        for number, row in enumerate(csv.DictReader(f), 1):
            label = row['PATHOLOGY']
            if label not in pools:
                continue
            counts[label] += 1
            if keep_first and first is None:
                first = (number, row)
            bucket = pools[label]
            if len(bucket) < per_class:
                bucket.append((number, row))
            else:
                index = rng.randrange(counts[label])
                if index < per_class:
                    bucket[index] = (number, row)
    return [r for label in CANDIDATES for r in sorted(pools[label])], first, dict(counts)


def prepare_raw(path=None, train_per=600, test_per=150, seed=SEED):
    """训练来源内选二元特征及多选词表，测试集不参与特征或参数选择。"""
    root = locate_raw(path)
    definitions, conditions = read_definitions(root)
    relevant = set()
    for disease in CANDIDATES:
        relevant.update(conditions[disease]['symptoms'])
        relevant.update(conditions[disease]['antecedents'])
    binary = sorted(k for k in relevant if definitions[k]['data_type'] == 'B')
    codes = binary + ['E_56', 'E_54']
    sampled, _, train_counts = reservoir_sample(root / 'train.csv', train_per, seed)
    all_train = [encode_row(row, n, 'train', definitions, codes) for n, row in sampled]
    train, validation = split_validation(all_train, seed=seed)
    gains = sorted(((k, information_gain(train, k)[0]) for k in binary), key=lambda t: (-t[1], t[0]))
    selected = [k for k, _ in gains[:12]] + ['E_56', 'E_54', 'age', 'sex']
    features = {}
    short = {'E_56': '疼痛强度（0–10）', 'E_54': '疼痛性质（多选组合）'}
    for k in selected:
        if k in ('age', 'sex'):
            domain = ['未成年', '18–39', '40–64', '65+'] if k == 'age' else ['女', '男']
            features[k] = {'name': '年龄段' if k == 'age' else '性别', 'domain': domain, 'type': 'C'}
            continue
        spec = definitions[k]
        kind = spec['data_type']
        domain = [0, 1] if kind == 'B' else [str(v) for v in spec['possible-values']]
        if kind == 'M':
            # 多选集合整体作为一个离散变量，保持集合内依赖；未见组合统一归 OTHER。
            domain = sorted({r['x'][k] for r in train}) + [OTHER]
        features[k] = {'name': short.get(k, spec['question_en']), 'domain': domain,
                       'type': kind, 'risk': spec['is_antecedent'],
                       'value_meaning': spec.get('value_meaning', {}), 'default': spec.get('default_value')}
    sampled_test, first, test_counts = reservoir_sample(root / 'test.csv', test_per, seed + 1, True)
    test = [encode_row(row, n, 'test', definitions, codes) for n, row in sampled_test]
    extended = encode_row(first[1], first[0], 'test', definitions, codes)
    for row in train + validation + test + [extended]:
        row['x'] = {k: v if v in features[k]['domain'] else OTHER
                    for k, v in row['x'].items() if k in features}
    overlaps = {r['fingerprint'] for r in train + validation} & {r['fingerprint'] for r in test + [extended]}
    if overlaps:
        raise ValueError(f'原始完整输入跨集合重复 {len(overlaps)}，请审查来源而非忽略')
    return {'train': train, 'validation': validation, 'test': test, 'extended': extended,
            'features': features, 'labels': CANDIDATES,
            'meta': {'seed': seed, 'train_per_class': train_per, 'test_per_class': test_per,
                     'source_train_counts': train_counts, 'source_test_counts': test_counts,
                     'binary_gain': gains, 'selection': '测试文件第一个属于预定四类的病例，不按预测结果筛选',
                     'cross_split_identical_full_inputs': len(overlaps),
                     'missing_policy': '完整合成快照未列二元=未合成(0)，类别/多选=默认值；交互未知用省略键'}}


def load_prepared(path=None):
    """读取已保存的小型可复现派生子集。"""
    return json.loads(Path(path or ROOT / 'data/extended_subset.json').read_text(encoding='utf-8'))
