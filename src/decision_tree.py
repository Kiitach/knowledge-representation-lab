"""从零实现离散 ID3、预剪枝、路径与 IF–THEN 规则。"""
from collections import Counter, defaultdict
import math


def entropy(rows):
    """计算疾病标签的香农熵，单位 bit；空集合为零。"""
    if not rows:
        return 0.0
    return -sum((n / len(rows)) * math.log2(n / len(rows))
                for n in Counter(r['label'] for r in rows).values())


def information_gain(rows, feature):
    """返回信息增益与取值分组，None 保留为未知训练分组。"""
    groups = defaultdict(list)
    for row in rows:
        groups[row['x'].get(feature)].append(row)
    remaining = sum(len(g) / len(rows) * entropy(g) for g in groups.values()) if rows else 0
    return entropy(rows) - remaining, dict(groups)


def build_tree(rows, features, max_depth=4, min_leaf=8):
    """递归训练 ID3，每个候选子分支都须达到 min_leaf。"""
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError('非法训练集或剪枝参数')

    def grow(subset, available, depth):
        """当前路径已用特征不再参与后续分裂。"""
        counts = Counter(r['label'] for r in subset)
        label = min(counts, key=lambda d: (-counts[d], d))
        node = {'label': label, 'counts': dict(counts), 'n': len(subset)}
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node
        best = None
        best_gain = 1e-9
        for feature in available:
            gain, groups = information_gain(subset, feature)
            if len(groups) > 1 and min(map(len, groups.values())) >= min_leaf and gain > best_gain:
                best, best_gain = (feature, groups), gain
        if best is None:
            return node
        feature, groups = best
        rest = [f for f in available if f != feature]
        node.update(feature=feature, gain=best_gain,
                    children={v: grow(g, rest, depth + 1) for v, g in groups.items()})
        return node

    return grow(rows, list(features), 0)


def predict(tree, evidence):
    """沿树记录判断、分支和样本量；未知值回退到当前节点多数类。"""
    node, path = tree, []
    while 'children' in node:
        key = node['feature']
        value = evidence.get(key)
        child = node['children'].get(value) if value is not None else None
        path.append({'feature': key, 'value': value, 'n': node['n'], 'next_n': child['n'] if child else None,
                     'fallback': child is None, 'reason': '未观测或训练未见分支' if child is None else '匹配分支'})
        if child is None:
            break
        node = child
    return {'label': node['label'], 'path': path, 'n': node['n'], 'counts': node['counts'],
            'frequency': node['counts'][node['label']] / node['n'],
            'fallback': bool(path and path[-1]['fallback'])}


def extract_rules(node, conditions=()):
    """逐叶提取规则及覆盖训练样本数，比例仅为训练频率。"""
    if 'children' not in node:
        return [{'conditions': conditions, 'label': node['label'], 'n': node['n'],
                 'frequency': node['counts'][node['label']] / node['n']}]
    return [rule for value, child in node['children'].items()
            for rule in extract_rules(child, conditions + ((node['feature'], value),))]


def tree_size(node):
    """统计节点、叶子和边数深度，根深度为零。"""
    if 'children' not in node:
        return {'nodes': 1, 'leaves': 1, 'depth': 0}
    children = [tree_size(c) for c in node['children'].values()]
    return {'nodes': 1 + sum(c['nodes'] for c in children),
            'leaves': sum(c['leaves'] for c in children), 'depth': 1 + max(c['depth'] for c in children)}
