"""按训练计数估计多值星形贝叶斯网络，显式记录 CPT 来源。"""
from collections import Counter
import math


def estimate_network(rows, features, labels, alpha=1.0):
    """以各变量的实际基数进行加性平滑；未知训练值不算阴性。"""
    if not rows or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('需要非空训练集与有限正平滑系数')
    totals = Counter(r['label'] for r in rows)
    if set(totals) - set(labels):
        raise ValueError('训练标签超出声明类别')
    prior = {(d,): (totals[d] + alpha) / (len(rows) + alpha * len(labels)) for d in labels}
    network = {'Disease': {'parents': (), 'domain': tuple(labels), 'cpt': prior,
                            'counts': dict(totals), 'n': len(rows)}}
    for feature, spec in features.items():
        domain = tuple(spec['domain'])
        if not domain or len(domain) != len(set(domain)):
            raise ValueError('变量取值域必须非空且无重复')
        counts = Counter((r['label'], r['x'][feature]) for r in rows
                         if r['x'].get(feature) is not None)
        if any(v not in domain for _, v in counts):
            raise ValueError(f'{feature} 的训练值越域')
        observed = Counter()
        for (d, _), count in counts.items():
            observed[d] += count
        cpt = {(d, v): (counts[d, v] + alpha) / (observed[d] + len(domain) * alpha)
               for d in labels for v in domain}
        network[feature] = {'parents': ('Disease',), 'domain': domain, 'cpt': cpt,
                            'counts': dict(counts), 'observed': dict(observed)}
    check_network(network)
    return network


def check_network(network, tolerance=1e-10):
    """检查 DAG 顺序、CPT 取值及每一父配置的归一化。"""
    from itertools import product
    seen = set()
    for key, node in network.items():
        if not set(node['parents']) <= seen:
            raise ValueError('节点须按 DAG 拓扑序排列')
        for parent_values in product(*(network[p]['domain'] for p in node['parents'])):
            values = [node['cpt'][parent_values + (v,)] for v in node['domain']]
            if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
                raise ValueError('CPT 概率非法')
            if abs(math.fsum(values) - 1) > tolerance:
                raise ValueError('CPT 未归一化')
        seen.add(key)
    return True
