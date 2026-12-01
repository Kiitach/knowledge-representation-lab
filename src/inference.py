"""从零实现通用离散因子与精确变量消元；无第三方推理依赖。"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import math
import time


@dataclass
class Factor:
    """scope 确定 table 元组键的列顺序，空 scope 表示常数。"""
    scope: tuple
    table: dict

    def restrict(self, evidence):
        """固定已知值并删除对应列；缺省键保持为隐藏变量。"""
        fixed = [(i, evidence[k]) for i, k in enumerate(self.scope) if k in evidence]
        remaining = [i for i, k in enumerate(self.scope) if k not in evidence]
        return Factor(tuple(self.scope[i] for i in remaining), {
            tuple(values[i] for i in remaining): weight
            for values, weight in self.table.items()
            if all(values[i] == value for i, value in fixed)})

    def multiply(self, other):
        """按公共变量连接两表，相乘匹配行的权重。"""
        common = [(i, other.scope.index(k)) for i, k in enumerate(self.scope) if k in other.scope]
        extra = [i for i, k in enumerate(other.scope) if k not in self.scope]
        scope = self.scope + tuple(other.scope[i] for i in extra)
        # 右表按共享赋值分桶，避免无意义的笛卡尔积比较。
        index = defaultdict(list)
        for b, pb in other.table.items():
            index[tuple(b[j] for _, j in common)].append((b, pb))
        table = {}
        for a, pa in self.table.items():
            for b, pb in index.get(tuple(a[i] for i, _ in common), []):
                table[a + tuple(b[i] for i in extra)] = pa * pb
        return Factor(scope, table)

    def sum_out(self, variable):
        """对指定变量的所有取值求和，实现边缘化。"""
        i = self.scope.index(variable)
        result = defaultdict(float)
        for values, weight in self.table.items():
            result[values[:i] + values[i + 1:]] += weight
        return Factor(self.scope[:i] + self.scope[i + 1:], dict(result))

    def normalize(self):
        """归一化非负、非零因子。"""
        z = math.fsum(self.table.values())
        if z <= 0 or not math.isfinite(z) or any(v < 0 for v in self.table.values()):
            raise ValueError('因子不能归一化')
        return Factor(self.scope, {k: v / z for k, v in self.table.items()}), z

    def record(self):
        """将因子转换为 JSON 可序列化的真实逐行表。"""
        return {'scope': list(self.scope), 'rows': len(self.table),
                'table': [{'values': list(k), 'weight': v} for k, v in self.table.items()]}


def validate_evidence(network, query, evidence):
    """拒绝未知变量、越域取值和已被观测的查询变量。"""
    if query not in network or query in evidence:
        raise ValueError('查询变量必须存在且未被观测')
    for key, value in evidence.items():
        if key not in network or value not in network[key]['domain']:
            raise ValueError(f'非法证据 {key}={value}')


def infer(network, evidence, query='Disease', order=None, trace=True):
    """通用变量消元，均匀缩放中间因子并累计 log_scale 防止连乘下溢。"""
    start = time.perf_counter()
    validate_evidence(network, query, evidence)
    hidden = [k for k in network if k != query and k not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError('消元顺序须恰好包含所有隐藏变量各一次')
    factors, steps = [], []
    peak = 0
    for key, node in network.items():
        initial = Factor(tuple(node['parents']) + (key,), node['cpt'])
        fixed = initial.restrict(evidence)
        factors.append(fixed)
        peak = max(peak, len(fixed.table))
        if trace:
            steps.append({'operation': 'restrict', 'node': key, 'input': initial.record(),
                          'output': fixed.record()})
    log_scale = 0.0

    def combine(bucket, stage):
        """逐个因子相乘，记录每次除以最大权重的全局缩放。"""
        nonlocal log_scale, peak
        result = bucket[0]
        for factor in bucket[1:]:
            previous = result
            raw = result.multiply(factor)
            peak = max(peak, len(raw.table))
            scale = max(raw.table.values(), default=0)
            if scale <= 0:
                raise ValueError('证据联合权重为零')
            result = Factor(raw.scope, {k: v / scale for k, v in raw.table.items()})
            log_scale += math.log(scale)
            if trace:
                steps.append({'operation': 'multiply', 'stage': stage,
                              'inputs': [previous.record(), factor.record()],
                              'product': raw.record(), 'scale': scale, 'output': result.record()})
        return result

    for variable in order:
        bucket = [f for f in factors if variable in f.scope]
        merged = combine(bucket, variable)
        reduced = merged.sum_out(variable)
        if trace:
            steps.append({'operation': 'sum_out', 'variable': variable,
                          'input': merged.record(), 'output': reduced.record()})
        factors = [f for f in factors if variable not in f.scope] + [reduced]
    final = combine(factors, 'final')
    normalized, scaled_z = final.normalize()
    log_z = math.log(scaled_z) + log_scale
    posterior = {d: normalized.table.get((d,), 0.0) for d in network[query]['domain']}
    if trace:
        steps.append({'operation': 'normalize', 'scaled_weights': final.record(),
                      'scaled_z': scaled_z, 'log_scale': log_scale, 'log_z': log_z,
                      'posterior': posterior})
    return {'posterior': posterior, 'ranking': sorted(posterior, key=lambda d: -posterior[d]),
            'normalizer': math.exp(log_z), 'log_normalizer': log_z,
            'order': order, 'eliminations': len(order), 'max_factor_rows': peak,
            'milliseconds': (time.perf_counter() - start) * 1000, 'trace': steps}


def direct_posterior(network, evidence):
    """独立的星形网络对数后验计算，不调用因子或变量消元。"""
    validate_evidence(network, 'Disease', evidence)
    if any(tuple(n['parents']) != ('Disease',) for k, n in network.items() if k != 'Disease'):
        raise ValueError('直接公式只适用于疾病为唯一父节点的星形网络')
    logs = {}
    for disease in network['Disease']['domain']:
        score = math.log(network['Disease']['cpt'][disease,])
        for key, value in evidence.items():
            score += math.log(network[key]['cpt'][disease, value])
        logs[disease] = score
    shift = max(logs.values())
    weights = {d: math.exp(s - shift) for d, s in logs.items()}
    z = math.fsum(weights.values())
    return {d: v / z for d, v in weights.items()}


def enumerate_posterior(network, evidence, query='Disease'):
    """独立枚举全部联合赋值，仅供小网络验证。"""
    validate_evidence(network, query, evidence)
    keys = list(network)
    weights = dict.fromkeys(network[query]['domain'], 0.0)
    for values in product(*(network[k]['domain'] for k in keys)):
        assignment = dict(zip(keys, values))
        if any(assignment[k] != v for k, v in evidence.items()):
            continue
        joint = 1.0
        for key, node in network.items():
            joint *= node['cpt'][tuple(assignment[p] for p in node['parents']) + (assignment[key],)]
        weights[assignment[query]] += joint
    total = math.fsum(weights.values())
    if total <= 0:
        raise ValueError('零概率证据')
    return {k: v / total for k, v in weights.items()}
