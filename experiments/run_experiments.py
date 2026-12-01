"""固定设计的自动实验；先在验证集锁定参数，再一次性评估测试集。"""
import csv
import math
import platform
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bayes import estimate_network
from src.data_loader import ROOT, SEED, dump_json, load_course, split_validation
from src.decision_tree import build_tree, predict, tree_size
from src.evaluation import evaluate
from src.inference import infer, direct_posterior
from src.raw_data_loader import load_prepared

ALPHAS = [0.1, 1.0, 5.0]
TREES = [(2, 8), (4, 8), (None, 1)]


def csv_write(path, rows):
    """统一输出 UTF-8 CSV。"""
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timed_inference(network, evidence, order=None):
    """7 次推理中位数排除 JSON 写盘，另保留一次完整轨迹。"""
    times = [infer(network, evidence, order=order, trace=False)['milliseconds'] for _ in range(7)]
    result = infer(network, evidence, order=order)
    result['median_ms'] = statistics.median(times)
    return result


def numerical_derivation(network, evidence, alpha):
    """真实计数到未归一化权重和归一化的完整数字。"""
    weights, details = {}, {}
    for disease in network['Disease']['domain']:
        prior = network['Disease']['cpt'][disease,]
        weight = prior
        terms = []
        for key, value in evidence.items():
            node = network[key]
            p = node['cpt'][disease, value]
            terms.append({'feature': key, 'value': value, 'count': node['counts'].get((disease, value), 0),
                          'class_observed': node['observed'].get(disease, 0),
                          'domain_size': len(node['domain']), 'alpha': alpha, 'probability': p})
            weight *= p
        weights[disease] = weight
        details[disease] = {'class_count': network['Disease']['counts'][disease],
                            'training_n': network['Disease']['n'], 'prior': prior, 'terms': terms,
                            'weight': weight}
    z = math.fsum(weights.values())
    return {'evidence': evidence, 'classes': details, 'normalizer': z,
            'posterior': {d: w / z for d, w in weights.items()}}


def main():
    """执行课程复现、独立留出对比以及完整来源子集拓展。"""
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    course = load_course()
    raw = load_prepared()
    train, validation = split_validation(course['train'])
    course.update(train=train, validation=validation)
    summary, records, evaluations, selection = [], [], {}, {}

    def save_eval(dataset, name, split, metrics, rows, train_ms, size=None):
        """统一保存每个参数和每条病例的实际输出。"""
        key = f'{dataset}/{name}/{split}'
        evaluations[key] = dict(metrics, train_ms=train_ms, size=size)
        summary.append({'dataset': dataset, 'model': name, 'split': split, 'n': metrics['n'],
                        'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro_f1'],
                        'top3': metrics.get('top3', ''), 'mean_ms': metrics['mean_ms'], 'train_ms': train_ms,
                        'nodes': size['nodes'] if size else '', 'leaves': size['leaves'] if size else '',
                        'depth': size['depth'] if size else ''})
        records.extend(dict(dataset=dataset, model=name, split=split, **r) for r in rows)

    configs = {}
    # 所有候选配置先只看验证集，写盘锁定后再运行测试评估。
    for dataset, data in [('course', course), ('extended', raw)]:
        candidates = []
        for alpha in ALPHAS:
            start = time.perf_counter()
            bn = estimate_network(data['train'], data['features'], data['labels'], alpha)
            elapsed = (time.perf_counter() - start) * 1000
            name = f'BN-alpha{alpha:g}'
            classifier = lambda x, net=bn, fs=data['features']: infer(net, {k: v for k, v in x.items() if k in fs}, trace=False)['posterior']
            metrics, rows = evaluate(data['validation'], data['labels'], classifier, ranked=True)
            save_eval(dataset, name, 'validation', metrics, rows, elapsed)
            candidates.append((name, bn, classifier, True, elapsed, None, metrics['accuracy'], alpha))
        for depth, min_leaf in TREES:
            start = time.perf_counter()
            tree = build_tree(data['train'], data['features'], depth, min_leaf)
            elapsed = (time.perf_counter() - start) * 1000
            name = f'ID3-depth{depth}-leaf{min_leaf}'
            classifier = lambda x, tree=tree: predict(tree, x)['label']
            metrics, rows = evaluate(data['validation'], data['labels'], classifier)
            save_eval(dataset, name, 'validation', metrics, rows, elapsed, tree_size(tree))
            candidates.append((name, tree, classifier, False, elapsed, tree_size(tree), metrics['accuracy'], (depth, min_leaf)))
        best_bn = max((c for c in candidates if c[3]), key=lambda c: (c[6], -c[7]))
        best_tree = max((c for c in candidates if not c[3]), key=lambda c: (c[6], -c[5]['nodes']))
        selection[dataset] = {'bn': best_bn[0], 'alpha': best_bn[7], 'tree': best_tree[0],
                              'tree_parameters': best_tree[7], 'basis': 'validation accuracy; tie: smaller alpha / fewer nodes',
                              'train_n': len(data['train']), 'validation_n': len(data['validation']), 'test_n': len(data['test'])}
        configs[dataset] = (candidates, best_bn, best_tree)
    dump_json(out / 'selection.json', selection)
    for dataset, data in [('course', course), ('extended', raw)]:
        for name, model, classifier, ranked, elapsed, size, _, _ in configs[dataset][0]:
            metrics, rows = evaluate(data['test'], data['labels'], classifier, ranked)
            save_eval(dataset, name, 'test', metrics, rows, elapsed, size)
            print(dataset, name, f"accuracy={metrics['accuracy']:.4f}", flush=True)

    # 单独复现教程固定参数：全部4000训练，BN16特征、ID3额外年龄/性别；不参与选参。
    original = load_course()
    tutor_bn = estimate_network(original['train'], original['features'], original['labels'])
    all_features = dict(original['features'], age={'domain': ['未成年', '18–39', '40–64', '65+']},
                        sex={'domain': ['女', '男']})
    for name, depth, min_leaf in [('tutorial-pruned', 4, 8), ('tutorial-unpruned', None, 1)]:
        start = time.perf_counter()
        tree = build_tree(original['train'], all_features, depth, min_leaf)
        elapsed = (time.perf_counter() - start) * 1000
        metrics, rows = evaluate(original['test'], original['labels'], lambda x: predict(tree, x)['label'])
        save_eval('reproduction', name, 'test', metrics, rows, elapsed, tree_size(tree))
    metrics, rows = evaluate(original['test'], original['labels'],
                             lambda x: infer(tutor_bn, {k: x[k] for k in original['features']}, trace=False)['posterior'], True)
    save_eval('reproduction', 'tutorial-BN', 'test', metrics, rows, 0)

    # 人口学特征控制实验：相同3200训练，ID3增加年龄/性别，参数仍从原预设集合按验证集锁定。
    demographic = []
    for depth, leaf in TREES:
        tree = build_tree(train, all_features, depth, leaf)
        val, _ = evaluate(validation, course['labels'], lambda x: predict(tree, x)['label'])
        demographic.append((val['accuracy'], -tree_size(tree)['nodes'], depth, leaf, tree))
    demo = max(demographic, key=lambda c: (c[0], c[1]))
    metrics, rows = evaluate(course['test'], course['labels'], lambda x: predict(demo[4], x)['label'])
    save_eval('feature-control', f'ID3-18-depth{demo[2]}-leaf{demo[3]}', 'test', metrics, rows, 0, tree_size(demo[4]))

    case = original['test'][156]
    x = {k: case['x'][k] for k in original['features']}
    conditions = [('完整证据', x), ('隐藏COPD史', {k: v for k, v in x.items() if k != 'E_123'}),
                  ('隐藏四项', {k: v for k, v in x.items() if k not in ['E_123', 'E_88', 'E_97', 'E_94']}),
                  ('仅咳嗽与COPD史', {k: x[k] for k in ['E_201', 'E_123']}), ('无证据', {})]
    case_results = []
    for name, evidence in conditions:
        result = timed_inference(tutor_bn, evidence)
        case_results.append({'condition': name, 'evidence': evidence, **{k: v for k, v in result.items() if k != 'trace'}})
    dump_json(out / 'tutorial_case.json', {'case': case, 'results': case_results,
                                          'model': 'tutorial full4000 alpha1 BN16'})
    order_evidence = conditions[3][1]
    hidden = [k for k in original['features'] if k not in order_evidence]
    order_results = [timed_inference(tutor_bn, order_evidence, order) for order in [hidden, hidden[::-1]]]
    dump_json(out / 'order_comparison.json', order_results)
    dump_json(out / 'inference_trace.json', timed_inference(tutor_bn, conditions[1][1]))

    best_bn = configs['extended'][1][1]
    extended = raw['extended']
    positives = [k for k in raw['features'] if raw['features'][k]['type'] == 'B' and extended['x'][k] == 1]
    negatives = [k for k in raw['features'] if raw['features'][k]['type'] == 'B' and extended['x'][k] == 0]
    # 顺序由训练选定的特征次序及该病例的实际取值确定，不利用预测结果。
    stage_keys = [[], positives[:1], positives[:3], positives[:3] + negatives[:1], list(raw['features'])]
    stages = []
    for title, keys in zip(['先验', '一个阳性', '多个阳性', '加入阴性', '完整模型证据'], stage_keys):
        evidence = {k: extended['x'][k] for k in keys}
        result = timed_inference(best_bn, evidence)
        independent = direct_posterior(best_bn, evidence)
        assert max(abs(result['posterior'][d] - independent[d]) for d in independent) < 1e-10
        stages.append({'stage': title, 'evidence': evidence, **{k: v for k, v in result.items() if k != 'trace'}})
    detailed = numerical_derivation(best_bn, stages[3]['evidence'], selection['extended']['alpha'])
    ext_result = {'case': extended, 'candidates': raw['labels'], 'selection_rule': raw['meta']['selection'],
                  'parameters': selection['extended'], 'stages': stages, 'derivation': detailed,
                  'full_inference': timed_inference(best_bn, extended['x'])}
    dump_json(out / 'extended_case.json', ext_result)
    zeroes = []
    for dataset, data in [('course', course), ('extended', raw)]:
        for alpha in ALPHAS:
            net = next(c[1] for c in configs[dataset][0] if c[0] == f'BN-alpha{alpha:g}')
            case_x = (case if dataset == 'course' else extended)['x']
            posterior = infer(net, {k: v for k, v in case_x.items() if k in data['features']}, trace=False)['posterior']
            zero_terms = [(k, d, v) for k in data['features'] for d in data['labels'] for v in net[k]['domain']
                          if net[k]['counts'].get((d, v), 0) == 0]
            zeroes.append({'dataset': dataset, 'alpha': alpha, 'case_posterior': posterior,
                           'zero_frequency_terms': len(zero_terms),
                           'examples': [{'feature': k, 'disease': d, 'value': v, 'probability': net[k]['cpt'][d, v]}
                                        for k, d, v in zero_terms[:5]]})
    dump_json(out / 'smoothing_cases.json', zeroes)
    dump_json(out / 'evaluation.json', evaluations)
    csv_write(out / 'summary_results.csv', summary)
    csv_write(out / 'raw_results.csv', records)
    dump_json(out / 'environment.json', {'python': sys.version, 'platform': platform.platform(), 'seed': SEED,
                                        'test_policy': '预先固定所有对比配置，验证集锁定参数后一次性报告测试结果；不按测试集调参',
                                        'timing': '逐例perf_counter含推理但不含模型训练/文件IO/绘图；病例7次中位数；系统负载可能影响时间'})
    from make_figures import make_figures
    make_figures()
    print('All experiments saved.', flush=True)


if __name__ == '__main__':
    main()
