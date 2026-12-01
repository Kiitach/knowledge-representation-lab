"""仅将 x 传给分类器，标签只用于独立评估。"""
import time


def evaluate(rows, labels, classifier, ranked=False):
    """记录逐例预测、准确率、宏 F1、召回率、混淆矩阵和实测时间。"""
    keys = list(labels)
    index = {d: i for i, d in enumerate(keys)}
    matrix = [[0] * len(keys) for _ in keys]
    raw = []
    top3 = 0
    for row in rows:
        start = time.perf_counter()
        result = classifier(row['x'])
        elapsed = (time.perf_counter() - start) * 1000
        ranking = sorted(result, key=lambda d: -result[d]) if ranked else [result]
        prediction = ranking[0]
        matrix[index[row['label']]][index[prediction]] += 1
        top3 += row['label'] in ranking[:3]
        raw.append({'id': row['id'], 'actual': row['label'], 'predicted': prediction,
                    'correct': int(prediction == row['label']), 'milliseconds': elapsed})
    f1, recall = [], {}
    for i, d in enumerate(keys):
        tp = matrix[i][i]
        actual, predicted = sum(matrix[i]), sum(r[i] for r in matrix)
        f1.append(2 * tp / (actual + predicted) if actual + predicted else 0)
        recall[d] = tp / actual if actual else 0
    metrics = {'n': len(rows), 'accuracy': sum(r['correct'] for r in raw) / len(rows),
               'macro_f1': sum(f1) / len(f1), 'recall': recall, 'matrix': matrix,
               'labels': keys, 'mean_ms': sum(r['milliseconds'] for r in raw) / len(raw)}
    if ranked:
        metrics['top3'] = top3 / len(rows)
    return metrics, raw
