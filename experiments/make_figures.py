"""只从实际实验 JSON/CSV 制图。"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import ROOT, load_course
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'font.size': 10})


def make_figures():
    """生成证据、模型、混淆矩阵与拓展推导图。"""
    base = ROOT / 'results'
    out = base / 'figures'
    out.mkdir(exist_ok=True)
    def read(name):
        """读取本次真实结果JSON。"""
        return json.loads((base / name).read_text(encoding='utf-8'))
    def save(fig, name):
        """保存清晰的静态PNG并关闭画布。"""
        fig.tight_layout()
        fig.savefig(out / name, dpi=170, bbox_inches='tight')
        plt.close(fig)
    names = load_course()['labels']
    case = read('tutorial_case.json')['results']
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for d, name in names.items():
        ax.plot(range(len(case)), [100 * r['posterior'][d] for r in case], marker='o', label=name)
    ax.set(xticks=range(len(case)), xticklabels=[r['condition'] for r in case], ylabel='后验概率 / %',
           title='同一病例 test-156：观测证据条件与后验')
    ax.legend(ncol=3, fontsize=9)
    ax.grid(alpha=.2)
    save(fig, '01_evidence_conditions.png')
    ev = read('evaluation.json')
    selection = read('selection.json')
    chosen = [f'course/{selection["course"]["bn"]}/test'] + [f'course/ID3-depth{depth}-leaf{leaf}/test' for depth, leaf in [(2, 8), (4, 8), (None, 1)]]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(chosen))
    ax.bar(x - .18, [ev[k]['accuracy'] * 100 for k in chosen], width=.36, label='准确率')
    ax.bar(x + .18, [ev[k]['macro_f1'] * 100 for k in chosen], width=.36, label='Macro-F1')
    ax.set(xticks=x, xticklabels=['贝叶斯网络', 'ID3 深度2', 'ID3 深度4', 'ID3 无深度限制'],
           ylim=(0, 105), ylabel='分数 / %', title='相同16个特征、相同1000例测试集的模型对比')
    ax.legend()
    save(fig, '02_model_comparison.png')
    for dataset in ('course', 'extended'):
        for model in ('bn', 'tree'):
            key = f'{dataset}/{selection[dataset][model]}/test'
            metric = ev[key]
            labels = list(names.values()) if dataset == 'course' else ['胃食管反流', '稳定型心绞痛', '不稳定型心绞痛', '心包炎']
            fig, ax = plt.subplots(figsize=(7, 5))
            image = ax.imshow(metric['matrix'], cmap='Blues')
            ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
                   xlabel='预测类别', ylabel='真实类别', title=f'{dataset} / {model.upper()} 测试混淆矩阵（例）')
            plt.setp(ax.get_xticklabels(), rotation=25, ha='right')
            for i, row in enumerate(metric['matrix']):
                for j, value in enumerate(row):
                    ax.text(j, i, str(value), ha='center', va='center', color='white' if value > np.max(metric['matrix']) / 2 else '#172236')
            fig.colorbar(image, ax=ax, label='病例数 / 例')
            save(fig, f'confusion_{dataset}_{model}.png')
    ext = read('extended_case.json')
    fig, ax = plt.subplots(figsize=(9, 4.3))
    for disease, name in ext['candidates'].items():
        ax.plot(range(len(ext['stages'])), [100 * s['posterior'][disease] for s in ext['stages']], marker='o', label=name)
    ax.set(xticks=range(5), xticklabels=[s['stage'] for s in ext['stages']], ylabel='后验概率 / %',
           title=f'完整来源病例 {ext["case"]["id"]} 的逐步知识推导')
    ax.legend(ncol=2)
    ax.grid(alpha=.2)
    save(fig, '03_extended_stages.png')


if __name__ == '__main__':
    make_figures()
