"""Streamlit 教学界面：输入、知识表示、推理轨迹、ID3 与实验结果。"""
from html import escape
import json

import pandas as pd
import streamlit as st

from src.bayes import estimate_network
from src.data_loader import ROOT, load_course, split_validation
from src.decision_tree import build_tree, extract_rules, predict, tree_size
from src.inference import direct_posterior, infer
from src.raw_data_loader import load_prepared

NOTICE = '本系统仅用于人工智能课程教学与算法研究，不构成医疗建议或临床决策依据。'
ZH = {'E_105': '心梗或心绞痛史', 'E_218': '劳累加重、休息缓解', 'E_3': '心包炎史',
      'E_225': '早发心血管病家族史', 'E_69': '糖尿病', 'E_173': '烧心、反流感',
      'E_0': '近期病毒感染', 'E_215': '餐后加重', 'E_71': '高胆固醇',
      'E_217': '平卧加重、坐起缓解', 'E_13': '近两周进行性加重', 'E_104': '高血压'}

st.set_page_config(page_title='知识表达与推理实验室', page_icon='🔎', layout='wide')
st.markdown('<style>.block-container{padding-top:2rem;padding-bottom:2rem}h1{font-size:2rem!important}</style>', unsafe_allow_html=True)


@st.cache_data
def dataset(name):
    """读小型课程与派生子集，完整 CSV 不在网页重载时重复扫描。"""
    if name == '课程五分类':
        data = load_course()
        train, validation = split_validation(data['train'])
        data.update(train=train, validation=validation)
        return data
    return load_prepared()


@st.cache_resource
def models(name, alpha, depth, leaf):
    """仅用训练集建模，缓存按实际配置区分。"""
    data = dataset(name)
    net = estimate_network(data['train'], data['features'], data['labels'], alpha)
    tree = build_tree(data['train'], data['features'], depth, leaf)
    return net, tree


def value_name(spec, value):
    """解释三态和类别/多选集合，保留原代码供复核。"""
    if value is None:
        return '不知道'
    if spec['type'] == 'B':
        return '是' if value == 1 else '否'
    if value == '__OTHER__':
        return '训练未见的多选组合（OTHER）'
    meanings = spec.get('value_meaning', {})
    if spec['type'] == 'M':
        return ' + '.join(meanings.get(v, {}).get('en', v) for v in str(value).split('|'))
    return str(value)


def network_svg(features, evidence, names):
    """按实际变量与当前证据绘制疾病指向观测节点的星形 DAG。"""
    colors = {None: ('#edf0f4', '#687589'), 1: ('#e0f3eb', '#177452'), 0: ('#fff0e3', '#a45d19')}
    bits = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 410">',
            '<defs><marker id="arr" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7" fill="#bcc8d5"/></marker></defs>']
    for i, key in enumerate(features):
        x, y = 10 + (i % 4) * 190, 110 + (i // 4) * 74
        bits.append(f'<path d="M380,63 L{x + 85},{y}" stroke="#bcc8d5" stroke-width="1" marker-end="url(#arr)"/>')
    bits.append('<rect x="260" y="12" width="240" height="51" rx="10" fill="#1c3855"/><text x="380" y="43" text-anchor="middle" fill="white" font-size="17" font-family="Microsoft YaHei">疾病类别 Disease</text>')
    for i, (key, spec) in enumerate(features.items()):
        x, y = 10 + (i % 4) * 190, 110 + (i // 4) * 74
        value = evidence.get(key)
        color_key = value if spec['type'] == 'B' else (None if value is None else 1)
        bg, fg = colors[color_key]
        short = names[key][:13]
        text = value_name(spec, value)
        if len(text) > 20:
            text = '已知多选组合'
        bits.append(f'<rect x="{x}" y="{y}" width="175" height="56" rx="7" fill="{bg}" stroke="#d6dde6"/>')
        bits.append(f'<text x="{x+87}" y="{y+23}" text-anchor="middle" font-size="12" fill="#172b40" font-family="Microsoft YaHei">{escape(short)}</text>')
        bits.append(f'<text x="{x+87}" y="{y+43}" text-anchor="middle" font-size="11" fill="{fg}" font-family="Microsoft YaHei">{escape(key)} · {escape(text)}</text>')
    return ''.join(bits) + '</svg>'


with st.sidebar:
    st.title('实验配置')
    name = st.selectbox('数据集', ['课程五分类', '完整来源四分类'])
    data = dataset(name)
    features, labels = data['features'], data['labels']
    names = {k: ZH.get(k, v['name']) if name != '课程五分类' else v['name'] for k, v in features.items()}
    cases = data['test'] if name == '课程五分类' else [data['extended']] + [r for r in data['test'] if r['id'] != data['extended']['id']]
    case_index = st.selectbox('测试病例', range(len(cases)), index=156 if name == '课程五分类' else 0,
                             format_func=lambda i: f"{cases[i]['id']} · {cases[i]['age']}岁 · {cases[i]['sex']}", key=f'case_{name}')
    case = cases[case_index]
    st.caption('病例行号与真实标签不作为模型输入。')
    alpha = st.selectbox('拉普拉斯平滑系数 α', [.1, 1.0, 5.0])
    reverse = st.selectbox('变量消元顺序', ['正序', '逆序'])
    max_depth = st.selectbox('ID3 最大深度', [4, 2, 6, None], format_func=lambda d: '不限制' if d is None else str(d))
    min_leaf = st.number_input('ID3 最小叶样本数', min_value=1, max_value=100, value=8, step=1)
    st.divider()
    st.caption(f"训练 {len(data['train']):,} / 验证 {len(data['validation']):,} / 测试 {len(data['test']):,}")
    st.caption('默认树用于短路径教学；验证集推荐参数及测试结果见“实验评估”。')

prefix = f'{name}:{case["id"]}:'
for k in features:
    if prefix + k not in st.session_state:
        st.session_state[prefix + k] = case['x'].get(k)


def reset_case(unknown=False):
    """重置为原始病例或将所有证据设置为未观测。"""
    for key in features:
        st.session_state[prefix + key] = None if unknown else case['x'].get(key)


st.title('知识表达与推理 · 疾病分类实验')
st.caption('贝叶斯网络 / 精确变量消元 / ID3 规则路径')
st.info(NOTICE)
tabs = st.tabs(['病例与证据', '贝叶斯推理', 'ID3 路径', '实验评估', '拓展推导'])
with tabs[0]:
    a, b = st.columns([3, 1])
    with a:
        st.subheader(f"输入病例：{case['id']}")
        st.write(f"{case['age']} 岁 · {case['sex']} · 已知值会限制因子，不知道会参与边缘化。")
    with b:
        st.button('重置病例', on_click=reset_case, width='stretch')
        st.button('全部设为不知道', on_click=reset_case, args=(True,), width='stretch')
    columns = st.columns(4)
    for i, (key, spec) in enumerate(features.items()):
        with columns[i % 4]:
            options = [None] + ([1, 0] if spec['type'] == 'B' else list(spec['domain']))
            st.selectbox(f'{names[key]} · {key}', options, key=prefix + key,
                         format_func=lambda v, spec=spec: value_name(spec, v),
                         help=spec['name'])
    with st.expander('数据来源、真实标签与输入分离说明'):
        st.write(f"原始记录标签：{labels[case['label']]}。编辑证据后，该标签仅作来源参考，不作为自定义输入的金标准；标签始终不参与推理。")
        st.write('完整来源病例的未列二元项按未合成处理为0；类别/多选未列项按数据定义默认值。此规则仅适用于完整合成快照；手工输入的不知道始终省略。')
        if 'source' in case:
            st.json({k: case[k] for k in ['source', 'data_row', 'csv_line', 'evidences']})

evidence = {k: st.session_state[prefix + k] for k in features if st.session_state[prefix + k] is not None}
net, tree = models(name, alpha, max_depth, int(min_leaf))
hidden = [k for k in features if k not in evidence]
result = infer(net, evidence, order=hidden[::-1] if reverse == '逆序' else hidden)
posterior = result['posterior']
prediction = predict(tree, evidence)

with tabs[1]:
    top = result['ranking'][0]
    shown_probability = '>99.999%' if posterior[top] > .99999 else f'{posterior[top]:.3%}'
    st.subheader(f"后验排序首位：{labels[top]} · {shown_probability}")
    cols = st.columns(4)
    for col, title, value in zip(cols, ['已观测证据', '隐藏变量消元', '最大中间因子', '推理时间'],
                                 [f'{len(evidence)} / {len(features)}', str(result['eliminations']),
                                  f"{result['max_factor_rows']} 行", f"{result['milliseconds']:.3f} ms"]):
        col.metric(title, value)
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown('**知识表达：疾病 → 症状与风险因素**')
        st.image(network_svg(features, evidence, names), width='stretch')
        st.caption('绿色：已知阳性/类别取值；橙色：已知阴性；灰色：不知道。箭头表示概率依赖，不代表医学因果。')
    with right:
        st.markdown('**疾病后验分布（%）**')
        frame = pd.DataFrame({'疾病': [labels[d] for d in result['ranking']],
                              '后验概率 / %': [posterior[d] * 100 for d in result['ranking']]})
        st.bar_chart(frame.set_index('疾病'), horizontal=True, height=220, color='#2d7191', sort=False)
        st.dataframe(frame, hide_index=True, width='stretch', height=214)
    st.markdown('**变量消元：选择真实运算步骤**')
    def step_label(i):
        """提供步骤操作与变量说明。"""
        step = result['trace'][i]
        return f"{i + 1:02d} · {step['operation']} · {step.get('variable', step.get('node', step.get('stage', '归一化')))}"
    step_i = st.selectbox('推理步骤', range(len(result['trace'])), format_func=step_label)
    step = result['trace'][step_i]
    table = step.get('output', step.get('scaled_weights', {}))
    if table:
        st.caption(f"输出因子 scope={table['scope']}，{table['rows']} 行；multiply 步骤的数值按统一系数缩放。")
        st.dataframe(table['table'], hide_index=True, width='stretch', height=180)
    with st.expander('展开该步骤的完整输入、输出与缩放参数'):
        st.json(step, expanded=2)
    with st.expander('先验、CPT 与独立校验'):
        key = st.selectbox('检查 CPT 变量', list(features))
        st.dataframe([{'疾病': labels[d], '取值': value_name(features[key], v),
                       '训练频数': net[key]['counts'].get((d, v), 0), 'P(证据|疾病)': p}
                      for (d, v), p in net[key]['cpt'].items()], hide_index=True)
        independent = direct_posterior(net, evidence)
        st.write(f"与独立对数公式最大误差：{max(abs(posterior[d] - independent[d]) for d in posterior):.3g}")
        st.write(f"log P(证据) = {result['log_normalizer']:.8f}；P(证据) = {result['normalizer']:.8g}。缩放值和缩放系数均保存在轨迹中。")
    st.download_button('下载当前推理 JSON', json.dumps(result, ensure_ascii=False, indent=2), 'inference.json', 'application/json')

with tabs[2]:
    st.subheader(f"ID3 预测：{labels[prediction['label']]}")
    size = tree_size(tree)
    st.caption(f"实际训练树 {size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}；下图只显示当前病例路径。")
    if prediction['fallback']:
        st.warning('在未知证据或未见分支处停止，回退到当前节点多数类。')
    left, right = st.columns([1, 1.3])
    with left:
        dot = ['digraph Path { rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#eaf1f7", fontname="Microsoft YaHei"];']
        for i, step in enumerate(prediction['path']):
            label = f"{names[step['feature']]}\n样本 n={step['n']}"
            dot.append(f'n{i} [label={json.dumps(label, ensure_ascii=False)}];')
            edge = value_name(features[step['feature']], step['value'])
            dot.append(f'n{i} -> n{i+1} [label={json.dumps(edge, ensure_ascii=False)}];')
        end = len(prediction['path'])
        dot.append(f'n{end} [label={json.dumps(labels[prediction["label"]] + chr(10) + "n=" + str(prediction["n"]), ensure_ascii=False)}, fillcolor="#d8eee4"]; }}')
        st.graphviz_chart('\n'.join(dot), width='stretch', height=430)
    with right:
        st.markdown('**判断特征、分支与样本数**')
        path_rows = [{'特征': names[p['feature']], '取值': value_name(features[p['feature']], p['value']),
                      '到达样本': p['n'], '下一分支样本': p['next_n'], '状态': p['reason']} for p in prediction['path']]
        st.dataframe(path_rows, hide_index=True, width='stretch')
        conditions = [f"{names[p['feature']]}={value_name(features[p['feature']], p['value'])}"
                      for p in prediction['path'] if not p['fallback']]
        st.code('IF ' + (' AND '.join(conditions) or 'TRUE') + '\nTHEN ' + labels[prediction['label']], language='text')
        st.write(f"当前节点多数类频率 {prediction['frequency']:.2%}，覆盖训练样本 {prediction['n']} 条。")
        st.caption('该比例是相应训练节点内的经验频率，未作临床概率校准。')
    with st.expander('全部叶节点 IF–THEN 规则'):
        for rule in extract_rules(tree):
            text = ' AND '.join(f'{names[k]}={value_name(features[k], v)}' for k, v in rule['conditions'])
            st.text(f"IF {text or 'TRUE'} THEN {labels[rule['label']]}；n={rule['n']}，频率={rule['frequency']:.1%}")

with tabs[3]:
    st.subheader('固定实验设计 · 验证集选参 · 测试集评估')
    st.write('下表读取已保存的批量实验，不随侧栏探索参数改动。公平对比中两种模型使用相同特征；教程复现单独列出。')
    metrics_path = ROOT / 'results/summary_results.csv'
    if metrics_path.exists():
        st.dataframe(pd.read_csv(metrics_path), hide_index=True, width='stretch')
        st.image(str(ROOT / 'results/figures/02_model_comparison.png'))
        with st.expander('验证集锁定的配置'):
            st.json(json.loads((ROOT / 'results/selection.json').read_text(encoding='utf-8')))
    else:
        st.warning('请先运行 python experiments/run_experiments.py')

with tabs[4]:
    st.subheader('完整 DDXPlus 来源 · 测试新病例逐步推导')
    ext_path = ROOT / 'results/extended_case.json'
    if ext_path.exists():
        ext = json.loads(ext_path.read_text(encoding='utf-8'))
        st.write(f"来源 {ext['case']['source']}，数据行 {ext['case']['data_row']}（含表头物理行 {ext['case']['csv_line']}），{ext['case']['age']}岁，{ext['case']['sex']}。")
        st.caption(ext['selection_rule'] + '；此处为保存的验证集推荐模型结果，独立于侧栏参数。')
        st.dataframe([{'阶段': stage['stage'], '证据数': len(stage['evidence']),
                       **{label: stage['posterior'][d] for d, label in ext['candidates'].items()}}
                      for stage in ext['stages']], hide_index=True, width='stretch')
        st.image(str(ROOT / 'results/figures/03_extended_stages.png'))
        with st.expander('真实训练计数、条件概率、未归一化权重及归一化'):
            st.json(ext['derivation'], expanded=3)
        st.write(f"仅用于事后核对的真实标签：{ext['candidates'][ext['case']['label']]}。完整模型证据预测：{ext['candidates'][ext['full_inference']['ranking'][0]]}。")
    else:
        st.warning('尚未生成拓展实验结果。')
