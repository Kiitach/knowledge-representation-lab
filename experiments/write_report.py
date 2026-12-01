"""根据实际实验 JSON 生成公开报告，可选生成含学生信息的本地提交稿。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import ROOT

REPO = 'https://github.com/Kiitach/knowledge-representation-lab'


def main():
    """不推断实验数字，也不将本地学生身份固化到公开脚本。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student-id')
    parser.add_argument('--student-name')
    args = parser.parse_args()
    report = ROOT / 'report'
    report.mkdir(exist_ok=True)
    for folder in ['screenshots', 'figures']:
        (report / 'assets' / folder).mkdir(parents=True, exist_ok=True)
    for file in ['01_input.png', '02_bayes.png', '03_tree.png', '04_extended.png']:
        shutil.copy2(ROOT / 'output/playwright' / file, report / 'assets/screenshots' / file)
    for file in ['02_model_comparison.png', '03_extended_stages.png']:
        shutil.copy2(ROOT / 'results/figures' / file, report / 'assets/figures' / file)
    def read(name):
        """读取已完成的实际实验结果。"""
        return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))
    ev = read('evaluation.json')
    ext = read('extended_case.json')
    order = read('order_comparison.json')
    rows = []
    for model, label in [('BN-alpha0.1', '贝叶斯 α=0.1'), ('ID3-depth2-leaf8', 'ID3 深度2/叶8'),
                         ('ID3-depth4-leaf8', 'ID3 深度4/叶8'), ('ID3-depthNone-leaf1', 'ID3 无预剪枝')]:
        m = ev[f'course/{model}/test']
        size = m['size']
        rows.append(f"| {label} | {m['accuracy']:.1%} | {m['macro_f1']:.3f} | {m['mean_ms']:.4f} | {str(size['nodes']) if size else '—'} |")
    model_table = '\n'.join(rows)
    details = ext['derivation']
    numeric_rows = []
    for d, values in details['classes'].items():
        counts = '/'.join(str(t['count']) for t in values['terms'])
        numeric_rows.append(f"| {ext['candidates'][d]} | {counts} | {values['weight']:.9g} | {details['posterior'][d]:.9g} |")
    numeric_table = '\n'.join(numeric_rows)
    body = fr'''## 1. 实验目的与任务理解

本实验把合成病例转换为可查询的知识结构，观察证据如何改变疾病排序。先完整阅读教师教程及核心 Python 实现，再实际操作 Playground 的病例、三态证据、推理步骤、剪枝与评估。贝叶斯网络展示概率知识，ID3 展示判断规则；两者均从零编写核心算法。

## 2. 算法原理

### 2.1 贝叶斯网络知识表达

疾病节点指向证据节点，图为有向无环图。疾病保存先验，证据保存条件概率表 CPT。星形结构采用“给定疾病后，各证据条件独立”的假设，联合分布为 $P(D,E)=P(D)\prod_iP(E_i\mid D)$。这些依赖边用于概率分解，不能据此断言医学因果。相关症状可能重复贡献信息，使后验过度集中。

### 2.2 贝叶斯网络推理

训练频数经加性平滑得到 $P(E_i=v\mid D=d)=(n_{{d,v}}+\alpha)/(n_d+K_i\alpha)$； $K_i$ 为变量取值数，类别和多选组合不能统一套用二元分母。先验也平滑，再按贝叶斯公式归一化。

```text
初始因子 ← 每个节点的 CPT
restrict：固定观测值，保留未知变量
逐个隐藏变量：multiply 相关因子，再 sum_out
multiply 剩余因子；normalize 得到疾病后验
```

因子以变量顺序和赋值权重表表示。连乘后统一除以最大值并累计对数缩放系数，保留可恢复的归一化常数，避免大量证据使后验计算下溢。另用不调用因子运算的对数直接公式与小网络全枚举独立校验。

### 2.3 ID3 决策树

熵 $H=-\sum_dp_d\log_2p_d$ 衡量标签混杂度，信息增益为父熵减子节点加权熵。递归选择增益最大的合格特征；达到深度、纯节点或无正增益时停止，每个子分支须满足最小叶样本数。预测沿分支生成 IF–THEN 规则；未知值回退当前节点多数类。叶内类别比例仅为训练频率。

## 3. 数据集与数据处理

课程文件为安全解析的 JSON 包装，含五病、16 个二元证据，训练4000例、测试1000例；位掩码解码，年龄分四组，性别0女1男。主实验把训练来源分为3200/800训练与验证，种子20261201。

本地逐文件扫描得到训练1,025,602例、测试134,529例、49病，证据定义为208个二元、10个类别和5个多选；没有本地验证文件。拓展四类各蓄水池抽取训练来源600例、测试150例，分成1920/480/600。二元项按训练信息增益选12个，加入疼痛强度、疼痛性质组合、年龄、性别，共16个变量。多选集合整体编码，训练未见组合归 OTHER，避免把互相关联的选项伪装成独立事件。

依据官方合成机制与证据列表定义，本项目把记录作为合成快照：未列二元项解释为未合成的0，类别及多选使用定义的默认值；这不是现实病历缺失规则。界面“不知道”另用省略键。标签、鉴别诊断答案、初始证据和行号均不进入特征。仅训练集估计参数，验证集选参后才评估测试集；抽样记录的完整原始输入无跨集合重复。原文件哈希前后核对，保持只读。

## 4. 系统设计与实现

`data_loader`、`raw_data_loader` 负责解析和溯源，`bayes` 估计 CPT，`inference` 执行通用因子运算，`decision_tree` 建树并提取规则，`evaluation` 记录逐例指标。Streamlit 调用同一算法，实验脚本批量保存 CSV、JSON、轨迹与图表。核心限制操作为：

```python
fixed = initial.restrict(evidence)
reduced = merged.sum_out(variable)
```

沿用此前作业的 `src/tests/experiments/results/report/verification` 组织和 unittest。教师提供模型思想与复现基准；本项目增加多值处理、独立校验、验证选参、来源行号和交互轨迹，未直接提交参考项目。

## 5. 可视化界面与运行效果

图1展示病例选择和三态输入，侧栏调整平滑、消元顺序与树约束。图2显示实际 DAG、后验柱图及可选择的因子表；阳性、阴性和未知用不同颜色。图3只绘当前真实树路径，附样本数与规则。图4切换到完整来源病例，仍调用相同推理核心。四图均由本地实际页面自动截取。

![图1：病例与证据输入](assets/screenshots/01_input.png)

图1　病例选择与证据编辑。

![图2：贝叶斯网络与推理](assets/screenshots/02_bayes.png)

图2　知识表达、后验与中间因子。

![图3：ID3路径](assets/screenshots/03_tree.png)

图3　实际训练树的病例路径与规则。

![图4：拓展病例](assets/screenshots/04_extended.png)

图4　完整来源新病例的推理结果。

## 6. 实验设计与结果分析

### 6.1 实验环境与评价指标

实际环境为 Windows、Python 3.14.10、Streamlit 1.67.0。准确率、Macro-F1、各类召回率与混淆矩阵来自逐例记录；贝叶斯另报 Top-3。时间使用 perf_counter，不含训练、文件写入和制图；病例对比取七次中位数。

### 6.2 不同证据条件对比

教程病例 test-156 的上呼吸道感染后验在完整、隐藏COPD史、隐藏四项时均超过99.999%；只保留咳嗽和COPD史时降为36.328%，无证据时回到20%。消元次数依次为0、1、4、14、16。隐藏单项几乎不变，说明其他证据已占主导；不能假定删证据必然改变首位。未知项对所有取值求和，阴性则只保留0行，因此二者不同。

### 6.3 参数与模型对比

固定教程设置、全部4000训练的独立复现为贝叶斯97.8%、预剪枝树85.8%、无预剪枝树96.5%，与教师基准一致。表1则是另留验证集后的相同16特征公平比较。

表1　课程主实验测试结果（1000例）。

| 模型 | 准确率 | Macro-F1 | 平均预测/ms | 节点数 |
|---|---:|---:|---:|---:|
{model_table}

α=0.1、1、5的课程测试准确率为97.9%、97.7%、97.4%；配置在验证集锁定，不按测试结果调整。正、逆消元的最大因子均10行，中位数为{order[0]['median_ms']:.3f}/{order[1]['median_ms']:.3f} ms，后验一致；星形网络隐藏叶节点各自求和，顺序收益很小。ID3三组配置分别7/17/215节点、4/9/108叶，深度2/4/16。加入年龄性别的18特征对照为96.7%，未优于16特征树。

![图5：模型性能对比](assets/figures/02_model_comparison.png)

图5　相同特征与测试集下的模型性能。

### 6.4 实验结果讨论

强预剪枝使规则简短，也会欠拟合；无预剪枝树在本划分表现较好，不能概括为越深越好。拓展贝叶斯为93.833%、ID3为88.667%，三个α的分类准确率相同，但后验与零频项概率不同。两种模型输入相同；树的路径短，当前实现预测更快。等量抽样先验和高置信后验均不能当作人群发病率或临床确诊率。

## 7. 拓展实验：完整 DDXPlus 数据集的新病例知识推导

### 7.1 病例来源

固定选择原 `test.csv` 第1数据行，即含表头第2行，49岁女性，真实标签为胃食管反流。该记录不参与训练，也不在600例评估样本中，是额外固定的测试展示病例，不按预测正确与否筛选。候选为胃食管反流、稳定型心绞痛、不稳定型心绞痛、心包炎，全部不同于课程五病；用途是解释机制，不代表总体性能。

### 7.2 病例证据与候选疾病

实际记录包含烧心反流感、平卧加重坐起缓解、疼痛等级6和多项疼痛性质。模型中的心梗/心绞痛史为阴性。完整原始证据列表及未入模项保存在 `extended_case.json`，所谓“完整模型证据”仅指16个选定变量。

### 7.3 逐步知识推导

各类训练480例，α=0.1，先验均为 $(480+0.1)/(1920+0.4)=0.25$。依次加入烧心E_173=1、体位E_217=1、病史E_105=0。表2的计数按此顺序，分母均480.2。

表2　三项代表证据的可复核推导。

| 候选疾病 | 训练计数 | 未归一化权重 | 归一化后验 |
|---|---:|---:|---:|
{numeric_table}

胃食管反流三项似然为377.1/480.2、314.1/480.2、480.1/480.2，故

$$
w_{{GERD}}=0.25\times0.785297793\times0.654102457\times0.999791753=0.128389562
$$

四项权重求和 $Z=0.128426106$，相除得到0.999715449；这与限制因子后相乘、隐藏项求和、最终归一化的结果一致。完整表保留未四舍五入的频数、似然、权重和概率。

### 7.4 推理结果与分析

图6中胃食管反流由25%升至99.920509%，加入体位证据后为99.971531%，加入病史阴性后为99.971545%，完整16项后为99.999936%。体位证据也常见于心包炎，使其成为第二候选；最终心包炎约0.000063892%，两种心绞痛更低。预测与真实标签一致，仍受候选集合、合成机制和条件独立假设限制。

![图6：逐步知识推导](assets/figures/03_extended_stages.png)

图6　真实留出病例的证据逐步加入实验。

## 8. 项目总结与心得

本次过程把“频数—CPT—因子—后验”连接起来，也显示树规则和概率分布回答不同问题。实际遇到整数定义与字符串编码不一致，统一编码后加入测试；截图检查发现 SVG 未显示，改用图像组件并重新截取。32项测试覆盖枚举、直接公式、数值稳定和真实界面会话。结果还说明，机制展示与预测评估需要分别检验。单个病例的推导可复核，并不意味着所有疾病都被覆盖；合成子集中的高准确率也不能替代临床验证。保留错分记录与边界条件，比只展示正确病例更有学习价值。AI辅助完成搭建与核验，不能据此声称已由学生独立掌握所有实现。后续可检验相关证据建模和概率校准，扩大疾病范围；当前先确保结果可重现。本系统仅用于人工智能课程教学与算法研究，不构成医疗建议或临床决策依据。

## 9. 参考资料

1. [教师 Python 教程](https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html)。
2. [教师交互工作台](https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html)。
3. [DDXPlus 官方说明](https://github.com/mila-iqia/ddxplus)及[英文数据发布页（CC BY 4.0）](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585)。
4. [本项目源代码与实验结果]({REPO})。
'''
    heading = '# 知识表达与推理实验报告——基于贝叶斯网络的疾病诊断系统\n\n'
    metadata = f'课程名称：人工智能导论　日期：2026 年 12 月 1 日  \nGitHub 项目：[knowledge-representation-lab]({REPO})\n\n'
    (report / '实验报告_公开版.md').write_text(heading + metadata + body, encoding='utf-8')
    if args.student_id and args.student_name:
        identity = f'学号：{args.student_id}　姓名：{args.student_name}  \n'
        path = report / f'{args.student_id}_{args.student_name}_知识表达与推理实验报告.md'
        path.write_text(heading + identity + metadata + body, encoding='utf-8')
        print('Local submission report generated.')
    print('Public report generated from real results.')


if __name__ == '__main__':
    main()
