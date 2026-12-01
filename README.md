# 知识表达与推理课程实验

基于 DDXPlus 合成病例，从零实现贝叶斯网络、通用离散变量消元与 ID3 决策树。通过可编辑的三态证据、真实中间因子、规则路径与留出实验，展示知识表达和推理的区别。

**本系统仅用于人工智能课程教学与算法研究，不构成医疗建议或临床决策依据。** 后验以当前候选集合及合成数据模型为条件；不代表真实人群发病率。项目不提供治疗方案。

[GitHub 仓库](https://github.com/Kiitach/knowledge-representation-lab) · [实验报告（公开版）](report/实验报告_公开版.md) · [要求映射与验收证据](verification/requirements_mapping.md)

## 环境与启动

依赖要求 Python 3.11.5+，推荐 Python 3.12+；开发与完整验证使用 Windows、Python 3.14.10。核心算法仅用标准库；Streamlit、Matplotlib 用于界面和图表，Markdown 两个依赖用于报告预览检查。

在项目根目录执行：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py --server.port 8513
```

浏览器打开 [本地实验界面](http://localhost:8513)。Linux/macOS 将 `.venv/Scripts/python.exe` 换成 `.venv/bin/python`。克隆后已包含小型教学与派生子集，不需要完整原始 CSV 即可启动两种数据集、加载病例、修改证据、查看推理与规则。参数变更会重新训练当前配置，批量评估页读取固定实验结果并明确区分。

## 算法与功能

- 星形贝叶斯网络：训练计数、疾病先验、多基数 CPT、加性平滑与归一化检查。
- 通用因子 `restrict / multiply / sum_out / normalize`；变量消元记录输入、乘积、缩放、求和和最终归一化。
- 每次乘法统一缩放并累计对数系数；独立对数后验公式和小网络枚举验证，支持不同合法消元顺序。
- ID3：熵与信息增益、最大深度、最小叶样本数、确定性多数类、未知分支回退、节点统计、真实决策路径和叶规则。
- Streamlit：课程/完整来源子集切换、病例载入与重置、是/否/不知道、类别/多选组合输入、DAG、后验图、逐步因子、ID3 路径、实验评估及新病例推导。

## 数据来源、范围与许可

官方来源：[DDXPlus 说明](https://github.com/mila-iqia/ddxplus)、[英文发布页](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585)。数据集由 Arsene Fansi Tchango、Rishab Goel、Zhi Wen、Julien Martel、Joumana Ghosn 发布，属于合成病例数据，按 **CC BY 4.0** 使用。课程来源：[教师教程](https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html)、[Playground](https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html)。详细署名及派生处理见 [data/NOTICE.md](data/NOTICE.md)。

| 实验 | 训练 | 验证 | 测试 | 输入 |
|---|---:|---:|---:|---|
| 课程固定教程复现 | 4000 | 不选参 | 1000 | BN16；ID3另加年龄/性别 |
| 课程公平主实验 | 3200 | 800 | 1000 | 两模型相同16个二元项 |
| 完整来源四分类子集 | 1920 | 480 | 600 | 两模型相同16个变量 |

本地完整来源核对为训练1,025,602条、测试134,529条、49种疾病；未发现本地独立验证 CSV，不能将官方约130万总规模误当成本地文件数量。原始文件只读，未纳入 Git。完整来源子集候选为胃食管反流、稳定型心绞痛、不稳定型心绞痛、心包炎；对每类完整扫描蓄水池取训练来源600条、测试150条。种子20261201，训练来源再分层划出20%验证集。

二元特征由训练信息增益选12个，另加疼痛强度、疼痛性质整组选项、年龄、性别。M型多选整组作为离散类别，训练观察组合109种，另加 OTHER，共110个值；未见组合统一映射，CPT按110值平滑。该编码保留组内依赖，但对稀有组合泛化有限。官方症状层次关系未全部进入星形结构。

完整合成快照未列二元项按“未合成”编码0，类别/多选未列项按定义默认值。这是本项目的明确数据约定，不能迁移为现实病历缺失处理规则。交互未知始终省略证据键。课程位掩码0按课程定义解码。`PATHOLOGY`、`DIFFERENTIAL_DIAGNOSIS`、`INITIAL_EVIDENCE`、编号均不进入模型特征。

## 自动测试与复现实验

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe experiments/run_experiments.py
```

实际 **32项测试通过**，含5项 Streamlit 实际会话检查。另在不继承系统包的全新虚拟环境中，仅按 `requirements.txt` 安装后再次32项通过，见 `verification/reproduction_environment.json`。只有原始记录核对测试依赖完整CSV；未配置原始目录时会明确 skip，其余测试可用仓库数据运行。实验脚本固定遍历α=0.1/1/5、ID3深度2/4/不限制，先在验证集选参并写 `selection.json`，然后评估预设测试对照，不根据测试结果改配置。`results/raw_results.csv` 保存逐例预测与计时；`summary_results.csv` 保存配置统计；`evaluation.json` 包含混淆矩阵、Macro-F1、逐类召回和BN Top-3。

当前主要结果：

| 测试任务 | 贝叶斯网络 | ID3 深度4/叶8 | 无预剪枝 ID3 |
|---|---:|---:|---:|
| 教程固定复现 | 97.8% | 85.8% | 96.5% |
| 课程公平主实验 | 97.9% | 85.8% | 97.5% |
| 完整来源四分类 | 93.833% | 84.833% | 88.667% |

课程公平实验中18特征ID3对照为96.7%，16特征为97.5%，因此不能把人口学特征越多解释为必然提升。强预剪枝在此划分出现欠拟合；这些结果只适用于当前合成子集。

## 完整数据获取与重新抽样

从官方英文发布页获得训练、测试CSV及两个定义JSON，解压后按以下名称放入同一目录：`train.csv`、`test.csv`、`release_evidences.json`、`release_conditions.json`。官方发布的长文件名可复制并重命名为上述名称；无需修改CSV内容。可下载官方验证文件，但当前复现流程仅使用本地两文件来源内的训练/验证划分。

```powershell
$env:DDXPLUS_DIR = '你的数据目录'
.venv/Scripts/python.exe experiments/prepare_data.py
.venv/Scripts/python.exe experiments/run_experiments.py
```

也可运行 `experiments/prepare_data.py --raw-dir '你的数据目录'`；默认检查项目相邻的 `ddxplus-raw`，支持再嵌套一层同名目录。流式扫描不一次性载入全量CSV。抽样来源行号、文件大小、SHA-256与疾病分布见 `verification/raw_inventory.json`；官方版本可能更新，下载版本与哈希不同会影响复现，不应冒称同一份文件。

## 新病例与知识推导

`results/extended_case.json` 固定展示测试文件第1数据行（含表头第2行），49岁女性，真实标签胃食管反流，不参与训练。该病例也不在600例评估抽样中，因此完整来源实际保留3000条训练/验证/评估记录及额外1条测试展示病例。规则是选择文件首个属于预定四类的病例，不看预测结果。

在界面选择“完整来源四分类”并保留首个病例，或打开“拓展推导”。烧心E_173=1、体位E_217=1、心梗/心绞痛史E_105=0的GERD训练计数为377/314/480，各类训练480条，α=0.1。代表性三项推导权重0.128389562，归一化常数0.128426106，后验99.971545%；完整16项后验99.999936%，与真实标签一致。其余候选完整排序、全部阶段、概率参数与未舍入数值均保留，不能把该展示病例当作性能证明。

## 项目目录

```text
src/                 数据、BN、变量消元、ID3、评估
app.py               唯一交互界面
data/                课程数据与小型派生子集、数据署名
tests/               核心与界面会话测试
experiments/         抽样、批量实验、制图、报告、交付检查
results/             逐例CSV、汇总、评估、病例、完整轨迹、7张图表
report/              公开报告、本地提交稿（不入Git）、4张真实截图与报告选图
verification/        要求映射、教程观察、测试及交付检查证据
reference/           本地参考材料（不入Git）
```

![病例输入](report/assets/screenshots/01_input.png)

图1　实际运行的病例证据输入。

![贝叶斯推理](report/assets/screenshots/02_bayes.png)

图2　实际网络与后验、因子步骤；更多截图见报告。

## 实验边界

使用标准库从零训练和推理，没有调用第三方封装的BN或决策树算法。核心代码参考课程思想，未将完整参考项目当作个人提交。真实标签只用于训练目标、核对与评估；候选疾病集合本身也是一个强约束，遗漏真实病类时本系统无法发现该病。后验未经临床校准；ID3节点比例只是训练频率。原始大型数据、虚拟环境、参考项目、临时日志及含身份信息的本地正式报告均未发布。

## 参考资料

- [教师 Python 从零实现教程](https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html)
- [教师交互工作台](https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html)
- [DDXPlus 官方仓库](https://github.com/mila-iqia/ddxplus)
- [DDXPlus 英文数据发布与许可](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585)
