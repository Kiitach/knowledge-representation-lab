# 数据来源与许可

DDXPlus: A New Dataset For Automatic Medical Diagnosis，Arsene Fansi Tchango、Rishab Goel、Zhi Wen、Julien Martel、Joumana Ghosn，NeurIPS 2022 Datasets and Benchmarks。

- [作者官方说明](https://github.com/mila-iqia/ddxplus)
- [英文数据发布页](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585)
- [CC BY 4.0 许可](https://creativecommons.org/licenses/by/4.0/)
- 核对日期：2026-12-01。官方发布页明确标记CC BY 4.0；本地没有单独许可证文件，因此以官方发布为许可依据。

`ddxplus.js` 来自[教师课程数据](https://relumeow.top/AIIntroduceCourse/ch4-kr/data/ddxplus.js)，保留原文和元数据。课程参考包采用Apache 2.0，完整文本保留于 `TEACHER_LICENSE.txt`。本项目没有公开完整参考包。底层病例数据继续按DDXPlus的CC BY 4.0署名使用。课程数据的原始病例ID和抽样种子不可追溯，不虚构对应原始行号。

`extended_subset.json` 是由本地原始DDXPlus训练/测试CSV派生的小型教学子集：预定四类、固定种子20261201、按类蓄水池抽样，保留来源数据行号、年龄、性别和原证据列表，构造训练/验证/测试及代表病例。变更包括特征选择、年龄分箱、二元默认值、类别编码、多选集合组合及OTHER归类。复制证据定义中的英文问题与值含义用于解释。所有该派生数据按CC BY 4.0使用，未上传原始完整CSV。

数据是合成数据，不含真实患者个人信息。不得将本项目教学输出描述为临床诊断。数据源版本以 `verification/raw_inventory.json` 的大小、行数和SHA-256为准，未声称已对照官方压缩包逐字节匹配。
