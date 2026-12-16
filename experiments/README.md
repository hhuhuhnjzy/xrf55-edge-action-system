
# XRF55 三方向 GPU 实测

边缘计算课第二阶段。按第一阶段第 13–15 页分别验证 RF-CLIP 零样本、射频类别增量和数据集蒸馏。交付目录中的离线 HTML 在浏览器中展示三项结果，并现场运行 4、6、8 类的本地 LDA 发布原型。

## 数据和运行环境

实测使用 Apple M5 Pro 的 20 核 GPU、macOS 27.2.1、Python 3.12.16、PyTorch 2.11.0，设备记录是 `mps`，关闭算子 CPU 回退。媒体文件解码用 PyAV。GPU 使用冻结的编码器提取特征并训练分类模型。浏览器中的实时增量原型使用本机 CPU。

选择 XRF55 场景 1 的 12 类动作，11 位参与者每类 20 次，总计 2,640 个 5 秒 RFID 片段。参与者按编号划分，训练 01–06 共 1,440 个窗口，验证 07–08 共 480 个窗口，测试 09–11 共 720 个窗口。每窗为 23×148 的预处理相位。相位差、时序包络和频谱等 136 维描述符与课堂原型共用。公开视频按人员、动作、试次与 RFID 配对，从 01、03、04、05、06 号训练人员取每类前 10 次，得到 600 对。同一个人的窗口只进入一个集合。

| 方向 | 对照 | 主要结果 |
| --- | --- | --- |
| RF-CLIP 零样本 | 相位或伪音频各自对文本、融合对文本、融合加同类错配或同步视频 | 仅 3 个未见类候选时，融合仅文本 50.9%，同步视频监督 50.5%。12 类共同候选时，同步版本校准的 H 为 0.4% 到 25.0%，已见类准确率由 46.5% 降到 19.4%。 |
| 类别增量 | 仅新类更新、每类 10 窗回放、回放加输出蒸馏、全量重训 | 末轮回放的旧类准确率为 23.0%，仅新类更新为 1.2%。回放的 12 类总体准确率为 28.3%，全量重训为 36.1%。 |
| 数据集蒸馏 | 合成向量与随机真实、代表性真实样本同预算比较，另设全量训练 | 每类 10 个合成向量的准确率为 32.4%（标准差 2.2 个百分点），全量为 32.0%（标准差 0.7 个百分点）。训练特征载荷为 63.75 KiB 对 765 KiB。 |

零样本每折以 9 类训练，把 3 类轮流留出。每折各 3 个种子，真实未见类的 RFID、视频和标签都不参与适配训练及 checkpoint 选择。使用未见类的动作文本作为测试候选。视觉以每段 4 帧的 OpenAI CLIP ViT-B/32 向量聚合实现。伪音频来自 RFID 相位的固定载频调制，采用冻结 PANNs Cnn6，Adapter 随下游任务训练。视频监督用余弦匹配，同类错配为消融项。完整 12 类实验的分数偏置通过验证人员与训练类别内的两组模拟未知类拟合。H 先对每次测试计算已见和未见准确率的调和平均，再汇总。

增量以 6、9、12 类逐步训练 136 输入、128 隐层的 MLP。新类和旧类合并输出，使用三个种子。末轮回放可读取 90 个旧窗与 360 个新窗。各方法按验证集选择 checkpoint，测试使用相同的 9 个旧类和 3 个新类。平均遗忘量是逐旧类的历史最佳测试准确率减末轮该类准确率，再取平均。

蒸馏用全量训练特征生成 6 条专家路径。合成向量优化目标为四步学生更新与八步专家更新的参数差。各预算用相同的线性学生、90 步及配对随机种子，三次独立蒸馏的检验范围相同。存储比较只计特征矩阵的 Float32 数值载荷。模型、归一化参数和生成合成数据的开销各自记录。

实验覆盖同一场景中的留出人员。折和种子重用同一测试人员，跨折、跨种子的标准差描述实验波动。原论文的模态、规模和划分与本课程子集有差异。

## 复现 GPU 实验

从仓库根目录进入 `experiments/` 后运行。需要 Node.js 18 或更新版本和 Python 3.12。首次复现需要联网下载依赖、官方数据子集和预训练权重。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-media.txt
.venv/bin/python download_xrf55.py rfid
.venv/bin/python download_xrf55.py rgb
.venv/bin/python fetch_weights.py
.venv/bin/python prepare_rfid.py
.venv/bin/python encode_media.py
.venv/bin/python run_all.py
```

按样本下载官方归档的一部分，RGB 小子集约 1 GiB。RGB 同步片段的窗口依据官方匿名试次键匹配。预训练权重校验 SHA-256，数据归档成员校验 CRC 并保存文件摘要。重复训练可以复用 `cache/` 中的本机特征。

默认使用 Apple GPU。使用 CPU 时，为 `encode_media.py` 和 `run_all.py` 两条命令加 `--device cpu`。新一轮结果保存在 `results-rerun/`。在仓库根目录执行 `node scripts/build.mjs` 可查看已归档的对照结果。要从本机新一轮数据生成带单窗预测的实验页面，在 `experiments/` 运行：

```sh
.venv/bin/python build_demo.py --results results-rerun
```

## 证据文件

- `results/experiment_summary.csv` 保存对照均值、标准差和设备。四份实验 JSON 保存种子级数据、参数、模型以及每阶段结果。
- `results/audit.json` 记录对数据分割、真实配对和 126,360 条预测的复核。重复试验计数可包含同一测试窗口。
- 预处理在本机 `cache/` 生成 RFID 和媒体特征。复训在 `results-rerun/` 生成逐窗预测和合成特征，用于本地复核。
- `edge/` 是浏览器 LDA 原型。GPU 对照采用 12 类，现场发布原型采用原先的 8 类子集。

## 来源

- [Wang 等，XRF55 原论文](https://doi.org/10.1145/3643543)、[官方项目页](https://aiotgroup.github.io/XRF55/)、[RFID 归档 v3](https://www.kaggle.com/datasets/xrfdataset/xrf55/versions/3) 与 [RGB 归档](https://www.kaggle.com/datasets/airslab2020/xrf55-rgb-depth-ir)
- [CLIP](https://arxiv.org/abs/2103.00020)、[PANNs](https://zenodo.org/records/3987831)、[广义零样本分数校准](https://arxiv.org/abs/1605.04253)
- [iCaRL 的回放思路](https://arxiv.org/abs/1611.07725)、[匹配训练轨迹的数据集蒸馏](https://arxiv.org/abs/2203.11932)

