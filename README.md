# XRF55 RFID 室内动作识别系统

边缘计算课程第二阶段。系统在电脑浏览器里回放 XRF55 的 RFID 录制片段，完成本地识别、候选验证、版本发布、回滚和批量测试。零样本、类别增量回放和数据集蒸馏的 GPU 对照保存在实验区。

## 运行与演示

需要 Node.js 18 或更新版本。克隆仓库后在项目根目录运行，构建和测试无需安装依赖。

```sh
node scripts/build.mjs
node --test
```

用 Chrome 或 Edge 打开构建后的 `dist/index.html`。这个 HTML 内嵌程序和课程数据，复制到另一台电脑后也可以离线打开。

1. 在「动作识别」回放默认的走路片段，查看模型预测、实际标签和 5 秒波形。
2. 在「模型版本」先点「模拟错标」，对比「验证正确标签」的结果。通过后点「发布候选」切换到 V2。
3. 选择「开合跳示例」，用 V2 识别。可在版本页回滚到 V1，并导出发布记录。
4. 在「性能评测」运行本机评测，切换版本查看混淆矩阵，也可以导出 JSON。

## 实现与验证

| 模块 | 主要代码 | 功能 |
| --- | --- | --- |
| 信号和模型 | [`rfid.mjs`](src/domain/rfid.mjs)、[`corpus.mjs`](src/domain/corpus.mjs) | 校验 XRF55 五秒窗口，计算 136 维特征，用轻量 LDA 给出动作分数 |
| 版本管理 | [`versions.mjs`](src/domain/versions.mjs) | 累加统计量生成候选，用独立验证集检查新动作和旧动作，发布后保存旧版和日志 |
| 批量评测 | [`evaluation.mjs`](src/domain/evaluation.mjs) | 按版本和参与者统计准确率、混淆矩阵、基础四类保留情况和本机耗时 |
| 浏览器界面 | [`src/ui/`](src/ui/) | 录制信号回放和识别、模型版本、性能评测、GPU 对照 |
| 实验复现 | [experiments/README.md](experiments/README.md) | 12 类 GPU 训练代码、实测结果和本地预处理步骤 |
| 自动核对 | [`system.test.mjs`](test/system.test.mjs) | 按人划分、损坏数据、发布和回滚、状态重建、浏览器报告和 GPU 结果 |

V1 支持挥手、鼓掌、坐下、走路。V2 加入自重深蹲和开合跳，V3 加入站起和跺脚。候选发布的两个条件分别是新类至少 50% 准确率、旧类准确率最多下降 10 个百分点。浏览器本地存储可保留当前版本和近 24 条操作记录，重新打开时用内嵌数据恢复已发布版本。

## 本次实测

原型覆盖场景 1 的 8 类动作，依次用 6 位、2 位、3 位参与者的数据训练、验证和测试。批量识别准确率使用 136 维预计算特征。基础四类使用同一批 240 个测试窗口，便于比较扩类后的保留情况。

| 版本 | 类别数 | 测试窗口 | 全部类别准确率 | 固定基础四类准确率 |
| --- | ---: | ---: | ---: | ---: |
| V1 | 4 | 240 | 73.75% | 73.75% |
| V2 | 6 | 360 | 61.39% | 66.25% |
| V3 | 8 | 480 | 47.92% | 55.42% |

[`browser-benchmark.json`](data/browser-benchmark.json) 保留一轮 Chrome 本机实测。识别计算从已载入的录制相位窗口开始，覆盖特征提取、LDA 打分和排序。48 个窗口各运行 64 次，按每 32 次的组均值计算 P50 和 P95。V2 候选耗时包含统计量更新、模型生成与验证集判定。也可运行 `node scripts/benchmark.mjs xrf55-node-benchmark.json` 在 Node.js 环境复测。验证范围为本机回放与同场景留出人员测试。

## 数据来源

- XRF55 数据集由 Fei Wang、Yizhe Lv、Mengdie Zhu、Han Ding 和 Jinsong Han 发布。课程演示和复现包使用 XRF55 场景 1 的录制窗口、预处理特征和匿名试次编号，相关数据沿用 CC BY-NC 4.0。窗口清单位于 `data/manifest.json`。[项目与论文](https://aiotgroup.github.io/XRF55/) · [XRF55_1 v3 RFID 数据](https://www.kaggle.com/datasets/xrfdataset/xrf55/versions/3) · [数据集许可](https://creativecommons.org/licenses/by-nc/4.0/)
- `data/gpu-evidence.json` 来自本组 M5 Pro GPU 对照记录。仓库提供汇总结果、种子级指标和训练脚本。配对媒体特征和逐窗预测由复现流程在本机生成。
