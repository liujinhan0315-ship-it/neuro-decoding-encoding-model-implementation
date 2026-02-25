---
name: neuro-decoding-encoding-model-implementation
description: 面向脑信号(EEG/MEG/iEEG/fNIRS)的深度学习编码/解码模型实现、复现与结构改写。用于将论文结构落地为可训练PyTorch工程、在新任务和新数据上迁移模型、排查NaN/Inf与不收敛问题，并交付可复现训练评估、消融实验和可解释性结果。
---

# 神经解码与编码模型实现

## 使用目标

- 将论文方法稳定落地为可训练、可复现、可维护的工程代码。
- 在任务切换(分类/回归/多标签/多任务)时，同步修改输出头、损失函数和指标。
- 在数据切换(被试/会话/范式)时，避免数据泄漏并保持评估协议一致。

## 执行工作流

1. 先锁定任务契约，再写代码。
- 明确任务类型、标签形状、指标集合。
- 明确划分协议: within-subject / LOSO / cross-session。
- 明确张量约定: (B, C, T)、(B, W, C, T)、(B, C, F, T) 或图张量。
- 明确防泄漏规则: 标准化、切窗、调参均不得使用测试信息。

2. 构建可复现工程骨架。
- 使用模块化目录: `datasets/`, `models/`, `utils/`, `train.py`, `eval.py`, `configs/`, `plots/`。
- 使用CLI参数和配置文件驱动实验。
- 每次运行落盘: 配置快照、数据划分、最佳权重、关键日志。

3. 以形状安全方式实现数据与模型。
- 在数据入口和关键模块加入shape断言。
- 训练集拟合标准化统计量，验证/测试仅复用。
- 引入连接或图特征前，先定义输入张量与邻接构建路径。

4. 训练过程加稳定性护栏。
- 固定随机种子并记录环境信息。
- 监控loss、梯度范数、无效数值(NaN/Inf)。
- 出现异常时按二分法定位: 数据 -> 前向 -> 损失 -> 反向。
- 修复必须保持学习意义，不得以数值硬替换伪装收敛。

5. 评估与结果交付。
- 分类输出 Acc、Macro-F1、可选AUC。
- 回归输出 MAE、MSE、R2。
- 输出被试级汇总与全局汇总，按需给出置信区间。
- 保存学习曲线、混淆矩阵、对照实验表。

## 常见任务指令

### 论文复现

- 逐层实现并给出I/O形状对照。
- 标明论文歧义点及工程假设。
- 先跑最小可行实验，再启动完整训练。

### 模型迁移与改写

- 迁移任务时，成套修改: 输出层、损失、指标、标签映射。
- 迁移数据时，优先检查通道对齐、采样窗、会话/被试划分。
- 旧checkpoint若不兼容，要明确失效原因或迁移策略。

### 稳定性排错

- 先做小样本过拟合测试确认管线可学习。
- 通过hook定位首个出现无效数值的模块。
- 逐项检查输入范围、归一化、损失定义域、优化器超参数。

### 消融与可解释性

- 默认采用单变量消融作为基线。
- 每个消融配置必须可回溯(配置差异可追踪)。
- 可解释性输出独立脚本化，避免污染训练主流程。

## 内置资源

- [workflow-checklist.md](references/workflow-checklist.md): 实现检查清单。
- [data-eval-contract.md](references/data-eval-contract.md): 数据划分、泄漏防护、指标契约。
- [init_neuro_project.py](scripts/init_neuro_project.py): 初始化工程骨架。
- [ablation_runner.py](scripts/ablation_runner.py): 多GPU并发消融调度、失败重试、结果汇总。
- [summarize_results.py](scripts/summarize_results.py): 聚合多实验CSV结果。

## 快速命令

```bash
python scripts/init_neuro_project.py --root . --project exp_motor_imagery
python train.py --config configs/base.yaml
python scripts/ablation_runner.py --base "python train.py --config configs/base.yaml" --grid configs/ablation_grid.json --gpus "0,1" --max-workers 2 --retries 2 --metrics-glob "runs/**/metrics.csv" --output-dir runs/ablation
python scripts/summarize_results.py --inputs "runs/*/metrics.csv" --out runs/summary.csv
```