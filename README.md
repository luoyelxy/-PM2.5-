# 北京 PM2.5 多步预测：循环与卷积网络相对线性基线的实证研究

深度学习课程设计（2026 秋季）配套代码。

**任务**：用过去 48 小时的逐小时多源观测，同时预测未来 1 / 3 / 6 / 12 / 24 小时的 PM2.5 浓度（直接多步预测）。

**数据**：[UCI Machine Learning Repository — Beijing Multi-Site Air Quality Data Set](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)（12 个监测站，2013-03-01 至 2017-02-28，420,768 条逐小时记录，CC BY 4.0）。

**模型**：持久化、日周期朴素、岭回归、MLP、LSTM、TCN（残差膨胀因果卷积）。深度模型统一预测“相对当前值的增量”，并在验证集上早停。

**实验**：

1. 主对比：5 个预测步长 × 6 个模型，指标 MAE / RMSE / R² / 相对持久化的技巧得分；
2. 消融：输入特征分组（目标 / +污染物 / +气象 / +时间）、回看窗口（24/48/72 h）、目标参数化（直接值 vs 增量）；
3. 空间信息：加入其余 11 个站点的同期 PM2.5，检验深度模型能否拉开与线性基线的差距；
4. 跨站点迁移：东四站训练的模型零样本应用到其余 11 个站；
5. 案例：测试期最严重污染过程的提前 6 小时预测。

## 目录结构

```
code/
  data.py            # 读取、清洗、特征工程、滑窗、时间切分
  data_spatial.py    # 邻站输入的构建（同一套切分协议）
  models.py          # MLP / LSTM / TCN
  train.py           # 训练循环、早停、预测
  baselines.py       # 持久化 / 日周期朴素 / 岭回归
  explore.py         # 数据质量探查
  run_main.py        # 实验 1
  run_ablation.py    # 实验 2
  run_spatial.py     # 实验 3
  run_transfer.py    # 实验 4
  plot.py            # 生成报告全部插图
data/                # 原始 CSV（需自行下载，见下）
results/             # 结果 JSON、测试集预测
figures/             # 插图
```

## 数据准备

下载并解压到 `data/`：

```bash
curl -L "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip" -o beijing.zip
unzip beijing.zip -d data
unzip data/PRSA2017_Data_20130301-20170228.zip -d data/PRSA
```

最终应得到 `data/PRSA/PRSA_Data_20130301-20170228/PRSA_Data_<Station>_20130301-20170228.csv`，共 12 个文件（代码也兼容少一层目录的 `data/PRSA_Data_20130301-20170228/`）。

## 环境

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

CPU 即可运行；单个 LSTM/TCN 完整训练约 1–3 分钟。

## 复现

```bash
cd code
python explore.py        # 可选：数据质量统计
python run_main.py       # 主实验（约 5 分钟）
python run_ablation.py   # 消融（约 25 分钟）
python run_spatial.py    # 空间信息实验（约 10 分钟）
python run_transfer.py   # 跨站点迁移（约 1 分钟）
python plot.py           # 生成插图
```

所有随机种子固定为 42；数据按时间切分（训练 2013-03~2015-08，验证 2015-09~2016-02，测试 2016-03~2017-02），标准化器只在训练集上拟合。

## 关键设计

- **增量参数化**：模型预测 `y(t+h) − y(t)`，避免网络把容量浪费在复现当前值上；
- **冬季验证集**：验证集刻意选在采暖季，与包含冬季的测试年一致；用夏季验证会导致早停过于保守；
- **整窗剔除**：PM2.5 长缺口不做插值，触及缺口的样本窗口整体丢弃，不编造标签；
- **公平比较**：基线、深度模型共享同一输入、同一划分、同一早停准则，测试集不参与任何选择。

## 主要结果

见 `results/` 与报告。简要结论：短步长上线性模型（岭回归）已接近饱和；深度模型的增益集中在 12–24 小时；
仅靠单站点与常规气象要素时，深度模型相对线性基线的平均提升有限，引入邻站空间信息后差距才明显拉开。

## 许可

代码 MIT；数据遵循 UCI 数据集的 CC BY 4.0 许可，请引用原数据论文。
