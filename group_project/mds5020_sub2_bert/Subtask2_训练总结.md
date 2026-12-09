# Subtask2 主题分类 — 工作总结

> 任务：20,000 条 A 股公告标题 → 18 类主题分类（输出 topic ID + 概率）｜日期：2026-12-03 ~ 12-04

## 一、完成的工作

- **双路线建模**：本地完成 TF-IDF + 线性模型基线（3 个分类器对比），AutoDL 4090D 上完成 BERT（rbt3）微调，两路线用同一套 5 折划分严格对比。


## 二、使用的方法


**路线一：TF-IDF 字符 n-gram + 线性模型**
- 特征：`analyzer='char', ngram_range=(1,2), min_df=2, sublinear_tf`——字级特征可保住"候选人 vs 提名人"这类一字之差的判别信息。
- 分类器：LinearSVC(C=1)、LogisticRegression(C=4)、ComplementNB。
- 部署版：LinearSVC 包 `CalibratedClassifierCV`（sigmoid）输出概率，满足 API 的 probability 字段要求。

**路线二：BERT 微调（hfl/rbt3，3 层 RoBERTa，约 4000 万参数）**

| 参数 | 值 | 依据 |
|---|---|---|
| max_length / 截断方向 | 96 / 截首保尾 | 标题 p99=71 字；判别词在句尾 |
| batch / lr / epochs | 32 / 4e-5 / 3 | 小模型容忍较大 lr；短文本 3 epoch 收敛 |
| label_smoothing | 0.05 | 改善概率校准 |
| class_weights | 不加 | 最小类 337 条足够 |
| 精度 / 种子 | bf16 / 42 | 可复现 |

训练动态：loss 2.17 → 0.78（epoch 1）→ 0.35（收敛）；验证 F1 逐 epoch 上升，无过拟合。

## 三、五折交叉验证结果

| 模型 | 5 折 CV weighted F1 | 单条推理（CPU 实测） | 服务内存 |
|---|---|---|---|
| BERT (rbt3) | 0.9855 ± 0.0004 | 33.6 ms 均值（p95 50.7，2 线程） | ~400 MB |
| **LinearSVC + 校准** | **0.9841 ± 0.0012** | 6.25 ms | ~150 MB |
| LogisticRegression | 0.9830 ± 0.0019 | ~5 ms | ~150 MB |
| ComplementNB | 0.9395 ± 0.0027 | ~2 ms | ~120 MB |

BERT 逐折：0.9849 / 0.9851 / 0.9856 / 0.9856 / 0.9862（方差极小，利于 CV 接近度评分）。

**结论**：BERT 仅高 0.14 个百分点，但推理慢一个数量级、内存 +500MB、镜像 +2GB。评分含 5% 预测时长、容器限 900MB 且与 Subtask1 共享，故**部署 LinearSVC + 概率校准（提交数字 0.9841）**，BERT（0.9855）作为报告对比实验——与 References 中 SVM-vs-PLM 论文"领域文本上预训练模型无显著优势"的结论一致。
