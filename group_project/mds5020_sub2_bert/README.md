# MDS5020 Group Project — Subtask2 主题分类 (BERT 微调) 服务器训练包

数据: 20,000 条 A 股公告标题 -> 18 类主题。输出 API 格式: {"topic": "17", "probability": 0.63}。

## 服务器上的执行顺序

### 0. 环境准备（AutoDL 为例）

选一台带 GPU 的实例（3060/4060 即可，更贵的严重过剩），选自带的 PyTorch 镜像，
然后只需补装少量包（实例已带 torch 的话不要重复装）：

```bash
pip install transformers pandas scikit-learn openpyxl numpy
# 或全量: pip install -r requirements.txt

# 国内镜像下载 HuggingFace 模型（重要，否则连不上）
export HF_ENDPOINT=https://hf-mirror.com
```

上传本目录（zip 解压即可），确认结构：`data/training_news-topic.xlsx` 与脚本同目录。

### 1. TF-IDF 基线（可选但强烈建议，CPU 2-5 分钟）

```bash
python 00_baseline_tfidf.py
```

产出 `artifacts/baseline_results.json`——报告里 BERT 的对比基线，不花 GPU 时间。

### 2. 5 折 CV 微调（核心步骤，rbt3 约 20-40 分钟；bert-base 约 1-2 小时）

```bash
python 01_train_cv.py                       # 默认: hfl/rbt3 + 推荐超参
# 若想跑 base 模型对照:
python 01_train_cv.py --model bert-base-chinese --lr 2e-5
```

结束打印的 **"5 折 CV weighted F1 = X.XXXX ± X.XXXX" 就是提交给课程的官方数字**。
明细在 `artifacts/cv_summary.json`，每类指标在 `cv_fold*_report.txt`。

小类（发行保荐书/分配方案决议公告等 5 个 <500 条的类）F1 若低于 0.75，追加一次：

```bash
python 01_train_cv.py --class-weights
```

### 3. 全量训练 + 导出最终模型（约 5-10 分钟）

```bash
python 02_train_final.py                    # 超参默认与上一步一致
```

产出 `artifacts/topic_model/`（权重 + tokenizer + label_map.json + train_config.json）。

### 4. 推理测试（1 分钟）

```bash
python 03_inference_test.py
```

验证：8 个样例的 topic/格式、CPU 推理速度（对齐 Docker 容器里的表现）。

### 5. 收工

把整个 `artifacts/` 目录下载回本地——后续 FastAPI + Docker 在本地做，
服务器只负责训练。记得关机停止计费。

## 推荐超参（已按数据分布调好，默认生效）

| 参数 | 值 | 依据 |
|---|---|---|
| max_length | 96 | 标题 p99=71 字，>78 字仅 0.43% |
| truncation_side | left | 判别词（公告类型）在句尾 |
| batch_size | 32 | 16k/折 x 3ep = 1500 步，更新够多 |
| lr | 4e-5 (rbt3) / 2e-5 (base) | 模型越小 lr 越大 |
| epochs | 3 | 短文本收敛快，文献与经验均为 3 足够 |
| warmup / weight_decay / label_smoothing | 10% / 0.01 / 0.05 | 标准微调配置 |
| seed | 42 | 全程固定，CV 数字可复现 |
