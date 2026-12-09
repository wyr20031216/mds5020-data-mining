# -*- coding: utf-8 -*-
"""推理测试: 加载导出的最终模型, 验证 API 输出格式和 CPU 推理速度。
模拟课程评测: 输出 {"topic": "17", "probability": 0.63} 格式, 并测每条耗时。"""
import json
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import ART_DIR, DATA_PATH, load_dataset
from topics import TOPIC_LABELS

MODEL_DIR = ART_DIR / "topic_model"


@torch.no_grad()
def predict(model, tokenizer, texts, device, max_length=96):
    enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length)
    ds = torch.utils.data.TensorDataset(
        torch.tensor(enc["input_ids"]), torch.tensor(enc["attention_mask"]))
    loader = torch.utils.data.DataLoader(ds, batch_size=64)
    preds, probs = [], []
    for ids, mask in loader:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        p = torch.softmax(logits.float(), dim=-1)
        preds.extend(p.argmax(-1).cpu().tolist())
        probs.extend(p.max(-1).values.cpu().tolist())
    return np.array(preds), np.array(probs)


def main():
    with open(MODEL_DIR / "label_map.json", encoding="utf-8") as f:
        label_map = json.load(f)
    with open(MODEL_DIR / "train_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    device = torch.device("cpu")  # 与 Docker 容器一致的 CPU 推理
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    tokenizer.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

    print("=== 格式测试(模拟 API 响应; expect 为该样例的真实类别) ===")
    samples = [
        ("1", "卓然股份:安信证券股份有限公司关于上海卓然工程技术股份有限公司2022年度科创板向特定对象发行股票之上市保荐书"),
        ("11", "元力股份:2022年年度报告"),
        ("12", "长春一东:长春一东离合器股份有限公司2022年年度报告摘要"),
        ("17", "*ST美谷:关于新增重大诉讼事项的公告"),
        ("13", "司太立:司太立独立董事候选人声明(章晓科)"),
        ("3", "新宁物流:公司章程(2023年6月)"),
        ("5", "中洲特材:关于参与投资设立产业基金暨关联交易的公告"),
        ("18", "五洲交通:五洲交通第十届董事会第十七次会议决议公告"),
    ]
    texts_only = [s for _e, s in samples]
    preds, probs = predict(model, tokenizer, texts_only, device, cfg["max_length"])
    for (expect, s), p, pr in zip(samples, preds, probs):
        mark = "OK " if label_map[str(p)] == expect else "MISS"
        print(f"  [{mark}] expect {expect:>2} -> {label_map[str(p)]:>2} ({pr:.4f})  {s[:28]}...")

    print("\n=== 训练集上端到端准确率抽查 ===")
    texts, y = load_dataset(DATA_PATH)
    rng = np.random.RandomState(42)
    idx = rng.choice(len(texts), 2000, replace=False)
    t0 = time.time()
    preds, _ = predict(model, tokenizer, [texts[i] for i in idx], device, cfg["max_length"])
    dt = time.time() - t0
    acc = float((preds == y[idx]).mean())
    print(f"2000 条抽样 acc = {acc:.4f} (全量数据上的训练精度, 仅作参考)")
    print(f"CPU 推理速度: {dt/len(idx)*1000:.1f} ms/条 (batch=64)")

    print("\n如果格式输出形如 topic 为字符串、probability 在 [0,1], 即满足课程要求")
    print("把 artifacts/ 打包带回本地, 接下来写 FastAPI + Docker")


if __name__ == "__main__":
    main()
