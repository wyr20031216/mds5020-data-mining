# -*- coding: utf-8 -*-
"""公共模块: 路径 / 配置 / 数据加载 / BERT 训练与评估。
torch 相关导入全部延迟到函数内, 使 TF-IDF 基线(00)在无 torch 环境也能运行。
超参数默认值来自对 training_news-topic.xlsx 的分布分析:
标题 p99=71 字、>78 字仅 0.43% -> max_length=96;
判别关键词(文档类型词)在句尾 -> truncation_side='left';
16k 训练样本/折 x 3 epoch = 1500 步 -> batch 32, warmup 10%。
"""
import json
import os
import random
from pathlib import Path

import numpy as np

# 国内服务器默认走 HuggingFace 镜像(须在 transformers 导入前设置);
# 已手动 export HF_ENDPOINT 或使用本地模型路径时此行无副作用
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from topics import ID2TOPIC, LABEL2ID, NUM_LABELS

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "training_news-topic.xlsx"
ART_DIR = BASE / "artifacts"

DEFAULT_CFG = dict(
    model_name="hfl/rbt3",
    max_length=96,
    batch_size=32,
    lr=4e-5,
    epochs=3,
    warmup_ratio=0.1,
    weight_decay=0.01,
    label_smoothing=0.05,
    seed=42,
    bf16=True,
    class_weights=False,
)


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset(path=None):
    """返回 (texts: list[str], labels: np.ndarray[int])"""
    import pandas as pd
    df = pd.read_excel(path or DATA_PATH)
    texts = df["news_title"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().tolist()
    labels = df["topic"].map(LABEL2ID)
    assert labels.notna().all(), "存在无法映射的标签, 检查 topics.py 与数据"
    return texts, labels.to_numpy(dtype=np.int64)


def get_tokenizer(model_name, max_length):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.truncation_side = "left"  # 公告类型词在句尾, 截断只能截公司名一端
    return tok


class TitleDataset:
    """纯 numpy 存储; DataLoader 的 default_collate 会把数组转成 torch tensor,
    因此本类无需依赖 torch 即可定义。"""

    def __init__(self, encodings, labels):
        self.input_ids = np.asarray(encodings["input_ids"], dtype=np.int64)
        self.attention_mask = np.asarray(encodings["attention_mask"], dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.input_ids[i],
                "attention_mask": self.attention_mask[i],
                "labels": self.labels[i]}


def build_datasets(tokenizer, train_texts, train_y, val_texts=None, val_y=None, max_length=96):
    tr_enc = tokenizer(train_texts, truncation=True, padding="max_length", max_length=max_length)
    ds = [TitleDataset(tr_enc, train_y)]
    if val_texts is not None:
        va_enc = tokenizer(val_texts, truncation=True, padding="max_length", max_length=max_length)
        ds.append(TitleDataset(va_enc, val_y))
    return ds


def evaluate(model, ds, device, batch_size=128):
    """返回 (preds, max_probs, weighted_f1)"""
    import torch
    from torch.utils.data import DataLoader
    from sklearn.metrics import f1_score
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds, probs = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device))
            p = torch.softmax(out.logits.float(), dim=-1)
            preds.extend(p.argmax(-1).cpu().tolist())
            probs.extend(p.max(-1).values.cpu().tolist())
    y = ds.labels
    return np.array(preds), np.array(probs), f1_score(y, preds, average="weighted")


def train_model(train_ds, val_ds, cfg, device, log=print):
    """训练一个新初始化分类头的模型; 若提供 val_ds, 每个 epoch 评估一次。"""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification,
                              get_cosine_schedule_with_warmup)

    set_seed(cfg["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=NUM_LABELS)
    model.to(device)

    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))
    steps_total = len(loader) * cfg["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(steps_total * cfg["warmup_ratio"]), steps_total)

    weight = None
    if cfg["class_weights"]:
        counts = np.bincount(train_ds.labels, minlength=NUM_LABELS).astype(np.float64)
        weight = torch.tensor(counts.sum() / (NUM_LABELS * counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg["label_smoothing"])

    use_bf16 = cfg["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss, n_batch = 0.0, 0
        for i, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits
                loss = loss_fn(logits.float(), batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batch += 1
            if (i + 1) % 100 == 0:
                log(f"    epoch {epoch} step {i+1}/{len(loader)} loss {total_loss/n_batch:.4f}")
        entry = {"epoch": epoch, "train_loss": total_loss / max(n_batch, 1)}
        if val_ds is not None:
            _, _, f1 = evaluate(model, val_ds, device)
            entry["val_weighted_f1"] = float(f1)
        history.append(entry)
        log(f"  epoch {epoch}: " + " | ".join(f"{k} {v:.4f}" for k, v in entry.items()))
    return model, history
