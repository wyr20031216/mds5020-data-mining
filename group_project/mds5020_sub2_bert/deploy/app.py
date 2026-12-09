# -*- coding: utf-8 -*-
"""Subtask2 主题分类 API（BERT 版）。
模型在启动时一次性加载(课程要求, 懒加载会计入预测时间);
端口 5020, POST /predict_topic, 返回 {"topic": "17", "probability": 0.63}。
"""
import json
import os
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(os.environ.get("TOPIC_MODEL_DIR",
                                Path(__file__).resolve().parents[1] / "artifacts" / "topic_model"))
MAX_LENGTH = int(json.load(open(MODEL_DIR / "train_config.json"))["max_length"])
# 评测容器 CPU 核数未知, 默认 2 线程保守模拟; 可用环境变量覆盖
THREADS = int(os.environ.get("TOPIC_THREADS", "2"))

app = FastAPI(title="MDS5020 Subtask2 Topic Classification")
_state = {}


@app.on_event("startup")
def load_model():
    torch.set_num_threads(THREADS)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.truncation_side = "left"  # 判别词在句尾, 与训练一致
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    with open(MODEL_DIR / "label_map.json", encoding="utf-8") as f:
        label_map = json.load(f)
    _state.update(tok=tok, model=model, label_map=label_map)
    print(f"[startup] model loaded from {MODEL_DIR} | threads={THREADS} | max_length={MAX_LENGTH}",
          flush=True)


class NewsIn(BaseModel):
    news_text: str


@app.get("/health")
def health():
    return {"status": "ok", "model": "rbt3", "threads": THREADS}


@app.post("/predict_topic")
def predict_topic(item: NewsIn):
    tok, model, label_map = _state["tok"], _state["model"], _state["label_map"]
    enc = tok([item.news_text], truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**enc).logits
    probs = torch.softmax(logits.float(), dim=-1)[0]
    idx = int(probs.argmax())
    return {"topic": label_map[str(idx)], "probability": round(float(probs[idx]), 6)}
