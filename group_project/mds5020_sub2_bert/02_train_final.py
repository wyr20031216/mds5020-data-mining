# -*- coding: utf-8 -*-
"""全量数据训练最终模型并导出 artifacts/topic_model/ (供 API/Docker 使用)。
超参必须与 01_train_cv.py 报告数字时一致。"""
import argparse
import json

from common import (ART_DIR, DEFAULT_CFG, build_datasets,
                    get_tokenizer, load_dataset, train_model)
from topics import ID2TOPIC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_CFG["model_name"])
    ap.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"])
    ap.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULT_CFG["batch_size"])
    ap.add_argument("--max-length", type=int, default=DEFAULT_CFG["max_length"])
    args = ap.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(DEFAULT_CFG, model_name=args.model, lr=args.lr, epochs=args.epochs,
               batch_size=args.batch_size, max_length=args.max_length)
    print(f"device: {device} | cfg: {cfg}")

    texts, y = load_dataset()
    tokenizer = get_tokenizer(cfg["model_name"], cfg["max_length"])
    (ds,) = build_datasets(tokenizer, texts, y, max_length=cfg["max_length"])
    model, history = train_model(ds, None, cfg, device)

    out = ART_DIR / "topic_model"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    with open(out / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({str(i): tid for i, tid in ID2TOPIC.items()}, f, ensure_ascii=False, indent=2)
    with open(out / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"\n最终模型已导出到 {out}")
    print("包含: 模型权重 + tokenizer + label_map.json + train_config.json")
    print("下载整个 artifacts/ 目录回本地, 后续 API/Docker 直接加载")


if __name__ == "__main__":
    main()
