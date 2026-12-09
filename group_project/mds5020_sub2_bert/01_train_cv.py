# -*- coding: utf-8 -*-
"""5 折分层 CV 微调 BERT, 报告 weighted F1 均值 ± 标准差 (官方提交数字)。
用法:
  python 01_train_cv.py                        # 默认 hfl/rbt3 + 推荐超参
  python 01_train_cv.py --model bert-base-chinese --lr 2e-5
  python 01_train_cv.py --class-weights        # 小类 F1 偏低时再试
输出: artifacts/cv_summary.json, cv_fold{ i }_report.txt, cv_confusion_matrix.csv
"""
import argparse
import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from common import ART_DIR, DEFAULT_CFG, build_datasets, evaluate, get_tokenizer, load_dataset, train_model
from topics import TOPIC_LABELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_CFG["model_name"])
    ap.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"])
    ap.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULT_CFG["batch_size"])
    ap.add_argument("--max-length", type=int, default=DEFAULT_CFG["max_length"])
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_CFG["seed"])
    args = ap.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(DEFAULT_CFG, model_name=args.model, lr=args.lr, epochs=args.epochs,
               batch_size=args.batch_size, max_length=args.max_length,
               class_weights=args.class_weights, seed=args.seed)
    print(f"device: {device} | cfg: { {k: v for k, v in cfg.items()} }")

    texts, y = load_dataset()
    tokenizer = get_tokenizer(cfg["model_name"], cfg["max_length"])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])

    fold_f1, fold_macro = [], []
    ART_DIR.mkdir(exist_ok=True)
    for k, (tr, va) in enumerate(skf.split(texts, y), 1):
        print(f"\n===== Fold {k}/5: train {len(tr)} / val {len(va)} =====")
        tr_ds, va_ds = build_datasets(
            tokenizer,
            [texts[i] for i in tr], y[tr],
            [texts[i] for i in va], y[va],
            max_length=cfg["max_length"])
        model, history = train_model(tr_ds, va_ds, cfg, device)

        preds, _probs, f1 = evaluate(model, va_ds, device)
        macro = f1_score(y[va], preds, average="macro")
        fold_f1.append(float(f1))
        fold_macro.append(float(macro))
        print(f"Fold {k}: weighted F1 = {f1:.4f} (macro {macro:.4f})")

        with open(ART_DIR / f"cv_fold{k}_report.txt", "w", encoding="utf-8") as f:
            f.write(classification_report(
                y[va], preds, target_names=[cn for _tid, cn in TOPIC_LABELS], digits=4))
        cm = confusion_matrix(y[va], preds)
        np.savetxt(ART_DIR / "cv_confusion_matrix.csv", cm,
                   delimiter=",", header=",".join(t for t, _c in TOPIC_LABELS), comments="")
        # 释放显存再进入下一折
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "config": cfg,
        "fold_weighted_f1": [round(f, 6) for f in fold_f1],
        "mean_weighted_f1": float(np.mean(fold_f1)),
        "std_weighted_f1": float(np.std(fold_f1)),
        "mean_macro_f1": float(np.mean(fold_macro)),
    }
    with open(ART_DIR / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n" + "=" * 60)
    print(f"5 折 CV weighted F1 = {summary['mean_weighted_f1']:.4f} ± {summary['std_weighted_f1']:.4f}")
    print(">>> 这是提交给课程的官方数字, 记录它! <<<")
    print(f"每折: {[round(f, 4) for f in fold_f1]}")
    print("明细: artifacts/cv_summary.json")


if __name__ == "__main__":
    main()
