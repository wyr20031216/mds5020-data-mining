# -*- coding: utf-8 -*-
"""基线: TF-IDF 字符 n-gram + 线性模型, 5 折分层 CV (weighted F1)。
仅依赖 sklearn, 不需要 torch/GPU, 用于与 BERT 路线对比。"""
import json
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common import ART_DIR, load_dataset
from topics import TOPIC_LABELS

SEED = 42


def main():
    texts, y = load_dataset()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {
        "LogisticRegression": LogisticRegression(C=4, max_iter=2000, n_jobs=-1, random_state=SEED),
        "LinearSVC": LinearSVC(C=1, random_state=SEED),
        "ComplementNB": ComplementNB(),
    }
    results = {}
    best = (None, -1.0, None)  # name, mean_f1, pipeline
    for name, clf in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 2),
                                      min_df=2, sublinear_tf=True)),
            ("clf", clf),
        ])
        f1s = []
        t0 = time.time()
        for tr, va in skf.split(texts, y):
            pipe.fit([texts[i] for i in tr], y[tr])
            f1s.append(f1_score(y[va], pipe.predict([texts[i] for i in va]), average="weighted"))
        results[name] = {"fold_f1": [round(float(f), 6) for f in f1s],
                         "mean": float(np.mean(f1s)), "std": float(np.std(f1s)),
                         "seconds": round(time.time() - t0, 1)}
        print(f"{name}: weighted F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}  ({results[name]['seconds']}s)")
        if np.mean(f1s) > best[1]:
            best = (name, float(np.mean(f1s)), pipe)

    # 最佳模型的每类报告(全量拟合一次, 供分析)
    name, mean_f1, pipe = best
    pipe.fit(texts, y)
    report = classification_report(y, pipe.predict(texts),
                                   target_names=[cn for _tid, cn in TOPIC_LABELS], digits=4)
    ART_DIR.mkdir(exist_ok=True)
    with open(ART_DIR / "baseline_results.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "best": name, "best_mean_f1": mean_f1}, f, ensure_ascii=False, indent=2)
    with open(ART_DIR / "baseline_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"best model: {name}\n\n{report}\n")
    print(f"\n最佳基线: {name} ({mean_f1:.4f})")
    print("每类报告已存 artifacts/baseline_classification_report.txt")
    print("注: 全量拟合的每类指标仅供错误分析, 官方数字以 CV 均值为准")


if __name__ == "__main__":
    main()
