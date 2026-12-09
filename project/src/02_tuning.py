# -*- coding: utf-8 -*-
"""MDS5020 项目 - 阶段 2：超参数调优 + 模型融合评估 + 利润-预算曲线。

输出:
  analysis/tuning_results.csv       所有 (模型, 参数组合) 的 CV 结果
  analysis/profit_curve.csv         最优模型/融合模型的利润-随K变化曲线
  analysis/oof_probs_tuned.npz      调参后最优配置的 OOF 概率与融合概率
"""
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import sys
sys.path.insert(0, str(Path(__file__).parent))
from common import (ROOT, OUT, SEED, N_FOLDS, load_data, add_features,
                    build_pipeline, get_feature_splits, fold_profit, profit_vs_k)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


train, test = load_data()
X_all = add_features(train.drop(columns=["y"]))
y_all = (train["y"] == "yes").astype(int).to_numpy()
num_cols, cat_cols = get_feature_splits(X_all)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(X_all, y_all))
fold_sizes = np.array([len(va) for _, va in folds], dtype=float)

GRIDS = {
    "LogisticRegression": [
        {"C": c} for c in (0.05, 0.2, 1.0, 5.0)
    ],
    "DecisionTree": [
        {"max_depth": d, "min_samples_leaf": l, "random_state": SEED}
        for d, l in itertools.product((5, 7, 9), (20, 50, 100))
    ],
    "RandomForest": [
        {"n_estimators": 500, "max_depth": d, "min_samples_leaf": l,
         "max_features": mf, "n_jobs": -1, "random_state": SEED}
        for d, l, mf in itertools.product((None, 20), (5, 10, 20), ("sqrt", 0.3))
    ],
    "XGBoost": [
        {"n_estimators": n, "learning_rate": 0.05, "max_depth": d,
         "min_child_weight": w, "subsample": 0.8, "colsample_bytree": 0.8,
         "reg_lambda": lam, "tree_method": "hist", "n_jobs": -1,
         "eval_metric": "logloss", "random_state": SEED}
        for n, d, w, lam in itertools.product((400, 800), (3, 4, 6), (1, 5), (1.0, 5.0))
    ],
    "LightGBM": [
        {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": lv,
         "min_child_samples": mc, "subsample": 0.8, "subsample_freq": 1,
         "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_jobs": -1,
         "random_state": SEED, "verbose": -1}
        for lv, mc in itertools.product((15, 31, 63), (20, 50))
    ],
}

BASE_CLS = {
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(),
    "LightGBM": LGBMClassifier(),
}

rows = []
best_oof = {}          # model -> (best_params, oof)
for name, grid in GRIDS.items():
    log(f"网格搜索 {name}: {len(grid)} 组参数")
    model_best = None
    for gi, params in enumerate(grid):
        pipe = build_pipeline(BASE_CLS[name].__class__(**params), num_cols, cat_cols)
        aucs, profits = [], []
        oof = np.zeros(len(y_all))
        for tr, va in folds:
            pipe.fit(X_all.iloc[tr], y_all[tr])
            p = pipe.predict_proba(X_all.iloc[va])[:, 1]
            oof[va] = p
            aucs.append(roc_auc_score(y_all[va], p))
            profits.append(fold_profit(y_all[va], p)[0])
        mean_auc, std_auc = float(np.mean(aucs)), float(np.std(aucs))
        profit_scaled = float(np.mean(np.array(profits) / fold_sizes) * 8000)
        rows.append({"model": name, "params": json.dumps(params, default=str),
                     "mean_auc": mean_auc, "std_auc": std_auc,
                     "profit_scaled": profit_scaled,
                     "fold_aucs": json.dumps([round(a, 4) for a in aucs])})
        if model_best is None or mean_auc > model_best[0]:
            model_best = (mean_auc, params, oof)
        log(f"  [{gi+1}/{len(grid)}] AUC {mean_auc:.4f}±{std_auc:.4f} 利润 ${profit_scaled:.0f} {params}")
    best_oof[name] = model_best
    log(f"{name} 最优: AUC {model_best[0]:.4f} {model_best[1]}")

res = pd.DataFrame(rows).sort_values("mean_auc", ascending=False)
res.to_csv(OUT / "tuning_results.csv", index=False)

# ---------- 模型融合评估(用各模型最优配置的 OOF 概率) ----------
log("模型融合评估")
top_names = [n for n, _ in sorted(best_oof.items(), key=lambda kv: -kv[1][0])][:3]
log(f"CV 前三: {top_names}")
blend_rows = []
combos = [
    tuple(top_names[:2]),
    (top_names[0], top_names[1], top_names[2]),
]
for combo in combos:
    blend = np.mean([best_oof[n][2] for n in combo], axis=0)
    aucs = [roc_auc_score(y_all[va], blend[va]) for _, va in folds]
    profits = [fold_profit(y_all[va], blend[va])[0] for _, va in folds]
    profit_scaled = float(np.mean(np.array(profits) / fold_sizes) * 8000)
    blend_rows.append({"model": "blend(" + "+".join(combo) + ")",
                       "params": "mean of OOF probs", "mean_auc": float(np.mean(aucs)),
                       "std_auc": float(np.std(aucs)), "profit_scaled": profit_scaled,
                       "fold_aucs": json.dumps([round(a, 4) for a in aucs])})
    log(f"  blend {'+'.join(combo)}: AUC {np.mean(aucs):.4f}±{np.std(aucs):.4f} 利润 ${profit_scaled:.0f}")

res = pd.concat([pd.DataFrame(blend_rows), res], ignore_index=True).sort_values("mean_auc", ascending=False)
res.to_csv(OUT / "tuning_results.csv", index=False)
log("Top 8:")
print(res.head(8)[["model", "params", "mean_auc", "std_auc", "profit_scaled"]].to_string(index=False), flush=True)

# ---------- 利润-预算曲线(最优单模型 & 最优融合) ----------
log("利润-预算曲线分析")
overall_best = res.iloc[0]
log(f"总体最优: {overall_best['model']} AUC {overall_best['mean_auc']:.4f}")
save_store = {"y_true": y_all}
curve_frames = []
for label in ([overall_best["model"]] if not overall_best["model"].startswith("blend")
              else [overall_best["model"], top_names[0]]):
    if label.startswith("blend"):
        combo = tuple(label[6:-1].split("+"))
        p = np.mean([best_oof[n][2] for n in combo], axis=0)
        save_store["blend_best"] = p
    else:
        p = best_oof[label][2]
        save_store[label] = p
    curve = profit_vs_k(y_all, p)
    curve["model"] = label
    curve_frames.append(curve)
    kbest = curve.loc[curve["profit_per_client"].idxmax()]
    log(f"  {label}: 利润峰值在 K={kbest['k']:.2%} (利润/客户 ${kbest['profit_per_client']:.2f}), "
        f"K=15% 时利润/客户 ${curve[curve['k'] == 0.15]['profit_per_client'].iloc[0]:.2f}")
    # 每 1% 分位的边际利润率(转化率), 检查第 15% 处边际是否仍为正
    order = np.argsort(-p)
    marg = []
    for pct in np.arange(0.01, 0.21, 0.01):
        seg = order[int((pct - 0.01) * len(y_all)):int(pct * len(y_all))]
        marg.append({"model": label, "rank_pct": round(pct, 2),
                     "conversion": float(y_all[seg].mean()),
                     "marginal_ev": float(80 * y_all[seg].mean() - 20)})
    pd.DataFrame(marg).to_csv(OUT / f"marginal_ev_{label.replace('(', '_').replace(')', '_').replace('+', '_').replace(',', '_')}.csv", index=False)

pd.concat(curve_frames).to_csv(OUT / "profit_curve.csv", index=False)
np.savez_compressed(OUT / "oof_probs_tuned.npz", **save_store)
log("阶段 2 完成")
