# -*- coding: utf-8 -*-
"""MDS5020 个人项目 - 阶段 1：EDA + 8 个模型的 5 折分层 CV 对比。

输出:
  analysis/model_comparison.csv   各模型 AUC / 利润汇总
  analysis/oof_probs.npz          主要模型的 OOF 预测概率（供后续画图/校准分析）
  analysis/train_test_shift.csv   训练集 vs 测试集数值特征分布对比
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MDS5020-Individual Project" / "Project Resources"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

SEED = 42
N_FOLDS = 5
# 成本收益: 联系成本 $20, 订阅收益 $80, 不联系 0/0
COST, BENEFIT = 20.0, 80.0
BREAKEVEN_P = COST / BENEFIT          # 期望利润为零的概率分界 = 0.25
BUDGET_FRAC = 0.15                     # 预算最多覆盖 15% 客户


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- 1. 数据加载与 EDA ----------
log("加载数据")
train = pd.read_csv(DATA / "bank_marketing_train.csv")
test = pd.read_csv(DATA / "bank_marketing_test.csv")
log(f"train {train.shape}, test {test.shape}")
log(f"目标分布: {train['y'].value_counts().to_dict()} "
    f"(正类占比 {train['y'].eq('yes').mean():.4f})")
log(f"训练集重复行: {train.duplicated().sum()}, 测试集重复行: {test.duplicated().sum()}")
unk = {c: int((train[c] == 'unknown').sum()) for c in train.select_dtypes('object').columns
       if (train[c] == 'unknown').any()}
log(f"各列 'unknown' 计数: {unk}")
log(f"pdays=999(从未联系) 占比: {(train['pdays'] == 999).mean():.4f}")
log(f"特征缺失值合计: train={train.isna().sum().sum()}, test={test.isna().sum().sum()}")

# 训练集 vs 测试集数值特征分布漂移检查
num_cols_raw = test.select_dtypes("number").columns.tolist()
shift_rows = [{
    "feature": c,
    "train_mean": train[c].mean(), "test_mean": test[c].mean(),
    "train_std": train[c].std(), "test_std": test[c].std(),
} for c in num_cols_raw]
shift = pd.DataFrame(shift_rows)
shift["mean_diff_pct"] = ((shift["test_mean"] - shift["train_mean"]).abs()
                          / shift["train_mean"].abs().replace(0, np.nan) * 100).round(2)
shift.to_csv(OUT / "train_test_shift.csv", index=False)
log("数值特征分布对比已保存 train_test_shift.csv, 前 6 行:")
print(shift.head(6).to_string(index=False), flush=True)

# ---------- 2. 特征工程（逐行变换，无泄漏） ----------
def add_features(df):
    df = df.copy()
    df["was_prev_contacted"] = (df["pdays"] != 999).astype(int)
    df["pdays"] = df["pdays"].replace(999, -1)
    return df

X_all = add_features(train.drop(columns=["y"]))
y_all = (train["y"] == "yes").astype(int).to_numpy()
X_test = add_features(test)

num = X_all.select_dtypes("number").columns.tolist()
cat = X_all.columns.difference(num).tolist()
log(f"数值特征 {len(num)} 个, 类别特征 {len(cat)} 个")

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])

def make_pipe(clf):
    return Pipeline([("prep", preprocess), ("clf", clf)])

MODELS = {
    "LogisticRegression": make_pipe(LogisticRegression(max_iter=2000, C=1.0)),
    "DecisionTree": make_pipe(DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=SEED)),
    "GaussianNB": make_pipe(GaussianNB()),
    "KNN(k=50,dist)": make_pipe(KNeighborsClassifier(n_neighbors=50, weights="distance", n_jobs=-1)),
    "RandomForest": make_pipe(RandomForestClassifier(
        n_estimators=500, min_samples_leaf=10, max_features="sqrt",
        n_jobs=-1, random_state=SEED)),
    "XGBoost": make_pipe(XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1,
        eval_metric="logloss", random_state=SEED)),
    "LightGBM": make_pipe(LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=63, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1,
        random_state=SEED, verbose=-1)),
}

# SVC(RBF) 训练代价高: 在 8k 分层子样本上单独评估, 结果单独标注
X_svc, _, y_svc, _ = train_test_split(X_all, y_all, train_size=8000,
                                      stratify=y_all, random_state=SEED)
MODELS_SVC_SUB = {
    "SVC-RBF(8k子样本)": make_pipe(SVC(C=1.0, gamma="scale", probability=False)),
}

OOF_SAVE = {"LogisticRegression", "RandomForest", "XGBoost", "LightGBM"}


def fold_profit(y_true, p, budget_frac=BUDGET_FRAC, breakeven=BREAKEVEN_P):
    """给定折上的真实标签与预测概率, 返回 (利润, 联系人数):
    先按预算取分数前 15%, 再剔除期望利润为负(预测概率<=盈亏平衡点)的客户。"""
    k = int(np.floor(budget_frac * len(y_true)))
    idx = np.argsort(-p)[:k]
    idx = idx[p[idx] > breakeven]
    tp = int(y_true[idx].sum())
    return BENEFIT * tp - COST * (len(idx) - tp), len(idx)


skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_sizes = np.array([len(va) for _, va in skf.split(X_all, y_all)], dtype=float)
results = []
oof_store = {"y_true": y_all}

for name, pipe in MODELS.items():
    log(f"评估 {name}")
    aucs, profits_be, profits_full = [], [], []
    oof = np.zeros(len(y_all))
    for tr, va in skf.split(X_all, y_all):
        pipe.fit(X_all.iloc[tr], y_all[tr])
        p = pipe.predict_proba(X_all.iloc[va])[:, 1]
        oof[va] = p
        aucs.append(float(roc_auc_score(y_all[va], p)))
        profits_be.append(fold_profit(y_all[va], p)[0])
        profits_full.append(fold_profit(y_all[va], p, breakeven=-1.0)[0])
    oof_store[name] = oof
    # 每折利润 / 折样本量 → 平均每客户利润 × 8000 = 折算到测试集规模
    profit_be = float(np.mean(np.array(profits_be) / fold_sizes) * 8000)
    profit_full = float(np.mean(np.array(profits_full) / fold_sizes) * 8000)
    results.append({
        "model": name,
        "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)),
        "aucs": json.dumps([round(a, 4) for a in aucs]),
        "profit_scaled_be": profit_be,
        "profit_scaled_full15": profit_full,
    })
    log(f"  AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f} | "
        f"利润(盈亏平衡规则, 折算8000人) ${profit_be:.0f} | "
        f"利润(用满15%) ${profit_full:.0f}")

log("评估 SVC-RBF（8k 分层子样本）")
aucs_svc = []
for tr, va in skf.split(X_svc, y_svc):
    MODELS_SVC_SUB["SVC-RBF(8k子样本)"].fit(X_svc.iloc[tr], y_svc[tr])
    s = MODELS_SVC_SUB["SVC-RBF(8k子样本)"].decision_function(X_svc.iloc[va])
    aucs_svc.append(float(roc_auc_score(y_svc[va], s)))
    log(f"  fold AUC {aucs_svc[-1]:.4f}")
results.append({"model": "SVC-RBF(8k子样本)", "mean_auc": float(np.mean(aucs_svc)),
                "std_auc": float(np.std(aucs_svc)),
                "aucs": json.dumps([round(a, 4) for a in aucs_svc]),
                "profit_scaled_be": np.nan, "profit_scaled_full15": np.nan})

res_df = pd.DataFrame(results).sort_values("mean_auc", ascending=False)
res_df.to_csv(OUT / "model_comparison.csv", index=False)
np.savez_compressed(OUT / "oof_probs.npz", **oof_store)
log("结果已保存 model_comparison.csv / oof_probs.npz")
print(res_df[["model", "mean_auc", "std_auc", "profit_scaled_be", "profit_scaled_full15"]].to_string(index=False), flush=True)
log("阶段 1 完成")
