# -*- coding: utf-8 -*-
"""MDS5020 项目公共模块：数据加载、特征工程、预处理管线、成本收益计算。"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MDS5020-Individual Project" / "Project Resources"
OUT = ROOT / "analysis"
SUB = ROOT / "submission"

SEED = 42
N_FOLDS = 5
COST, BENEFIT = 20.0, 80.0          # 联系成本 / 订阅收益
BREAKEVEN_P = COST / BENEFIT        # 盈亏平衡概率 0.25
BUDGET_FRAC = 0.15                  # 预算上限 15%
BUDGET_TEST = 1200                  # 测试集最多联系人数


def load_data():
    train = pd.read_csv(DATA / "bank_marketing_train.csv")
    test = pd.read_csv(DATA / "bank_marketing_test.csv")
    return train, test


def add_features(df):
    """逐行特征变换, 不引入任何跨样本信息:
    - was_prev_contacted: pdays==999 表示上轮活动从未联系过(占 96%), 单独拆成标志位
    - pdays: 999 替换为 -1, 避免该哨兵值主导数值尺度
    """
    df = df.copy()
    df["was_prev_contacted"] = (df["pdays"] != 999).astype(int)
    df["pdays"] = df["pdays"].replace(999, -1)
    return df


def build_pipeline(clf, num_cols, cat_cols):
    """数值列: 中位数填充 + 标准化; 类别列: 众数填充 + 独热编码。
    填充器/编码器都在 Pipeline 内, 交叉验证时只见过训练折。"""
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return Pipeline([("prep", pre), ("clf", clf)])


def get_feature_splits(X):
    num = X.select_dtypes("number").columns.tolist()
    cat = X.columns.difference(num).tolist()
    return num, cat


def fold_profit(y_true, p, budget_frac=BUDGET_FRAC, breakeven=None):
    """在验证折上执行目标策略并计算利润。

    规则: 按预测分数降序取前 budget_frac 比例(预算约束), 若给出 breakeven
    则剔除预测概率<=breakeven 的客户(期望利润<=0)。返回 (利润, 联系人数)。
    """
    k = int(np.floor(budget_frac * len(y_true)))
    idx = np.argsort(-p)[:k]
    if breakeven is not None:
        idx = idx[p[idx] > breakeven]
    tp = int(y_true[idx].sum())
    return BENEFIT * tp - COST * (len(idx) - tp), len(idx)


def profit_vs_k(y_true, p, ks=None):
    """对一系列 top-K% 截断计算 OOF 利润(每客户), 用于确定最优 K。"""
    if ks is None:
        ks = np.arange(0.02, 0.2001, 0.01)
    order = np.argsort(-p)
    rows = []
    n = len(y_true)
    for kf in ks:
        idx = order[:int(round(kf * n))]
        tp = int(y_true[idx].sum())
        profit = BENEFIT * tp - COST * (len(idx) - tp)
        rows.append({"k": round(float(kf), 3), "n_target": len(idx),
                     "tp": tp, "profit_total": profit, "profit_per_client": profit / n})
    return pd.DataFrame(rows)
