# -*- coding: utf-8 -*-
"""MDS5020 项目 - 阶段 3（最终管线）：
1. 用调参后的最优 XGBoost 配置重新跑 5 折 CV, 得到正式报告指标
2. 全量训练, 预测测试集
3. 生成两份提交文件并校验
4. 绘制关键图表
5. 冻结环境版本

输出:
  submission/bank_marketing_test_scores.csv
  submission/bank_marketing_test_targets.csv
  analysis/final_cv_metrics.json
  analysis/figures/*.png
  analysis/requirements-freeze.txt
"""
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

import sys
sys.path.insert(0, str(Path(__file__).parent))
from common import (ROOT, OUT, SUB, SEED, N_FOLDS, COST, BENEFIT, BUDGET_FRAC,
                    load_data, add_features, build_pipeline, get_feature_splits,
                    fold_profit, profit_vs_k)

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

# 阶段 2 网格搜索选出的最优配置
BEST_PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=3,
                   min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                   reg_lambda=5.0, tree_method="hist", n_jobs=-1,
                   eval_metric="logloss", random_state=SEED)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


train, test = load_data()
X_all = add_features(train.drop(columns=["y"]))
y_all = (train["y"] == "yes").astype(int).to_numpy()
X_test = add_features(test)
num_cols, cat_cols = get_feature_splits(X_all)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(X_all, y_all))
fold_sizes = np.array([len(va) for _, va in folds], dtype=float)

# ---------- 1. 正式 5 折 CV 指标 ----------
log("最优 XGBoost 配置 5 折 CV（正式报告指标）")
pipe = build_pipeline(XGBClassifier(**BEST_PARAMS), num_cols, cat_cols)
oof = np.zeros(len(y_all))
aucs, profits, n_targeted = [], [], []
for tr, va in folds:
    pipe.fit(X_all.iloc[tr], y_all[tr])
    p = pipe.predict_proba(X_all.iloc[va])[:, 1]
    oof[va] = p
    aucs.append(roc_auc_score(y_all[va], p))
    prof, ntar = fold_profit(y_all[va], p)   # 规则: 分数前 15%, 无盈亏平衡过滤
    profits.append(prof)
    n_targeted.append(ntar)
    log(f"  fold AUC {aucs[-1]:.4f} 利润 ${prof} (联系 {ntar}/{len(va)})")

mean_auc, std_auc = float(np.mean(aucs)), float(np.std(aucs))
# 报告口径: 每折利润/折样本量 的均值 × 8000
profit_per_client = float(np.mean(np.array(profits) / fold_sizes))
report_profit = profit_per_client * 8000
log(f"CV AUC = {mean_auc:.4f} ± {std_auc:.4f}")
log(f"CV 平均利润/客户 = ${profit_per_client:.4f} → 折算 8000 人 = ${report_profit:,.0f}")

metrics = {
    "model": "XGBoost", "params": BEST_PARAMS, "seed": SEED, "n_folds": N_FOLDS,
    "fold_auc": [round(a, 6) for a in aucs],
    "cv_auc_mean": mean_auc, "cv_auc_std": std_auc,
    "fold_profit": [int(x) for x in profits],
    "fold_n_targeted": [int(x) for x in n_targeted],
    "fold_sizes": [int(s) for s in fold_sizes],
    "cv_profit_per_client": profit_per_client,
    "cv_profit_scaled_8000": report_profit,
    "strategy": "按预测概率降序联系前 15% (1200/8000); CV 显示前 15% 边际期望利润为正, 预算用满最优",
}

# ---------- 2. 全量训练 + 测试集预测 ----------
log("全量训练最终模型并预测测试集")
pipe.fit(X_all, y_all)
test_scores = pipe.predict_proba(X_test)[:, 1]
log(f"测试集分数: min {test_scores.min():.4f}, max {test_scores.max():.4f}, "
    f"mean {test_scores.mean():.4f}, NaN {int(np.isnan(test_scores).sum())}")

# ---------- 3. 生成提交文件 ----------
SUB.mkdir(exist_ok=True)
scores_path = SUB / "bank_marketing_test_scores.csv"
pd.Series(test_scores).to_csv(scores_path, index=False, header=False)
log(f"已写 {scores_path.name}: {len(test_scores)} 行")

k = min(int(round(BUDGET_FRAC * len(test_scores))), 1200)
targets = np.zeros(len(test_scores), dtype=int)
targets[np.argsort(-test_scores)[:k]] = 1
targets_path = SUB / "bank_marketing_test_targets.csv"
pd.Series(targets).to_csv(targets_path, index=False, header=False)
log(f"已写 {targets_path.name}: 联系 {int(targets.sum())} 人 (预算上限 1200)")
metrics["test_n_targeted"] = int(targets.sum())
metrics["test_score_min_targeted"] = float(test_scores[targets == 1].min())
metrics["test_score_max_nontargeted"] = float(test_scores[targets == 0].max())

# ---------- 提交文件校验 ----------
log("提交文件校验")
sc = pd.read_csv(scores_path, header=None)
tg = pd.read_csv(targets_path, header=None)
assert sc.shape == (8000, 1) and tg.shape == (8000, 1), "行列数不符"
assert sc[0].notna().all() and (sc[0].between(0, 1)).all(), "分数含 NaN 或越界"
assert tg[0].isin([0, 1]).all() and tg[0].sum() <= 1200, "目标文件非 0/1 或超预算"
ex_sc = pd.read_csv(ROOT / "MDS5020-Individual Project" / "Project Resources" / "bank_marketing_test_scores(example).csv", header=None)
ex_tg = pd.read_csv(ROOT / "MDS5020-Individual Project" / "Project Resources" / "bank_marketing_test_targets(example).csv", header=None)
assert sc.shape == ex_sc.shape and tg.shape == ex_tg.shape, "与 example 格式不一致"
log("校验通过: 行数/取值/预算约束/与 example 格式一致")

# ---------- 4. 图表 ----------
plt.rcParams.update({"figure.dpi": 120, "font.size": 10,
                     "font.sans-serif": ["Microsoft YaHei", "SimHei"],
                     "axes.unicode_minus": False})

# 图1: 阶段1+2 主要模型 CV AUC 对比
tc = pd.read_csv(OUT / "tuning_results.csv")
main = (tc[tc["model"].isin(["LogisticRegression", "DecisionTree", "RandomForest",
                             "XGBoost", "LightGBM"])]
        .groupby("model")
        .agg(mean_auc=("mean_auc", "max"), std_auc=("std_auc", "min"))
        .reset_index())
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(main["model"], main["mean_auc"], xerr=main["std_auc"],
        color="#4C72B0", alpha=0.85)
ax.set_xlabel("5-fold CV ROC-AUC")
ax.set_title("各模型最优配置 CV AUC 对比")
ax.invert_yaxis()
for i, (m, s) in enumerate(zip(main["mean_auc"], main["std_auc"])):
    ax.text(m + 0.001, i, f"{m:.4f}", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig1_model_comparison.png")
plt.close(fig)

# 图2: OOF ROC 曲线 (XGBoost vs 其他主要模型; 若 01 脚本的 OOF 中间产物不存在则只画最终模型)
oof_path = OUT / "oof_probs.npz"
fig, ax = plt.subplots(figsize=(6, 5))
if oof_path.exists():
    oof0 = np.load(oof_path)
    for name in ["LightGBM", "RandomForest", "LogisticRegression"]:
        if name in oof0.files:
            fpr, tpr, _ = roc_curve(oof0["y_true"], oof0[name])
            ax.plot(fpr, tpr, lw=1.2, label=f"{name} (初版)")
fpr, tpr, _ = roc_curve(y_all, oof)
ax.plot(fpr, tpr, lw=2, color="crimson", label=f"XGBoost tuned (AUC {mean_auc:.4f})")
ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("OOF ROC 曲线 (5-fold CV)")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig2_roc.png")
plt.close(fig)

# 图3: 利润-K% 曲线
curve = profit_vs_k(y_all, oof)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curve["k"] * 100, curve["profit_per_client"] * 8000, marker="o", ms=3)
ax.axvline(15, color="crimson", ls="--", lw=1, label="预算上限 15% (1200人)")
ax.set_xlabel("K (% 客户)")
ax.set_ylabel("折算 8000 人的预期利润 ($)")
ax.set_title("利润-预算曲线 (OOF, XGBoost tuned)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "fig3_profit_curve.png")
plt.close(fig)

# 图4: 特征重要性 (XGB gain, 聚合回原始特征)
booster = pipe.named_steps["clf"].get_booster()
feat_names = pipe.named_steps["prep"].get_feature_names_out()
gain = booster.get_score(importance_type="gain")
imp = pd.Series({feat_names[int(k.split("f")[1])]: v for k, v in gain.items()})
# one-hot 列名还原回原始特征
def base_feature(fname):
    return fname.split("__", 1)[1].split("_", 1)[0] if fname.startswith(("num__", "cat__")) else fname
imp.index = [base_feature(f) for f in imp.index]
imp = imp.groupby(level=0).sum().sort_values(ascending=True).tail(15)
fig, ax = plt.subplots(figsize=(7, 5))
imp.plot.barh(ax=ax, color="#55A868", alpha=0.85)
ax.set_xlabel("Gain importance (聚合到原始特征)")
ax.set_title("XGBoost 特征重要性 Top 15")
fig.tight_layout()
fig.savefig(FIG / "fig4_feature_importance.png")
plt.close(fig)

# 图5: 校准曲线
prob_true, prob_pred = calibration_curve(y_all, oof, n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(prob_pred, prob_true, marker="s", ms=4, label="XGBoost tuned")
ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
ax.set_xlabel("预测概率 (分箱均值)"); ax.set_ylabel("实际转化率")
ax.set_title("校准曲线 (OOF)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "fig5_calibration.png")
plt.close(fig)
log("图表已保存至 analysis/figures/")

# ---------- 5. 冻结环境 ----------
req = OUT / "requirements-freeze.txt"
import importlib.metadata as im
with open(req, "w", encoding="utf-8") as f:
    f.write(f"# python {platform.python_version()} @ mds5020 env\n")
    for pkg in ("pandas", "numpy", "scikit-learn", "xgboost", "lightgbm",
                "matplotlib", "seaborn", "imbalanced-learn"):
        f.write(f"{pkg}=={im.version(pkg)}\n")

with open(OUT / "final_cv_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
log("final_cv_metrics.json / requirements-freeze.txt 已保存")
log(f"=== 完成: CV AUC {mean_auc:.4f} ± {std_auc:.4f} | CV 利润(折算8000人) ${report_profit:,.0f} ===")
