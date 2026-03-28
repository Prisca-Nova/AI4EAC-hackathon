"""
============================================================
  LIQUIDITY STRESS PREDICTION — FULL ML PIPELINE
  Metric: 60% Log Loss + 40% ROC-AUC (lower score = better)
============================================================
Drop Train.csv in the same folder and run:
    python liquidity_stress_pipeline.py
Output: submission.csv  (ID | TargetLogLoss | TargetRAUC)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb

# ─────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────
TRAIN_PATH  = "Train.csv"
TEST_PATH   = "Test.csv"
OUTPUT_PATH = "submission.csv"

TARGET   = "liquidity_stress_next_30d"
ID_COL   = "ID"
N_FOLDS  = 5
SEED     = 42

MONTHS   = [1, 2, 3, 4, 5, 6]   # M1 = most recent, M6 = oldest
TX_TYPES = [
    "paybill",
    "merchantpay",
    "transfer_from_bank",
    "mm_send",
    "received",
    "deposit",
    "withdraw",
]

# ─────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────
def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test  = pd.read_csv(TEST_PATH)
    print(f"Train: {train.shape}  |  Test: {test.shape}")
    print(f"Target distribution:\n{train[TARGET].value_counts(normalize=True).round(3)}")
    return train, test


# ─────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── 2a. Trend features: M1 vs M2-M6 average (recency signal) ──────────
    for tx in TX_TYPES:
        for metric in ["volume", "total_value"]:
            cols_hist = [f"m{m}_{tx}_{metric}" for m in range(2, 7)
                         if f"m{m}_{tx}_{metric}" in df.columns]
            col_m1   = f"m1_{tx}_{metric}"
            if col_m1 in df.columns and cols_hist:
                hist_avg = df[cols_hist].mean(axis=1)
                # Ratio: how does M1 compare to historical average?
                df[f"{tx}_{metric}_m1_vs_hist"] = df[col_m1] / (hist_avg + 1e-6)
                # Absolute delta
                df[f"{tx}_{metric}_m1_delta"]   = df[col_m1] - hist_avg

    # ── 2b. Balance trend features ──────────────────────────────────────────
    bal_cols = [f"m{m}_daily_avg_bal" for m in MONTHS]
    existing_bal = [c for c in bal_cols if c in df.columns]
    if existing_bal:
        bal_vals = df[existing_bal].values  # shape: (n, 6)

        # Slope of balance over 6 months (linear regression coefficient)
        x = np.arange(len(existing_bal), dtype=float)
        x -= x.mean()
        x_norm = x / (x @ x)
        df["bal_trend_slope"] = bal_vals @ x_norm

        # Recent balance vs 6-month average
        df["bal_m1_vs_avg"]   = df["m1_daily_avg_bal"] / (df[existing_bal].mean(axis=1) + 1e-6)

        # Minimum balance in last 3 months (liquidity floor)
        df["bal_min_3m"]      = df[[f"m{m}_daily_avg_bal" for m in [1,2,3]
                                     if f"m{m}_daily_avg_bal" in df.columns]].min(axis=1)

        # Balance volatility (std across months)
        df["bal_volatility"]  = df[existing_bal].std(axis=1)

        # Balance drawdown: max_bal - current_bal
        df["bal_drawdown"]    = df[existing_bal].max(axis=1) - df["m1_daily_avg_bal"]

    # ── 2c. Cash-flow ratios (M1, most recent month) ──────────────────────
    inflow_cols  = ["m1_received_total_value", "m1_deposit_total_value",
                    "m1_transfer_from_bank_total_value"]
    outflow_cols = ["m1_withdraw_total_value", "m1_paybill_total_value",
                    "m1_mm_send_total_value", "m1_merchantpay_total_value"]

    inflow_cols  = [c for c in inflow_cols  if c in df.columns]
    outflow_cols = [c for c in outflow_cols if c in df.columns]

    if inflow_cols and outflow_cols:
        df["total_inflow_m1"]  = df[inflow_cols].sum(axis=1)
        df["total_outflow_m1"] = df[outflow_cols].sum(axis=1)
        df["net_cashflow_m1"]  = df["total_inflow_m1"] - df["total_outflow_m1"]
        df["outflow_ratio_m1"] = df["total_outflow_m1"] / (df["total_inflow_m1"] + 1e-6)
        # Same for M2 and M3
        for m in [2, 3]:
            in_  = [f"m{m}_received_total_value", f"m{m}_deposit_total_value",
                    f"m{m}_transfer_from_bank_total_value"]
            out_ = [f"m{m}_withdraw_total_value", f"m{m}_paybill_total_value",
                    f"m{m}_mm_send_total_value", f"m{m}_merchantpay_total_value"]
            in_  = [c for c in in_  if c in df.columns]
            out_ = [c for c in out_ if c in df.columns]
            if in_ and out_:
                df[f"net_cashflow_m{m}"]  = df[in_].sum(axis=1) - df[out_].sum(axis=1)
                df[f"outflow_ratio_m{m}"] = df[out_].sum(axis=1) / (df[in_].sum(axis=1) + 1e-6)

    # ── 2d. Withdrawal intensity ───────────────────────────────────────────
    wd_vol  = [f"m{m}_withdraw_volume"      for m in MONTHS if f"m{m}_withdraw_volume" in df.columns]
    wd_val  = [f"m{m}_withdraw_total_value" for m in MONTHS if f"m{m}_withdraw_total_value" in df.columns]
    if wd_vol and wd_val:
        df["total_withdrawals_6m"]     = df[wd_val].sum(axis=1)
        df["withdraw_acceleration"]    = (
            df[[f"m{m}_withdraw_total_value" for m in [1,2] if f"m{m}_withdraw_total_value" in df.columns]].sum(axis=1) /
            (df[[f"m{m}_withdraw_total_value" for m in [3,4,5,6] if f"m{m}_withdraw_total_value" in df.columns]].sum(axis=1) + 1e-6)
        )

    # ── 2e. Transaction diversity (unique counterparties) ─────────────────
    for tx, ent in [("paybill", "companies"), ("merchantpay", "merchants"),
                    ("mm_send", "recipients"), ("received", "senders"),
                    ("deposit", "agents"), ("withdraw", "agents")]:
        cols = [f"m{m}_{tx}_{ent}" for m in MONTHS if f"m{m}_{tx}_{ent}" in df.columns]
        if cols:
            df[f"{tx}_avg_unique_{ent}"] = df[cols].mean(axis=1)
            df[f"{tx}_m1_{ent}"]         = df[cols[0]] if cols else 0

    # ── 2f. Activity dropout (months with zero transactions) ──────────────
    for tx in TX_TYPES:
        vol_cols = [f"m{m}_{tx}_volume" for m in MONTHS if f"m{m}_{tx}_volume" in df.columns]
        if vol_cols:
            df[f"{tx}_inactive_months"] = (df[vol_cols] == 0).sum(axis=1)

    # ── 2g. Total activity volume (engagement breadth) ────────────────────
    all_vol_m1 = [f"m1_{tx}_volume" for tx in TX_TYPES if f"m1_{tx}_volume" in df.columns]
    if all_vol_m1:
        df["total_tx_volume_m1"] = df[all_vol_m1].sum(axis=1)

    # ── 2h. Balance-to-outflow coverage ratio ─────────────────────────────
    if "m1_daily_avg_bal" in df.columns and "total_outflow_m1" in df.columns:
        df["bal_outflow_coverage"] = df["m1_daily_avg_bal"] / (df["total_outflow_m1"] + 1e-6)

    return df


# ─────────────────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────────────────
def preprocess(train: pd.DataFrame, test: pd.DataFrame):
    # Apply feature engineering
    train = build_features(train)
    test  = build_features(test)

    # Categorical columns
    cat_cols = [c for c in train.columns
                if train[c].dtype == "object" and c not in [ID_COL, TARGET]]

    # Label-encode categoricals (LightGBM handles them natively)
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train[col], test[col]], axis=0).astype(str)
        le.fit(combined)
        train[col] = le.transform(train[col].astype(str))
        test[col]  = le.transform(test[col].astype(str))

    feature_cols = [c for c in train.columns if c not in [ID_COL, TARGET]]

    X      = train[feature_cols]
    y      = train[TARGET]
    X_test = test[feature_cols]

    # Align test columns to training
    X_test = X_test.reindex(columns=X.columns, fill_value=0)

    print(f"\nFeature matrix: {X.shape}  |  Engineered features: {X.shape[1]}")
    return X, y, X_test, test[ID_COL]


# ─────────────────────────────────────────────────────────
# 4. LGBM PARAMETERS
# ─────────────────────────────────────────────────────────
LGB_PARAMS = {
    "objective":        "binary",
    "metric":           ["binary_logloss", "auc"],
    "boosting_type":    "gbdt",
    "n_estimators":     2000,
    "learning_rate":    0.03,
    "num_leaves":       63,
    "max_depth":        -1,
    "min_child_samples": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "scale_pos_weight": None,   # set automatically from class balance
    "random_state":     SEED,
    "n_jobs":           -1,
    "verbose":          -1,
}


# ─────────────────────────────────────────────────────────
# 5. CROSS-VALIDATED TRAINING
# ─────────────────────────────────────────────────────────
def train_cv(X, y, X_test):
    skf       = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    # Class imbalance weight
    pos_ratio = y.sum() / len(y)
    scale_pos = (1 - pos_ratio) / pos_ratio
    print(f"\nClass balance — positive rate: {pos_ratio:.3f}  |  scale_pos_weight: {scale_pos:.2f}")

    params = LGB_PARAMS.copy()
    params["scale_pos_weight"] = scale_pos

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[trn_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[trn_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )

        val_prob = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_prob

        fold_ll  = log_loss(y_val, val_prob)
        fold_auc = roc_auc_score(y_val, val_prob)
        fold_score = 0.6 * fold_ll + 0.4 * (1 - fold_auc)   # lower = better
        print(f"  Fold {fold}: LogLoss={fold_ll:.4f}  AUC={fold_auc:.4f}  "
              f"Competition Score={fold_score:.4f}  "
              f"(best iter={model.best_iteration_})")

        test_preds += model.predict_proba(X_test)[:, 1] / N_FOLDS

    oof_ll    = log_loss(y, oof_preds)
    oof_auc   = roc_auc_score(y, oof_preds)
    oof_score = 0.6 * oof_ll + 0.4 * (1 - oof_auc)
    print(f"\n{'='*55}")
    print(f"  OOF LogLoss : {oof_ll:.4f}")
    print(f"  OOF ROC-AUC : {oof_auc:.4f}")
    print(f"  OOF Combined: {oof_score:.4f}  (60% LL + 40% (1-AUC))")
    print(f"{'='*55}")

    return test_preds, oof_preds


# ─────────────────────────────────────────────────────────
# 6. GENERATE SUBMISSION
# ─────────────────────────────────────────────────────────
def make_submission(test_ids, test_preds):
    submission = pd.DataFrame({
        "ID":           test_ids.values,
        "TargetLogLoss": test_preds,
        "TargetRAUC":    test_preds,
    })
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"\n✅  Submission saved → {OUTPUT_PATH}  ({len(submission):,} rows)")
    print(f"    Predicted probability stats:")
    print(f"    mean={test_preds.mean():.4f}  std={test_preds.std():.4f}  "
          f"min={test_preds.min():.4f}  max={test_preds.max():.4f}")
    return submission


# ─────────────────────────────────────────────────────────
# 7. FEATURE IMPORTANCE SUMMARY
# ─────────────────────────────────────────────────────────
def feature_importance_report(X, y):
    """Train one quick model on full data and print top features."""
    pos_ratio = y.sum() / len(y)
    params = LGB_PARAMS.copy()
    params["scale_pos_weight"] = (1 - pos_ratio) / pos_ratio
    params["n_estimators"] = 500

    model = lgb.LGBMClassifier(**params)
    model.fit(X, y)

    imp = pd.Series(model.feature_importances_, index=X.columns)
    top = imp.sort_values(ascending=False).head(20)
    print("\n── Top 20 Features (gain importance) ──")
    for feat, score in top.items():
        print(f"  {feat:<50s}  {score:>8.1f}")


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  LIQUIDITY STRESS PREDICTION PIPELINE")
    print("=" * 55)

    # 1. Load
    train, test = load_data()

    # 2. Preprocess + feature engineering
    X, y, X_test, test_ids = preprocess(train, test)

    # 3. Cross-validated training
    test_preds, oof_preds = train_cv(X, y, X_test)

    # 4. Save submission
    submission = make_submission(test_ids, test_preds)

    # 5. Feature importance
    feature_importance_report(X, y)

    print("\n🏁  Done! Upload submission.csv to the leaderboard.")
