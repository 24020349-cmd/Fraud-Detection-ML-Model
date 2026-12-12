import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config as C
from .common import encode_steps, pick


# 12 feature mới, tính theo từng dòng nên không bị leakage
def add_features(df):
    out = df.copy()
    out["amount_to_balance_ratio"] = out["amount_usd"] / (out["account_balance_usd"] + 1)
    out["txn_rate_per_hour"] = out["txn_count_last_24h"] / (out["hours_since_last_txn"] + 0.1)
    out["velocity_is_zero"] = (out["velocity_score"] == 0).astype(int)
    out["has_cvv_retry"] = (out["cvv_retry_count"] > 0).astype(int)
    out["risk_flag_count"] = out[C.BOOLEAN].astype(int).sum(axis=1)
    out["foreign_and_ip_mismatch"] = (
        out["is_foreign_transaction"] & out["ip_country_mismatch"]).astype(int)
    out["no_auth_and_new_merchant"] = (
        (out["auth_method"] == "No Authentication") & out["is_new_merchant"]).astype(int)
    out["new_merchant_x_risk"] = out["is_new_merchant"].astype(int) * out["merchant_risk_score"]

    out["velocity_score_sq"] = out["velocity_score"] ** 2
    out["customer_age_sq"] = out["customer_age"] ** 2
    out["merchant_risk_sq"] = out["merchant_risk_score"] ** 2
    out["log_amount_sq"] = np.log1p(out["amount_usd"]) ** 2
    return out


# Giống V3 của Step 3, thêm các cột mới vào từng nhóm
def make_preprocessor_lr(cols):
    log_then_std = Pipeline([
        ("log1p", FunctionTransformer(np.log1p)),
        ("scaler", StandardScaler())])
    return ColumnTransformer([
        ("numeric_log_std", log_then_std, pick(C.LOG_SCALE + C.FE_LOG_SCALE, cols)),
        ("numeric_std", StandardScaler(), pick(C.ONLY_SCALE + C.FE_ONLY_SCALE, cols)),
        ("numeric_raw", "passthrough", pick(C.KEEP_RAW + C.FE_KEEP_RAW, cols))] + encode_steps(cols))


def make_preprocessor_xgb(cols, sparse_threshold=0.3):
    return ColumnTransformer(
        [("numeric", "passthrough", pick(C.NUMERIC + C.FE_ALL, cols))] + encode_steps(cols),
        sparse_threshold=sparse_threshold)
