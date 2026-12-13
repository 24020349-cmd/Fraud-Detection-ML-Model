import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            
DATA_DIR = ROOT / "playground-series-s6e11"              
SUBMISSION_DIR = ROOT / "submissions"                      

TARGET = "is_fraud"
SEEDS = [101, 202, 303]
TEST_SIZE = 0.20
N_JOBS = min(4, os.cpu_count() or 1)

# Phân loại cột
NUMERIC = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "merchant_risk_score", "prior_disputes"]
STRING_CATEGORICAL = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
CATEGORICAL = STRING_CATEGORICAL + ["time_of_day_hour", "day_of_week"]
BOOLEAN = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
    "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]

# Step 3 (phân loại các cột numeric để scale)
LOG_SCALE = [                      
    "amount_usd", "distance_from_home_km", "account_balance_usd", "velocity_score",
    "merchant_risk_score", "hours_since_last_txn", "txn_count_last_24h"]
ONLY_SCALE = ["card_age_months", "customer_age"]        
KEEP_RAW = ["cvv_retry_count", "prior_disputes"]        

# Step 4 (chọn feature)
MI_CONTINUOUS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
MI_N_NEIGHBORS = 3 # default
MI_LOW = 0.0005                     
AUC_LOW = 0.51                      

# Step 5 (feature mới)
FE_DOMAIN = [
    "amount_to_balance_ratio", "txn_rate_per_hour", "velocity_is_zero", "has_cvv_retry",
    "risk_flag_count", "foreign_and_ip_mismatch", "no_auth_and_new_merchant", "new_merchant_x_risk"]
FE_SQUARED = ["velocity_score_sq", "customer_age_sq", "merchant_risk_sq", "log_amount_sq"]
FE_ALL = FE_DOMAIN + FE_SQUARED
FE_LOG_SCALE = ["amount_to_balance_ratio", "txn_rate_per_hour", "new_merchant_x_risk"]
FE_ONLY_SCALE = FE_SQUARED
FE_KEEP_RAW = [
    "velocity_is_zero", "has_cvv_retry", "risk_flag_count",
    "foreign_and_ip_mismatch", "no_auth_and_new_merchant"]
MI_CONTINUOUS = MI_CONTINUOUS + FE_LOG_SCALE + ["velocity_score_sq", "merchant_risk_sq", "log_amount_sq"] 

# Step 6 (tinh chỉnh tham số)
TUNE_SEED = 101
INNER_SEED = 42
MAX_TREES = 4000
EARLY_STOPPING_ROUNDS = 100
TREE_SCALES = [round(1.0 + 0.1 * i, 1) for i in range(21)]

# Step 7 (imbalanced data)
SAMPLING_STRATEGY = [0.05, 0.1, 0.25, 0.5, 0.7, 1.0]
UNDER_SMOTE_PAIRS = [(0.02, 0.1), (0.05, 0.1), (0.05, 0.25), (0.1, 0.25), (0.1, 0.5), (0.2, 0.5)]


# Tham số baseline (Step 2)
LR_PARAMS = {
    "solver": "lbfgs",
    "C": 1.0,
    "max_iter": 2000,
    "tol": 1e-4,
    "class_weight": None,
    "fit_intercept": True}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "scale_pos_weight": 1.0,
    "n_jobs": N_JOBS}

LR_TUNED = {**LR_PARAMS, "C": 0.05, "solver": "liblinear", "l1_ratio": 1.0}

XGB_TUNED = {
    **XGB_PARAMS,
    "subsample": 0.7,
    "reg_lambda": 1.0,
    "reg_alpha": 2.0,
    "min_child_weight": 5,
    "max_depth": 2,
    "learning_rate": 0.05,
    "gamma": 0.0,
    "colsample_bytree": 0.6,
    "n_estimators": 3214}

# Step 8 (MLP)
MLP_PARAMS = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-3,
    "batch_size": 512,
    "learning_rate_init": 1e-3,
    "max_iter": 30,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 10}

MLP_TUNED = {**MLP_PARAMS, "alpha": 1e-2}
