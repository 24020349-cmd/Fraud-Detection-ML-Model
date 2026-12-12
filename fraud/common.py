from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C


def load_data():
    train = pd.read_csv(C.DATA_DIR / "train.csv")
    test = pd.read_csv(C.DATA_DIR / "test.csv")

    X = train.drop(columns=["id", C.TARGET])
    y = train[C.TARGET].astype(int)
    X_test = test.drop(columns=["id"])
    return X, y, X_test


def bool_to_int(df):
    return df.astype(int)

def pick(group, cols):
    if cols is None:
        return group
    return [c for c in group if c in cols]

def encode_steps(cols=None):
    return [
        ("category", OneHotEncoder(handle_unknown="ignore"), pick(C.CATEGORICAL, cols)),
        ("boolean", FunctionTransformer(bool_to_int), pick(C.BOOLEAN, cols))]

# V1: baseline
def make_preprocessor(cols=None):
    return ColumnTransformer(
        [("numeric", "passthrough", pick(C.NUMERIC, cols))] + encode_steps(cols))

# V2: StandardScaler
def make_preprocessor_v2(cols=None):
    return ColumnTransformer([
        ("numeric_std", StandardScaler(), pick(C.LOG_SCALE + C.ONLY_SCALE, cols)),
        ("numeric_raw", "passthrough", pick(C.KEEP_RAW, cols))] + encode_steps(cols))

# V3: log1p + StandardScaler
def make_preprocessor_v3(cols=None):
    log_then_std = Pipeline([
        ("log1p", FunctionTransformer(np.log1p)),
        ("scaler", StandardScaler())])
    return ColumnTransformer([
        ("numeric_log_std", log_then_std, pick(C.LOG_SCALE, cols)),
        ("numeric_std", StandardScaler(), pick(C.ONLY_SCALE, cols)),
        ("numeric_raw", "passthrough", pick(C.KEEP_RAW, cols))] + encode_steps(cols))

def run_model(name, model, X, y, X_test, step, file_prefix, preprocessor=None, sampler=None, seeds=C.SEEDS, split_seed=None):
    if preprocessor is None:
        preprocessor = make_preprocessor()

    sample_sub = pd.read_csv(C.DATA_DIR / "sample_submission.csv")
    sub_folder = C.SUBMISSION_DIR / step
    sub_folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=C.TEST_SIZE, stratify=y,
            random_state=seed if split_seed is None else split_seed)

        if sampler is None:
            pipe = Pipeline([
                ("preprocess", clone(preprocessor)),
                ("model", clone(model).set_params(random_state=seed))])
        else:
            samplers = sampler if isinstance(sampler, (list, tuple)) else [sampler]
            steps = []
            for i, s in enumerate(samplers):
                steps.append((f"sampler_{i}", clone(s).set_params(random_state=seed)))
            steps.append(("preprocess", clone(preprocessor)))
            steps.append(("model", clone(model).set_params(random_state=seed)))
            pipe = ImbPipeline(steps)

        start = perf_counter()
        pipe.fit(X_train, y_train)
        train_time = perf_counter() - start

        train_proba = pipe.predict_proba(X_train)[:, 1]
        val_proba = pipe.predict_proba(X_val)[:, 1]

        row = {
            "Model": name,
            "Seed": seed,
            "Train ROC-AUC": roc_auc_score(y_train, train_proba),
            "Val ROC-AUC": roc_auc_score(y_val, val_proba),
            "Val AP": average_precision_score(y_val, val_proba),
            "Train Time (s)": train_time}
        
        if isinstance(model, LogisticRegression):
            row["n_iter"] = int(pipe.named_steps["model"].n_iter_[0])
        elif isinstance(model, MLPClassifier):
            row["n_iter"] = int(pipe.named_steps["model"].n_iter_)
        rows.append(row)
        
        print(f"{name} | seed {seed}: val_auc={row['Val ROC-AUC']:.6f} "
              f"| val_ap={row['Val AP']:.6f} | time={train_time:.2f}s")

        sample_sub[C.TARGET] = pipe.predict_proba(X_test)[:, 1]
        sample_sub.to_csv(sub_folder / f"sub_{file_prefix}_seed{seed}.csv", index=False)

    return pd.DataFrame(rows)
