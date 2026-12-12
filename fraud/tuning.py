from time import perf_counter

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config as C

def evaluate(model, preprocessor, X_train, y_train, X_dev, y_dev):
    preprocessor = clone(preprocessor)
    train_matrix = preprocessor.fit_transform(X_train)
    dev_matrix = preprocessor.transform(X_dev)
    model = clone(model)
    early_stopping = model.get_params().get("early_stopping_rounds") is not None

    start = perf_counter()
    if early_stopping:
        model.fit(train_matrix, y_train, eval_set=[(dev_matrix, y_dev)], verbose=False)
    else:
        model.fit(train_matrix, y_train)
    seconds = perf_counter() - start

    proba = model.predict_proba(dev_matrix)[:, 1]
    row = {
        "AUC": roc_auc_score(y_dev, proba),
        "AP": average_precision_score(y_dev, proba),
        "Time (s)": seconds}
    if early_stopping:
        row["best_n"] = model.best_iteration + 1
    return row

def evaluate_3fold(model, preprocessor, X, y):
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=C.INNER_SEED)
    rows = [
        evaluate(model, preprocessor, X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va])
        for tr, va in folds.split(X, y)]
    return pd.DataFrame(rows).mean().to_dict()


def rank(rows):
    return pd.DataFrame(rows).sort_values(["AUC", "AP"], ascending=False).reset_index(drop=True)
