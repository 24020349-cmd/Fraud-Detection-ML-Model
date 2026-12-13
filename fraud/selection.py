import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

from . import config as C

def score_features(X_train, y_train, seed):
    X_num = X_train.copy()
    X_num[C.STRING_CATEGORICAL] = OrdinalEncoder().fit_transform(X_num[C.STRING_CATEGORICAL])
    X_num[C.BOOLEAN] = X_num[C.BOOLEAN].astype(int)

    mi = mutual_info_classif(
        X_num, y_train,
        discrete_features=[col not in C.MI_CONTINUOUS for col in X_num.columns],
        n_neighbors=C.MI_N_NEIGHBORS, random_state=seed)
    scores = pd.DataFrame({"Feature": X_num.columns, "MI": mi})

    # Adjusted AUC
    adjusted = {}
    for col in X_num.columns:
        if col not in C.CATEGORICAL:
            auc = roc_auc_score(y_train, X_num[col])
            adjusted[col] = max(auc, 1 - auc)
    scores["Adjusted AUC"] = scores["Feature"].map(adjusted)

    return scores.sort_values(["MI", "Feature"], ascending=[False, True]).reset_index(drop=True)

def top_mi(scores, k):
    return list(scores["Feature"][:k])

def top_auc(scores, k):
    valid = scores.dropna()
    ranked = valid.sort_values(["Adjusted AUC", "Feature"], ascending=[False, True])
    return list(ranked["Feature"][:k])

def low_features(scores):
    low_mi = scores["MI"] < C.MI_LOW
    is_cat = scores["Feature"].isin(C.CATEGORICAL)
    low_auc = scores["Adjusted AUC"] < C.AUC_LOW
    return list(scores.loc[low_mi & (is_cat | low_auc), "Feature"]) 
