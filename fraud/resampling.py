import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import add_features

class ScaledSMOTENC(SMOTENC):
    def fit_resample(self, X, y):
        raw = X[C.NUMERIC + C.CATEGORICAL + C.BOOLEAN]
        scaler = StandardScaler().fit(raw[C.NUMERIC])
        scaled = raw.copy()
        scaled[C.NUMERIC] = scaler.transform(raw[C.NUMERIC])

        X_res, y_res = super().fit_resample(scaled, y)

        new = X_res.iloc[len(raw):].copy()
        new[C.NUMERIC] = scaler.inverse_transform(new[C.NUMERIC])
        for col in C.NUMERIC:
            decimals = 0 if raw[col].dtype.kind == "i" else 2
            new[col] = new[col].round(decimals).astype(raw[col].dtype)

        X_out = pd.concat([raw, new], ignore_index=True)
        X_out = add_features(X_out)
        X_out = X_out[list(X.columns)]
        return X_out, y_res
