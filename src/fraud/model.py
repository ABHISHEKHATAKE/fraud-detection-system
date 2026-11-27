"""Model layer.

* ``FraudModel`` bundles everything needed at inference (encoder, optional Isolation-Forest
  anomaly feature, gradient-boosting model) into ONE picklable object -> no skew.
* Backends: LightGBM (preferred, exact TreeSHAP via ``pred_contrib``) with automatic
  fallback to scikit-learn's HistGradientBoosting (+ occlusion attributions).
* Imbalance strategies: none | class_weight | undersample | smote (own implementation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors

from .features import NUMERIC_FEATURES, categorical_columns, numeric_columns

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:                                   # pragma: no cover
    lgb, HAS_LGBM = None, False

STRATEGIES = ["none", "class_weight", "undersample", "smote"]


class CategoryEncoder:
    """Ordinal encoder fitted on TRAIN only; unseen categories -> -1 (treated as missing)."""

    def fit(self, df: pd.DataFrame, cols):
        self.cols = list(cols)
        self.maps = {c: {v: i for i, v in enumerate(sorted(df[c].astype(str).unique()))} for c in self.cols}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.cols:
            out[c] = df[c].astype(str).map(self.maps[c]).fillna(-1).astype(int)
        return out


def smote(X: np.ndarray, y: np.ndarray, cat_idx, target_ratio=0.2, k=5, seed=0):
    """Minimal SMOTE: interpolate numeric columns between a fraud and one of its k nearest
    fraud neighbours; categorical columns are copied from the base sample."""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    n_neg = int((y == 0).sum())
    n_new = max(int(target_ratio * n_neg) - len(pos), 0)
    if n_new == 0 or len(pos) < 3:
        return X, y
    Xp = X[pos]
    num_idx = [i for i in range(X.shape[1]) if i not in set(cat_idx)]
    Z = Xp[:, num_idx]
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(pos))).fit(Zs)
    neigh = nn.kneighbors(Zs, return_distance=False)[:, 1:]
    base = rng.integers(0, len(pos), n_new)
    nb = neigh[base, rng.integers(0, neigh.shape[1], n_new)]
    lam = rng.random((n_new, 1))
    new = Xp[base].copy()
    new[:, num_idx] = Z[base] + lam * (Z[nb] - Z[base])
    return np.vstack([X, new]), np.r_[y, np.ones(n_new, dtype=y.dtype)]


class _GBM:
    """Thin wrapper unifying LightGBM and sklearn HGB."""

    def __init__(self, backend: str, params: dict, cat_cols, seed: int):
        self.backend, self.p, self.cat_cols, self.seed = backend, params, list(cat_cols), seed

    def fit(self, X: pd.DataFrame, y, sample_weight=None, X_val=None, y_val=None):
        p = self.p
        if self.backend == "lightgbm":
            self.model = lgb.LGBMClassifier(
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                num_leaves=p["max_leaves"], min_child_samples=p["min_samples_leaf"],
                reg_lambda=p["l2"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                random_state=self.seed, n_jobs=-1, verbosity=-1)
            kw = {}
            if X_val is not None:
                kw = dict(eval_set=[(X_val, y_val)], eval_metric="average_precision",
                          callbacks=[lgb.early_stopping(40, verbose=False)])
            self.model.fit(X, y, sample_weight=sample_weight, categorical_feature=self.cat_cols, **kw)
        else:
            mask = [c in self.cat_cols for c in X.columns]
            self.model = HistGradientBoostingClassifier(
                max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
                max_leaf_nodes=p["max_leaves"], min_samples_leaf=p["min_samples_leaf"],
                l2_regularization=p["l2"], categorical_features=mask,
                early_stopping=False, random_state=self.seed)
            self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]


class FraudModel:
    def __init__(self, params: dict, strategy: str = "none", use_iforest: bool = False,
                 backend: str = "auto", seed: int = 42, cfg_model: dict | None = None):
        assert strategy in STRATEGIES
        if backend == "auto":
            backend = "lightgbm" if HAS_LGBM else "sklearn"
        if backend == "lightgbm" and not HAS_LGBM:
            raise RuntimeError("lightgbm is not installed; use backend: auto or sklearn")
        self.params, self.strategy, self.use_iforest = params, strategy, use_iforest
        self.backend, self.seed = backend, seed
        self.cfg_model = cfg_model or params

    # ------------------------------------------------------------ matrices
    @property
    def columns(self):
        return self.num_cols + self.cat_cols + (["iforest_score"] if self.use_iforest else [])

    def _matrix(self, feats: pd.DataFrame) -> pd.DataFrame:
        X = feats[self.num_cols].copy()
        for c in self.num_cols[len(NUMERIC_FEATURES):]:               # extras: keep compact float32
            X[c] = X[c].astype("float32")
        for c in self.num_cols[:len(NUMERIC_FEATURES)]:
            X[c] = X[c].astype(float)
        X = pd.concat([X, self.encoder.transform(feats)], axis=1)
        if self.use_iforest:
            Z = self.imputer.transform(feats[self.num_cols])
            X["iforest_score"] = -self.iforest.score_samples(Z)
        return X[self.columns]

    # ----------------------------------------------------------------- fit
    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None):
        self.num_cols, self.cat_cols = numeric_columns(train), categorical_columns(train)
        self.encoder = CategoryEncoder().fit(train, self.cat_cols)
        if self.use_iforest:
            self.imputer = SimpleImputer(strategy="median").fit(train[self.num_cols])
            Z = self.imputer.transform(train[self.num_cols])
            self.iforest = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=-1).fit(Z)
        X, y = self._matrix(train), train["is_fraud"].to_numpy()
        cm = self.cfg_model
        w = None
        rng = np.random.default_rng(self.seed)
        if self.strategy == "class_weight":
            ratio = (y == 0).sum() / max((y == 1).sum(), 1)
            w = np.where(y == 1, ratio ** cm.get("class_weight_power", 0.5), 1.0)
        elif self.strategy == "undersample":
            neg = np.where(y == 0)[0]
            keep_n = min(len(neg), int(cm.get("undersample_ratio", 10) * (y == 1).sum()))
            idx = np.sort(np.r_[np.where(y == 1)[0], rng.choice(neg, keep_n, replace=False)])
            X, y = X.iloc[idx], y[idx]
        elif self.strategy == "smote":
            dt = "float32" if len(self.num_cols) > len(NUMERIC_FEATURES) else float   # save RAM with many extras
            Xa = X.to_numpy(dtype=dt)
            Z = np.where(np.isnan(Xa), np.nanmedian(Xa, axis=0), Xa)
            cat_idx = [list(X.columns).index(c) for c in self.cat_cols]
            Z, y = smote(Z, y, cat_idx, cm.get("smote_target_ratio", 0.2), seed=self.seed)
            X = pd.DataFrame(Z, columns=X.columns)
            X[self.cat_cols] = X[self.cat_cols].round().astype(int)
        self.gbm = _GBM(self.backend, self.params, self.cat_cols, self.seed)
        if valid is not None and self.backend == "lightgbm":
            self.gbm.fit(X, y, w, self._matrix(valid), valid["is_fraud"].to_numpy())
        else:
            self.gbm.fit(X, y, w)
        # background sample used by the sklearn-fallback attribution (not needed for LightGBM)
        self.background = self._matrix(train).sample(16, random_state=self.seed).reset_index(drop=True)
        return self

    # ----------------------------------------------------------- inference
    def predict_proba(self, feats: pd.DataFrame) -> np.ndarray:
        return self.gbm.predict_proba(self._matrix(feats))

    def contributions(self, feats: pd.DataFrame):
        """Per-feature contribution to the log-odds of fraud (n x F), plus the bias term.

        LightGBM  -> exact TreeSHAP (pred_contrib).
        sklearn   -> background-marginalised occlusion: log-odds drop when one feature is replaced by
        values from a 16-row training background (a single-feature, SHAP-like approximation).
        """
        X = self._matrix(feats)
        if self.backend == "lightgbm":
            c = self.gbm.model.booster_.predict(X, pred_contrib=True)
            return pd.DataFrame(c[:, :-1], columns=X.columns, index=feats.index), c[:, -1]
        eps = 1e-6
        logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
        full = logit(self.gbm.predict_proba(X))
        B, F, cols = len(self.background), X.shape[1], list(X.columns)
        out = np.zeros((len(X), F))
        bg = self.background[cols].to_numpy(dtype=float)
        for lo in range(0, len(X), 150):                                # chunk to bound memory
            xc = X.iloc[lo:lo + 150].to_numpy(dtype=float)
            m = len(xc)
            # one big matrix: for every feature j, every row repeated B times with column j <- background
            big = np.repeat(xc[None, :, :], F, axis=0)                  # (F, m, F)
            big = np.repeat(big[:, :, None, :], B, axis=2)              # (F, m, B, F)
            for j in range(F):
                big[j, :, :, j] = bg[None, :, j]
            pred = logit(self.gbm.predict_proba(pd.DataFrame(big.reshape(-1, F), columns=cols)))
            pred = pred.reshape(F, m, B).mean(axis=2)                   # (F, m)
            out[lo:lo + m] = full[lo:lo + m, None] - pred.T
        return pd.DataFrame(out, columns=cols, index=feats.index), np.zeros(len(X))

    def global_importance(self, feats: pd.DataFrame, max_rows: int = 1500) -> pd.Series:
        sample = feats.sample(min(len(feats), max_rows), random_state=0)
        contrib, _ = self.contributions(sample)
        return contrib.abs().mean().sort_values(ascending=False)


def model_params(cfg_model: dict) -> dict:
    keys = ["max_leaves", "learning_rate", "n_estimators", "min_samples_leaf", "l2"]
    return {k: cfg_model[k] for k in keys}
