"""Os seis algoritmos, métricas, validação cruzada e intervalos por bootstrap agrupado por pixel."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


# --------------------------------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------------------------------
def make_model(name: str, cfg, seed: Optional[int] = None) -> Pipeline:
    """Imputação pela mediana do treino + modelo. MLR e SVM com covariáveis padronizadas; SVM também com o alvo
    padronizado (C e epsilon na escala do desvio-padrão do estoque)."""
    seed = cfg.seed if seed is None else seed
    p = cfg.hyperparams(name)
    steps = [("imp", SimpleImputer(strategy="median"))]
    if name == "MLR":
        steps += [("sc", StandardScaler()), ("model", LinearRegression(**p))]
    elif name == "CART":
        steps += [("model", DecisionTreeRegressor(random_state=seed, **p))]
    elif name == "RF":
        steps += [("model", RandomForestRegressor(n_jobs=-1, random_state=seed, **p))]
    elif name == "XGB":
        import xgboost as xgb
        steps += [("model", xgb.XGBRegressor(n_jobs=-1, random_state=seed, **p))]
    elif name == "SVM":
        steps += [("sc", StandardScaler()),
                  ("model", TransformedTargetRegressor(regressor=SVR(kernel="rbf", **p), transformer=StandardScaler()))]
    elif name == "Cubist":
        from cubist import Cubist
        steps += [("model", Cubist(random_state=seed, **p))]
    else:
        raise ValueError(name)
    return Pipeline(steps)


def fit_predict(name, cfg, X_tr, y_tr, X_te, seed=None):
    m = make_model(name, cfg, seed)
    m.fit(X_tr, y_tr)
    return m, np.clip(m.predict(X_te), 0, None)   # estoque não negativo


# --------------------------------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------------------------------
def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 2 * np.mean((y - y.mean()) * (p - p.mean())) / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def metrics(y, p) -> Dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"R2": r2(y, p), "rho": float(spearmanr(y, p).statistic), "CCC": float(ccc(y, p)),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "MAE": float(np.mean(np.abs(y - p))),
            "vies": float(np.mean(y - p))}


class ClusterBootstrap:
    """Reamostragem de pixels (com as amostras de cada pixel), para ICs que respeitam a dependência."""

    def __init__(self, unit: np.ndarray, n_boot: int, seed: int):
        self.members = pd.Series(np.arange(len(unit))).groupby(unit).apply(np.asarray).tolist()
        rng = np.random.default_rng(seed)
        draws = [rng.integers(0, len(self.members), len(self.members)) for _ in range(n_boot)]
        self._idx = [np.concatenate([self.members[j] for j in d]) for d in draws]   # calculados uma vez

    def indices(self):
        return iter(self._idx)

    def ci(self, fn, *arrays, q=(2.5, 97.5)):
        vals = np.array([fn(*[a[i] for a in arrays]) for i in self.indices()])
        return np.nanpercentile(vals, q)


# --------------------------------------------------------------------------------------------------
# Validação cruzada
# --------------------------------------------------------------------------------------------------
def oof_predictions(name, cfg, X: pd.DataFrame, y: np.ndarray, splits, seed=None) -> np.ndarray:
    """Predições fora da amostra para desenhos em que cada amostra é testada uma vez (kNNDM, compartimento)."""
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
        _, oof[te] = fit_predict(name, cfg, X.iloc[tr], y[tr], X.iloc[te], seed)
    return oof


def repeated_predictions(name, cfg, X, y, splits) -> List[np.ndarray]:
    """Predições do conjunto de teste em cada partição aleatória (uma lista, na ordem das partições)."""
    out = []
    for r, (tr, te) in enumerate(splits):
        _, p = fit_predict(name, cfg, X.iloc[tr], y[tr], X.iloc[te], seed=cfg.seed + r)
        out.append(p)
    return out


def summarize_oof(y, oof, boot: ClusterBootstrap) -> Dict[str, float]:
    ok = np.isfinite(oof)
    res = metrics(y[ok], oof[ok])
    for k, fn in [("R2", r2), ("rho", lambda a, b: spearmanr(a, b).statistic), ("CCC", ccc),
                  ("MAE", lambda a, b: np.mean(np.abs(a - b))), ("vies", lambda a, b: np.mean(a - b))]:
        lo, hi = boot.ci(fn, y, np.where(ok, oof, np.nan)) if ok.all() else (np.nan, np.nan)
        res[f"{k}_inf"], res[f"{k}_sup"] = lo, hi
    return res


def summarize_repeated(y, preds, splits) -> Dict[str, float]:
    per = pd.DataFrame([metrics(y[te], p) for (tr, te), p in zip(splits, preds)])
    res = per.mean().to_dict()
    for k in per.columns:
        res[f"{k}_inf"], res[f"{k}_sup"] = np.percentile(per[k], [2.5, 97.5])
    return res


def paired_delta_oof(y, oof_a, oof_b, boot: ClusterBootstrap, fn=r2):
    """Diferença fn(b) - fn(a) com IC por bootstrap pareado de pixels."""
    d = fn(y, oof_b) - fn(y, oof_a)
    lo, hi = boot.ci(lambda yy, a, b: fn(yy, b) - fn(yy, a), y, oof_a, oof_b)
    return d, lo, hi


def paired_delta_repeated(y, preds_a, preds_b, splits, fn=r2):
    d = np.array([fn(y[te], pb) - fn(y[te], pa) for (tr, te), pa, pb in zip(splits, preds_a, preds_b)])
    return d.mean(), *np.percentile(d, [2.5, 97.5])
