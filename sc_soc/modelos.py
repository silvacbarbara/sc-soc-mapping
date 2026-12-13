"""Estruturas de modelo, métricas, validação cruzada e intervalos por bootstrap de pixels.

  GAM  aditivo penalizado: cada covariável numérica vira uma curva suave (B-splines cúbicas, 5 nós nos quantis), as indicadoras
       entram como efeitos fixos, e uma penalização ridge única, escolhida por validação cruzada generalizada só nos
       dados de treino, controla a suavidade. Não há termos de interação: o efeito de cada covariável é o mesmo em
       toda a paisagem.
  RF   Random Forest: curvas e interações livres.
  CART árvore única rasa: limiares e compartimentos (regras do tipo solo e paisagem).
  GBM  boosting de gradiente com a mesma configuração em três variantes que diferem só no que pode interagir:
       aditivo (cada árvore usa uma covariável), restrito (só os pares de config.INTERACTION_PAIRS interagem; as demais
       covariáveis entram de forma aditiva) e livre (qualquer interação).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import config as C

BINARY = r"^(forma__|lulc__)"
NUMERIC = r"^(?!forma__|lulc__)"


def interaction_groups(cols: List[str], mode: str):
    """Restrições de interação do boosting a partir dos nomes das colunas. No modo restrito cada covariável fora dos
    pares teóricos vira um grupo de uma só variável (efeito aditivo); a forma entra pelas seis indicadoras."""
    if mode == "aditivo":
        return "no_interactions"
    if mode == "livre":
        return None
    idx = {c: i for i, c in enumerate(cols)}
    expand = lambda v: [idx[c] for c in cols if c.startswith("forma__")] if v == "forma" else ([idx[v]] if v in idx else [])
    groups, covered = [], set()
    for a, b in C.INTERACTION_PAIRS:
        g = set(expand(a)) | set(expand(b))
        if len(g) > 1:
            groups.append(g)
            covered |= g
    return groups + [{i} for i in range(len(cols)) if i not in covered]


class GBM:
    """HistGradientBoostingRegressor com restrições montadas no ajuste, a partir das colunas de X."""

    def __init__(self, mode: str, params: dict, seed: int):
        self.mode, self.params, self.seed = mode, params, seed

    def fit(self, X, y):
        cols = list(X.columns)
        self.model_ = HistGradientBoostingRegressor(interaction_cst=interaction_groups(cols, self.mode),
                                                    random_state=self.seed, **self.params)
        self.model_.fit(X.to_numpy(float), y)
        self.cols_ = cols
        return self

    def predict(self, X):
        return self.model_.predict(X[self.cols_].to_numpy(float))


def make_model(name: str, cfg, seed: int | None = None):
    seed = cfg.seed if seed is None else seed
    if name == "GAM":
        # Nós nos quantis da covariável (resolução onde há dados) e extrapolação constante (sem retas fora do
        # intervalo de treino, o que importa na transferência).
        num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            SplineTransformer(n_knots=C.GAM_KNOTS, degree=3, knots="quantile",
                                              extrapolation="constant"))
        pre = ColumnTransformer([("num", num, make_column_selector(pattern=NUMERIC)),
                                 ("bin", SimpleImputer(strategy="constant", fill_value=0),
                                  make_column_selector(pattern=BINARY))])
        return Pipeline([("pre", pre), ("model", RidgeCV(alphas=C.GAM_ALPHAS))])
    if name == "RF":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("model", RandomForestRegressor(n_jobs=-1, random_state=seed, **cfg.rf_params()))])
    if name == "CART":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("model", DecisionTreeRegressor(random_state=seed, **C.CART_PARAMS))])
    if name.startswith("GBM_"):
        return GBM(name.split("_", 1)[1], cfg.gbm_params(), seed)
    raise ValueError(name)


def fit_predict(name, cfg, X_tr, y_tr, X_te, seed=None):
    m = make_model(name, cfg, seed)
    m.fit(X_tr, y_tr)
    return m, np.clip(m.predict(X_te), 0, None)


# --------------------------------------------------------------------------------------------------
# Métricas e bootstrap
# --------------------------------------------------------------------------------------------------
def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 2 * np.mean((y - y.mean()) * (p - p.mean())) / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def metrics(y, p) -> Dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"R2": r2(y, p), "rho": float(spearmanr(y, p).statistic), "CCC": float(ccc(y, p)),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "MAE": float(np.mean(np.abs(y - p))),
            "vies": float(np.mean(y - p))}


class ClusterBootstrap:
    """Reamostra pixels de 90 m com todos os perfis de cada pixel: ICs que respeitam a dependência."""

    def __init__(self, unit: np.ndarray, n_boot: int, seed: int):
        members = pd.Series(np.arange(len(unit))).groupby(unit).apply(np.asarray).tolist()
        rng = np.random.default_rng(seed)
        self._idx = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
                     for _ in range(n_boot)]

    def ci(self, fn, *arrays, q=(2.5, 97.5)):
        vals = np.array([fn(*[a[i] for a in arrays]) for i in self._idx])
        return np.nanpercentile(vals, q)


# --------------------------------------------------------------------------------------------------
# Validação cruzada
# --------------------------------------------------------------------------------------------------
def oof_predictions(name, cfg, X, y, splits, seed=None) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
        _, oof[te] = fit_predict(name, cfg, X.iloc[tr], y[tr], X.iloc[te], seed)
    return oof


def repeated_predictions(name, cfg, X, y, splits) -> List[np.ndarray]:
    return [fit_predict(name, cfg, X.iloc[tr], y[tr], X.iloc[te], seed=cfg.seed + r)[1]
            for r, (tr, te) in enumerate(splits)]


def summarize_oof(y, oof, boot: ClusterBootstrap) -> Dict[str, float]:
    res = metrics(y, oof)
    for k, fn in [("R2", r2), ("rho", lambda a, b: spearmanr(a, b).statistic), ("MAE", lambda a, b: np.mean(np.abs(a - b)))]:
        res[f"{k}_inf"], res[f"{k}_sup"] = boot.ci(fn, y, oof)
    return res


def summarize_repeated(y, preds, splits) -> Dict[str, float]:
    per = pd.DataFrame([metrics(y[te], p) for (_, te), p in zip(splits, preds)])
    res = per.mean().to_dict()
    for k in ("R2", "rho", "MAE"):
        res[f"{k}_inf"], res[f"{k}_sup"] = np.percentile(per[k], [2.5, 97.5])
    return res


def delta_oof(y, a, b, boot):
    """R²(b) − R²(a) com IC por bootstrap pareado de pixels."""
    lo, hi = boot.ci(lambda yy, aa, bb: r2(yy, bb) - r2(yy, aa), y, a, b)
    return r2(y, b) - r2(y, a), lo, hi


def delta_repeated(y, a, b, splits):
    d = np.array([r2(y[te], pb) - r2(y[te], pa) for (_, te), pa, pb in zip(splits, a, b)])
    return d.mean(), *np.percentile(d, [2.5, 97.5])


def diff_in_diff_oof(y, gam_a, gam_b, rf_a, rf_b, boot):
    """[R²(RF b) − R²(RF a)] − [R²(GAM b) − R²(GAM a)]: quanto do ganho do relevo só aparece com interações."""
    f = lambda yy, ga, gb, ra, rb: (r2(yy, rb) - r2(yy, ra)) - (r2(yy, gb) - r2(yy, ga))
    lo, hi = boot.ci(f, y, gam_a, gam_b, rf_a, rf_b)
    return f(y, gam_a, gam_b, rf_a, rf_b), lo, hi
