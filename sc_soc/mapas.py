"""Bloco 8. Mapas de contexto: estoque de COS predito, área de aplicabilidade e contextos regionais.

O modelo do mapa é o de maior R² sob kNNDM na tabela t03 (estrutura e conjunto de covariáveis), ajustado com todos os
perfis. A área de aplicabilidade segue Meyer e Pebesma (2021): índice de dissimilaridade (DI) no espaço das covariáveis
padronizadas e ponderadas pela importância por permutação do modelo; o limiar vem dos DI das dobras kNNDM.
A grade é a do script 03 (pontos a cada 1 km); a vegetação e o uso da terra são os de MAP_YEAR (script 01).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.inspection import permutation_importance
from sklearn.neighbors import NearestNeighbors

from . import config as C
from .dados import assign_context, landform_columns, load_grid, project_xy
from .etapa1 import SETS
from .modelos import make_model


def grid_features(grid: pd.DataFrame, ds, cols) -> pd.DataFrame:
    g = landform_columns(grid.copy())
    cls = g[C.LULC].round().astype("Int64").astype(str)
    cls = cls.where(cls.isin(ds.lulc_classes), "outros")
    for c in [c for c in cols if c.startswith("lulc__")]:
        g[c] = (cls == c.split("__", 1)[1]).astype(float)
    for c in cols:
        if c not in g:
            g[c] = np.nan
    g[cols] = g[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    return g


class AOA:
    def __init__(self, X: pd.DataFrame, weights: pd.Series, folds: np.ndarray):
        self.cols = list(X.columns)
        self.med = X.median()
        Xf = X.fillna(self.med)
        self.mu, self.sd = Xf.mean(), Xf.std(ddof=0).replace(0, 1)
        w = weights.reindex(self.cols).fillna(0).clip(lower=0)
        self.w = (w / w.sum()).to_numpy() if w.sum() > 0 else np.ones(len(self.cols)) / len(self.cols)
        T = self._scale(Xf)
        self.dbar = pdist(T).mean()
        di = np.empty(len(T))
        for f in np.unique(folds):
            te, tr = folds == f, folds != f
            di[te] = NearestNeighbors(n_neighbors=1).fit(T[tr]).kneighbors(T[te])[0][:, 0] / self.dbar
        q1, q3 = np.percentile(di, [25, 75])
        self.threshold = float(di[di <= q3 + 1.5 * (q3 - q1)].max())
        self.nn = NearestNeighbors(n_neighbors=1).fit(T)

    def _scale(self, X):
        return ((X[self.cols].fillna(self.med) - self.mu) / self.sd).to_numpy() * self.w

    def di(self, X):
        return self.nn.kneighbors(self._scale(X))[0][:, 0] / self.dbar


def best_model(cfg):
    perf = pd.read_csv(cfg.out / "tabelas" / "t03_H11_desempenho.csv")
    r = perf.sort_values("R2_kNNDM", ascending=False).iloc[0]
    return r["modelo"], r["conjunto"], r


def build_maps(ds, designs, cfg, model_name=None, set_name=None):
    grid = load_grid(cfg)
    if grid is None:
        raise FileNotFoundError(f"Grade não encontrada: {cfg.data_dir / cfg.grid_glob}")
    if model_name is None or set_name is None:
        model_name, set_name, row = best_model(cfg)
        print(f"Modelo do mapa: {C.MODEL_LABEL[model_name]}, {set_name} (R² kNNDM {row['R2_kNNDM']:.3f})")
    cols = ds.cols(*SETS[set_name])
    X, y = ds.df[cols], ds.y
    model = make_model(model_name, cfg).fit(X, y)
    g = grid_features(grid, ds, cols)
    lon = "lon" if "lon" in g else "longitude"
    lat = "lat" if "lat" in g else "latitude"
    out = g[[lon, lat]].rename(columns={lon: "lon", lat: "lat"})
    out["estoque_030_gm2"] = np.clip(model.predict(g[cols]), 0, None)
    out["estoque_030_Mg_ha"] = out["estoque_030_gm2"] / 100
    pi = permutation_importance(model, X, y, n_repeats=3 if cfg.quick else 10, random_state=cfg.seed, n_jobs=-1)
    aoa = AOA(X, pd.Series(pi.importances_mean, index=cols), designs.knndm_folds)
    out["DI"] = aoa.di(g[cols])
    out["dentro_AOA"] = (out["DI"] <= aoa.threshold).astype(int)
    out["contexto"] = assign_context(g[C.CONTEXT_VAR], ds.context_breaks).to_numpy()
    xy = project_xy(out["lon"], out["lat"], cfg.crs_metric)
    out["x_m"], out["y_m"] = xy[:, 0], xy[:, 1]
    resumo = pd.DataFrame([{
        "modelo": model_name, "conjunto": set_name, "pontos_grade": len(out),
        "estoque_medio_gm2": out["estoque_030_gm2"].mean(), "estoque_p05_gm2": out["estoque_030_gm2"].quantile(.05),
        "estoque_p95_gm2": out["estoque_030_gm2"].quantile(.95), "limiar_DI": aoa.threshold,
        "fracao_dentro_AOA": out["dentro_AOA"].mean(),
        **{f"fracao_{c}": (out["contexto"] == c).mean() for c in C.CONTEXT_LABELS}}])
    por_ctx = (out.groupby("contexto")
               .agg(pontos=("estoque_030_gm2", "size"), estoque_medio_gm2=("estoque_030_gm2", "mean"),
                    fracao_dentro_AOA=("dentro_AOA", "mean")).reindex(C.CONTEXT_LABELS).reset_index())
    return out, resumo, por_ctx


def write_geotiffs(out: pd.DataFrame, cfg, spacing: float = 1000.0):
    """Rasteriza a grade de pontos (espaçamento regular em metros) em GeoTIFFs no CRS métrico. Requer rasterio."""
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError:
        print("rasterio não instalado: GeoTIFFs não gerados (o CSV da grade foi salvo).")
        return []
    x0, y1 = out["x_m"].min() - spacing / 2, out["y_m"].max() + spacing / 2
    col = np.round((out["x_m"] - out["x_m"].min()) / spacing).astype(int).to_numpy()
    row = np.round((out["y_m"].max() - out["y_m"]) / spacing).astype(int).to_numpy()
    shape = (row.max() + 1, col.max() + 1)
    files = []
    codes = {c: i + 1 for i, c in enumerate(C.CONTEXT_LABELS)}
    layers = {"estoque_cos_030_gm2": out["estoque_030_gm2"].to_numpy(float),
              "indice_dissimilaridade": out["DI"].to_numpy(float),
              "dentro_aoa": out["dentro_AOA"].to_numpy(float),
              "contexto_regional": out["contexto"].map(codes).astype(float).to_numpy()}
    for name, v in layers.items():
        a = np.full(shape, np.nan, dtype="float32")
        a[row, col] = v
        path = cfg.out / "mapas" / f"{name}.tif"
        path.parent.mkdir(exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="float32",
                           crs=cfg.crs_metric, transform=from_origin(x0, y1, spacing, spacing), nodata=np.nan,
                           compress="deflate") as dst:
            dst.write(a, 1)
        files.append(path.name)
    print("GeoTIFFs salvos em mapas/:", ", ".join(files))
    return files
