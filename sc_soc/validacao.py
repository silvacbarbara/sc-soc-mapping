"""Desenhos de validação: kNNDM (transferência), partições aleatórias 70/30 por pixel (interpolação) e
contexto regional de fora (transferência entre contextos, Capítulo 3). Todas as dobras usam o pixel de 90 m como unidade:
amostras do mesmo pixel nunca ficam em treino e teste ao mesmo tempo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

Split = Tuple[np.ndarray, np.ndarray]


@dataclass
class Designs:
    knndm_folds: np.ndarray            # dobra de cada amostra
    random_splits: List[Split]         # partições 70/30
    compartment_folds: np.ndarray      # tercil de contexto regional de cada amostra
    distances: dict                    # distribuições de distância ao vizinho de treino (m)
    knndm_trace: pd.DataFrame
    knndm_q: int

    def knndm_splits(self) -> List[Split]:
        f = self.knndm_folds
        return [(np.where(f != k)[0], np.where(f == k)[0]) for k in np.unique(f)]

    def compartment_splits(self, min_test: int = 1) -> List[Split]:
        f = self.compartment_folds
        return [(np.where(f != k)[0], np.where(f == k)[0]) for k in np.unique(f) if (f == k).sum() >= min_test]


def nn_dist_cv(xy: np.ndarray, folds: np.ndarray) -> np.ndarray:
    d = np.empty(len(xy))
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        d[te] = NearestNeighbors(n_neighbors=1).fit(xy[tr]).kneighbors(xy[te])[0][:, 0]
    return d


def _clusters_to_folds(clusters, k, rng):
    ids, sizes = np.unique(clusters, return_counts=True)
    order = rng.permutation(len(ids))
    order = order[np.argsort(-sizes[order], kind="stable")]
    load, fold_of = np.zeros(k), {}
    for j in order:
        f = int(np.argmin(load + rng.random(k) * 1e-9))
        fold_of[ids[j]] = f
        load[f] += sizes[j]
    return np.array([fold_of[c] for c in clusters])


def knndm(unit_xy: np.ndarray, pred_xy: np.ndarray, k: int, seed: int, n_candidates: int = 25):
    """kNNDM (Linnenbrink et al., 2024): entre agrupamentos K-means com q grupos (q de k até n), escolhe o que
    minimiza a distância de Wasserstein entre as distâncias de CV e as distâncias predição → amostra.
    Implementação própria; conferir com CAST::knndm antes da submissão."""
    rng = np.random.default_rng(seed)
    n = len(unit_xy)
    g_ij = NearestNeighbors(n_neighbors=1).fit(unit_xy).kneighbors(pred_xy)[0][:, 0]
    rows, best = [], None
    for q in np.unique(np.round(np.geomspace(k, n, n_candidates)).astype(int)):
        clusters = rng.permutation(n) if q >= n else KMeans(n_clusters=int(q), n_init=3, random_state=seed).fit_predict(unit_xy)
        folds = _clusters_to_folds(clusters, k, rng)
        g_j = nn_dist_cv(unit_xy, folds)
        w = wasserstein_distance(g_j, g_ij)
        rows.append({"q": int(q), "W_m": w})
        if best is None or w < best[0]:
            best = (w, int(q), folds, g_j)
    return best[2], g_ij, best[3], pd.DataFrame(rows), best[1]


def prediction_points(cfg, unit_xy: np.ndarray, grid: Optional[pd.DataFrame]):
    from .dados import project_xy
    if grid is not None:
        s = grid.sample(n=min(cfg.n_pred_points_knndm, len(grid)), random_state=cfg.seed)
        lon = "lon" if "lon" in s else "longitude"
        lat = "lat" if "lat" in s else "latitude"
        return project_xy(s[lon], s[lat], cfg.crs_metric), "grade de predição"
    from matplotlib.path import Path as MplPath
    from scipy.spatial import ConvexHull
    hull = ConvexHull(unit_xy)
    poly = MplPath(unit_xy[hull.vertices])
    rng = np.random.default_rng(cfg.seed)
    lo, hi = unit_xy.min(0), unit_xy.max(0)
    cand = rng.uniform(lo, hi, size=(cfg.n_pred_points_knndm * 3, 2))
    return cand[poly.contains_points(cand)][: cfg.n_pred_points_knndm], "polígono convexo das amostras (sem grade)"


def build_designs(ds, cfg, grid: Optional[pd.DataFrame] = None) -> Designs:
    pred_xy, source = prediction_points(cfg, ds.unit_xy, grid)
    print(f"Pontos de predição para o kNNDM: {len(pred_xy)} ({source})")
    unit_folds, g_ij, g_knndm, trace, q = knndm(ds.unit_xy, pred_xy, cfg.k_folds, cfg.seed)
    knndm_folds = unit_folds[ds.unit]

    gss = GroupShuffleSplit(n_splits=cfg.n_random_reps, test_size=cfg.random_test_size, random_state=cfg.seed)
    random_splits = list(gss.split(np.zeros(len(ds.df)), groups=ds.unit))

    comp_codes = pd.factorize(ds.df["contexto"].fillna("sem contexto"))[0]
    unit_comp = pd.Series(comp_codes).groupby(ds.unit).first().to_numpy()
    rng = np.random.default_rng(cfg.seed)
    g_random = nn_dist_cv(ds.unit_xy, rng.integers(0, cfg.k_folds, len(ds.unit_xy)))
    g_comp = nn_dist_cv(ds.unit_xy, unit_comp)
    distances = {"Predição → amostras (uso do mapa)": g_ij, "Partição aleatória": g_random,
                 "kNNDM": g_knndm, "Contexto de fora": g_comp}
    return Designs(knndm_folds=knndm_folds, random_splits=random_splits, compartment_folds=comp_codes,
                   distances=distances, knndm_trace=trace, knndm_q=q)


def distance_table(designs: Designs) -> pd.DataFrame:
    ref = designs.distances["Predição → amostras (uso do mapa)"]
    return pd.DataFrame([{"distribuicao": k, "mediana_km": np.median(v) / 1000, "p90_km": np.quantile(v, .9) / 1000,
                          "W_vs_predicao_km": wasserstein_distance(v, ref) / 1000}
                         for k, v in designs.distances.items()])
