"""Leitura da matriz, alvo 0 a 30 cm por perfil, níveis de representação do relevo e contexto regional."""
from __future__ import annotations

import glob
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config as C
from .alvo import build_target

TEXT_FIELDS = ("coord_key", "pixel_key", "dataset_id")


@dataclass
class Dataset:
    df: pd.DataFrame                  # uma linha por perfil
    levels: Dict[str, List[str]]      # colunas de cada nível: Base, Local, Formas, Regional
    xy: np.ndarray
    unit: np.ndarray                  # pixel de 90 m de cada perfil (unidade das dobras e do bootstrap)
    unit_xy: np.ndarray
    context_breaks: List[float]       # limites dos tercis de rough_scale
    context_source: str
    target_report: dict
    lulc_classes: List[str] = field(default_factory=list)

    @property
    def y(self) -> np.ndarray:
        return self.df["y"].to_numpy(float)

    def cols(self, *levels: str) -> List[str]:
        return [c for lv in levels for c in self.levels[lv]]


def clean_numeric(df: pd.DataFrame, keep_text=TEXT_FIELDS) -> pd.DataFrame:
    """Converte colunas exportadas como texto (ex.: " -Infinity") em número e trata ±inf como ausente."""
    for c in df.columns:
        if c in keep_text:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            conv = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
            if conv.notna().mean() > 0.9:
                df[c] = conv
    num = df.select_dtypes("number").columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


def _pick(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    raise KeyError(f"nenhum dos campos {candidates}")


def project_xy(lon, lat, crs: str) -> np.ndarray:
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = t.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.column_stack([x, y])


def _decimals(v: float) -> int:
    s = f"{abs(v):.5f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def load_raw(cfg) -> pd.DataFrame:
    raw = pd.read_csv(cfg.data_dir / cfg.training_csv, low_memory=False)
    raw = raw.drop(columns=[c for c in ("profundida", "system:index", ".geo") if c in raw.columns])
    return clean_numeric(raw)


def load_grid(cfg) -> Optional[pd.DataFrame]:
    parts = sorted(glob.glob(str(cfg.data_dir / cfg.grid_glob)))
    if not parts:
        return None
    g = clean_numeric(pd.concat([pd.read_csv(p, low_memory=False) for p in parts], ignore_index=True))
    lon = "lon" if "lon" in g else "longitude"
    lat = "lat" if "lat" in g else "latitude"
    return g.dropna(subset=[lon, lat]).drop_duplicates(subset=[lon, lat]).reset_index(drop=True)


def landform_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Classe (6) e grupo funcional (3) de forma de relevo; indicadoras das 6 classes."""
    cls = pd.to_numeric(df[C.LANDFORM_FIELD], errors="coerce").round().map(C.LANDFORM_CLASSES)
    df["forma"] = cls
    df["forma_grupo"] = cls.map(C.LANDFORM_GROUP)
    df["forma_rank"] = df["forma_grupo"].map(C.GROUP_RANK)
    for k in C.CLASS_ORDER:
        df[f"forma__{k}"] = (cls == k).astype(float)
    return df


def context_breaks(values: np.ndarray) -> List[float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return list(np.quantile(v, [1 / 3, 2 / 3]))


def assign_context(values, breaks) -> pd.Series:
    v = pd.Series(np.asarray(values, float))
    out = pd.cut(v, [-np.inf, breaks[0], breaks[1], np.inf], labels=C.CONTEXT_LABELS)
    return out.astype(object).where(v.notna(), None)


def prepare(cfg, raw: Optional[pd.DataFrame] = None, grid: Optional[pd.DataFrame] = None) -> Dataset:
    raw = load_raw(cfg) if raw is None else raw
    lon, lat = _pick(raw.columns, cfg.lon_candidates), _pick(raw.columns, cfg.lat_candidates)
    tgt, rep = build_target(raw, cfg)

    # Covariáveis por perfil (iguais em todas as profundidades do perfil).
    num = [c for c in raw.select_dtypes("number").columns if c not in (cfg.target, cfg.depth)]
    agg = {c: "mean" for c in num}
    for c in (cfg.pixel, cfg.loc):
        agg[c] = "first"
    agg[C.LANDFORM_FIELD] = "first"
    agg[C.LULC] = lambda s: s.mode().iloc[0] if s.notna().any() else np.nan
    cov = raw.groupby(cfg.sample, as_index=False).agg(agg)
    df = tgt.merge(cov, on=cfg.sample, how="left")
    df["y"] = df["estoque_030"].astype(float)
    df["fonte_dados"] = df[cfg.sample].astype(str).str.split("-").str[0]
    df["coord_decimais"] = [min(_decimals(a), _decimals(b)) for a, b in zip(df[lon], df[lat])]
    df = landform_columns(df)

    # Contexto regional: tercis da escala da rugosidade na paisagem (grade) ou, sem grade, nas amostras.
    if grid is not None and C.CONTEXT_VAR in grid:
        brk, src = context_breaks(grid[C.CONTEXT_VAR]), "grade de predição"
    else:
        brk, src = context_breaks(df[C.CONTEXT_VAR]), "amostras"
    df["contexto"] = assign_context(df[C.CONTEXT_VAR], brk)

    # Uso da terra: indicadoras (classes raras em "outros").
    cls = df[C.LULC].round().astype("Int64").astype(str)
    freq = cls.value_counts()
    cls = cls.where(cls.map(freq) >= cfg.lulc_min_count, "outros")
    lulc_dum = pd.get_dummies(cls, prefix="lulc", prefix_sep="__").astype(float)
    df = pd.concat([df, lulc_dum], axis=1)

    have = lambda cols: [c for c in cols if c in df.columns]
    levels = {
        "Base": have(C.CLIMATE + C.SOIL + C.PARENT + C.VEGETATION) + lulc_dum.columns.tolist(),
        "Local": have(C.LOCAL),
        "Formas": [f"forma__{k}" for k in C.CLASS_ORDER],
        "Regional": have(C.REGIONAL),
    }
    missing = [c for c in C.CLIMATE + C.SOIL + C.PARENT + C.VEGETATION + C.LOCAL + C.REGIONAL if c not in df.columns]
    if missing:
        print("Covariáveis ausentes na matriz:", missing)

    xy = project_xy(df[lon], df[lat], cfg.crs_metric)
    df["x_m"], df["y_m"] = xy[:, 0], xy[:, 1]
    _, unit = np.unique(df[cfg.pixel].astype(str), return_inverse=True)
    unit_xy = pd.DataFrame(xy).groupby(unit).mean().to_numpy()
    return Dataset(df=df, levels=levels, xy=xy, unit=unit, unit_xy=unit_xy, context_breaks=brk,
                   context_source=src, target_report=rep, lulc_classes=sorted(cls.unique()))


def qc_tables(ds: Dataset, cfg) -> Dict[str, pd.DataFrame]:
    df = ds.df
    t = {}
    t["qc_resumo"] = pd.DataFrame([{
        "perfis": len(df), "pixels_90m": len(ds.unit_xy),
        "observados_30cm": int((df["fonte_alvo"] == "observado").sum()),
        "harmonizados": int((df["fonte_alvo"] == "harmonizado").sum()),
        "perfis_sem_forma": int(df["forma"].isna().sum()),
        "perfis_coord_ate_2_casas": int((df["coord_decimais"] <= 2).sum()),
        "b_lei_potencia": ds.target_report["b"],
        "tercis_rough_scale": f"{ds.context_breaks[0]:.3g}; {ds.context_breaks[1]:.3g} ({ds.context_source})",
        **{f"n_cov_{k}": len(v) for k, v in ds.levels.items()}}])
    t["qc_alvo"] = df["y"].describe(percentiles=[.05, .25, .5, .75, .95]).to_frame("estoque_030_gm2").T.round(0)
    t["qc_formas_por_contexto"] = pd.crosstab(df["forma"].fillna("sem forma"), df["contexto"].fillna("sem contexto"),
                                              margins=True)
    t["qc_grupos_por_contexto"] = pd.crosstab(df["forma_grupo"].fillna("sem forma"),
                                              df["contexto"].fillna("sem contexto"), margins=True)
    # Variância do estoque entre perfis do mesmo pixel (parte que nenhuma covariável de 90 m explica).
    d = df.assign(_u=ds.unit)
    d = d[d.groupby("_u")["y"].transform("size") > 1]
    if len(d):
        g = d.groupby("_u")["y"]
        w = (d["y"] - g.transform("mean")).pow(2).sum() / (g.size() - 1).sum()
        t["qc_variancia_no_pixel"] = pd.DataFrame([{
            "pixels_com_mais_de_um_perfil": g.ngroups, "perfis": len(d),
            "fracao_var_dentro_pixel": w / df["y"].var(ddof=1)}])
    return t
