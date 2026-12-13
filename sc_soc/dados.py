"""Leitura da matriz de treinamento, alvo 0–30 cm, contextos, precisão das coordenadas e matriz de covariáveis."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config as C
from .alvo import build_target


@dataclass
class Dataset:
    df: pd.DataFrame          # uma linha por perfil (amostra), com alvo, contextos e covariáveis
    features: List[str]       # covariáveis preditoras (já com as indicadoras de uso da terra)
    groups: Dict[str, List[str]]
    xy: np.ndarray            # coordenadas métricas (m)
    unit: np.ndarray          # índice do pixel de 90 m de cada amostra (unidade das dobras)
    unit_xy: np.ndarray       # coordenadas médias de cada pixel
    lulc_classes: List[str]
    target_report: dict

    @property
    def X(self) -> pd.DataFrame:
        return self.df[self.features]

    @property
    def y(self) -> np.ndarray:
        return self.df["y"].to_numpy(float)


def _decimals(v: float) -> int:
    s = f"{abs(v):.5f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def _pick(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    raise KeyError(f"nenhum dos campos {candidates} na matriz")


def project_xy(lon, lat, crs: str) -> np.ndarray:
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = t.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.column_stack([x, y])


TEXT_FIELDS = ("coord_key", "pixel_key", "dataset_id")


def clean_numeric(df: pd.DataFrame, keep_text=TEXT_FIELDS) -> pd.DataFrame:
    """O Earth Engine exporta ±infinito como texto (" -Infinity") em algumas curvaturas (áreas planas do asset
    Brasil_Cur_15x15_SC); a coluna vira texto e sairia das preditoras. Converte tudo para número e ±inf em ausente."""
    for c in df.columns:
        if c in keep_text:
            continue
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            conv = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
            if conv.notna().mean() > 0.9:
                df[c] = conv
    num = df.select_dtypes("number").columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


def load_raw(cfg) -> pd.DataFrame:
    raw = pd.read_csv(cfg.data_dir / cfg.training_csv, low_memory=False)
    raw = raw.drop(columns=[c for c in ("profundida", "system:index", ".geo") if c in raw.columns])
    return clean_numeric(raw)


def prepare(cfg, raw: pd.DataFrame | None = None) -> Dataset:
    raw = load_raw(cfg) if raw is None else raw
    lon, lat = _pick(raw.columns, cfg.lon_candidates), _pick(raw.columns, cfg.lat_candidates)
    k = [cfg.sample]

    tgt, rep = build_target(raw, cfg)

    # Covariáveis e metadados por perfil. As covariáveis (estáticas e do ano de coleta) são as mesmas em todas as
    # profundidades do perfil; a média só reúne as linhas de profundidade.
    num_cols = [c for c in raw.select_dtypes("number").columns if c not in (cfg.target, cfg.depth)]
    agg = {c: "mean" for c in num_cols}
    for c in (cfg.pixel, cfg.loc):
        agg[c] = "first"
    agg[cfg.landform] = "first"
    agg[cfg.ubr] = "first"
    agg["lulc"] = lambda s: s.mode().iloc[0] if s.notna().any() else np.nan
    cov = raw.groupby(k, as_index=False).agg(agg)
    df = tgt.merge(cov, on=k, how="left")
    df["y"] = df["estoque_030"].astype(float)
    df["fonte_dados"] = df[cfg.sample].astype(str).str.split("-").str[0]

    # Precisão das coordenadas originais (casas decimais da menos precisa entre lon e lat).
    df["coord_decimais"] = [min(_decimals(a), _decimals(b)) for a, b in zip(df[lon], df[lat])]
    df["precisao_coord"] = np.where(df["coord_decimais"] <= cfg.coarse_decimals,
                                    "grossa (≤ 0,01°, ~1 km ou mais)", "fina (≥ 0,001°)")

    # Contextos geomorfológicos (não são preditores).
    ubr = pd.to_numeric(df[cfg.ubr], errors="coerce").round().map(C.UBR_LABELS)
    df["ubr_nome"] = ubr.fillna("sem classe")
    df["compartimento"] = ubr.map(C.UBR_GROUPS).fillna("sem classe")
    lf = pd.to_numeric(df[cfg.landform], errors="coerce").round().map(C.LANDFORM_LABELS)
    df["forma"] = lf.fillna("sem classe")
    df["forma_grupo"] = lf.map(C.LANDFORM_GROUPS).fillna("sem classe")

    # Uso da terra: indicadoras; classes raras viram "outros".
    cls = df["lulc"].round().astype("Int64").astype(str)
    freq = cls.value_counts()
    cls = cls.where(cls.map(freq) >= cfg.lulc_min_count, "outros")
    lulc_classes = sorted(cls.unique())
    dummies = pd.get_dummies(cls, prefix="lulc", prefix_sep="__").astype(float)
    df = pd.concat([df, dummies], axis=1)

    base_cols = [c for c in C.GROUP_OF if c in df.columns and c not in cfg.drop_features]
    missing = [c for c in C.GROUP_OF if c not in df.columns]
    if missing:
        print("Covariáveis do dicionário ausentes na matriz:", missing)
    features = base_cols + dummies.columns.tolist()
    groups: Dict[str, List[str]] = {}
    for f in features:
        groups.setdefault(C.group_of(f), []).append(f)

    xy = project_xy(df[lon], df[lat], cfg.crs_metric)
    df["x_m"], df["y_m"] = xy[:, 0], xy[:, 1]
    _, unit = np.unique(df[cfg.pixel].astype(str), return_inverse=True)
    unit_xy = pd.DataFrame(xy).groupby(unit).mean().to_numpy()
    return Dataset(df=df, features=features, groups=groups, xy=xy, unit=unit, unit_xy=unit_xy,
                   lulc_classes=lulc_classes, target_report=rep)


def qc_tables(ds: Dataset, cfg) -> Dict[str, pd.DataFrame]:
    df = ds.df
    t = {}
    # Variância do estoque entre perfis do mesmo pixel de 90 m: nenhuma covariável de 90 m a explica. Por fonte de
    # dados, porque é dominada por levantamentos densos (ex.: ctb0052, perfis a ~50 m), e com a distância entre perfis.
    d = df.assign(_u=ds.unit)
    d = d[d.groupby("_u")["y"].transform("size") > 1]
    vt = df["y"].var(ddof=1)
    rows = []
    for fonte, g in [("todas", d)] + list(d.groupby("fonte_dados")):
        gg = g.groupby("_u")
        g = g[gg["y"].transform("size") > 1]
        if g.empty:
            continue
        gg = g.groupby("_u")
        w = (g["y"] - gg["y"].transform("mean")).pow(2).sum()
        dof = (gg.size() - 1).sum()
        dist = gg.apply(lambda x: np.hypot(np.ptp(x["x_m"]), np.ptp(x["y_m"])), include_groups=False).median()
        rows.append({"fonte": fonte, "pixels": gg.ngroups, "perfis": len(g), "dist_mediana_entre_perfis_m": dist,
                     "fracao_var_dentro_pixel": (w / dof) / vt})
    t["qc_variancia_no_pixel"] = pd.DataFrame(rows)
    t["qc_resumo"] = pd.DataFrame([{
        "perfis": len(df), "coordenadas_distintas": df[cfg.loc].nunique(), "pixels_90m": len(ds.unit_xy),
        "observados_30cm": int((df["fonte_alvo"] == "observado").sum()),
        "harmonizados": int((df["fonte_alvo"] == "harmonizado").sum()),
        "coord_grossa": int(df["precisao_coord"].str.startswith("grossa").sum()),
        "covariaveis": len(ds.features), "b_lei_potencia": ds.target_report["b"]}])
    t["qc_alvo"] = df["y"].describe(percentiles=[.05, .25, .5, .75, .95]).to_frame("estoque_030_gm2").T.round(0)
    t["qc_precisao_por_fonte"] = pd.crosstab(df["fonte_dados"], df["precisao_coord"], margins=True)
    t["qc_compartimento_forma"] = pd.crosstab(df["forma"], df["compartimento"], margins=True)
    t["qc_covariaveis_por_grupo"] = pd.Series({g: len(v) for g, v in ds.groups.items()}).rename("n").to_frame()
    t["qc_ausentes"] = df[ds.features].isna().sum().loc[lambda s: s > 0].rename("n_ausentes").to_frame()
    return t
