"""Configuração única do pipeline (Etapa 1 da tese).

Tudo o que muda entre execuções fica aqui: caminhos, nomes de campos, regra do alvo, desenhos de validação,
hiperparâmetros e os dicionários de covariáveis (fator SCORPAN e escala do relevo).

A escala de cada atributo de relevo segue o cabeçalho de gee/01_environmental_covariates.js. O texto da
qualificação (Tabela 1) deve usar exatamente esta classificação.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# --------------------------------------------------------------------------------------------------
# Covariáveis: fator SCORPAN e escala do relevo
# --------------------------------------------------------------------------------------------------
SOIL = ["bdod", "cec", "cfvo", "phh2o", "clay_fraction", "sand_fraction", "silt_fraction",
        "stoniness_50", "stoniness_90", "wcsat"]
PARENT = ["iron_oxide", "ferrous_iron", "clay_minerals", "ndvi_min"]
CLIMATE = ["tmean", "temp_range", "precipitation", "precip_seasonality"]
VEGETATION = ["ndvi", "evi", "ndmi", "gcvi", "gli", "nbr", "brightness", "cosri"]
LULC = "lulc"  # categórica (MapBiomas): vira indicadoras
TERRAIN_LOCAL = ["slope", "aspect_sin", "aspect_cos", "eastness", "northness", "convergence", "roughness",
                 "vrm", "tpi", "pcurv", "tcurv"]                                   # janela 3 x 3 (~270 m)
TERRAIN_HILLSLOPE = ["curv_long", "curv_cross", "curv_min", "curv_max", "cti", "spi", "midSlope",
                     "valleydepth", "hand", "tpi_1000m", "sd_1000m"]               # 15 x 15, fluxo, ~1 km
TERRAIN_REGIONAL = ["elevation", "dev_magnitude", "dev_scale", "rough_magnitude", "rough_scale",
                    "tpi_5000m", "sd_5000m", "tpi_15000m", "sd_15000m", "log_drainage_area"]  # > 1,5 km
POSITION = [f"OGC_{a}" for a in (0, 30, 60, 90, 120, 150)]

GROUP_OF: Dict[str, str] = {}
for _cols, _g in [(SOIL, "Solo"), (PARENT, "Material de origem"), (CLIMATE, "Clima"),
                  (VEGETATION, "Vegetação"), (TERRAIN_LOCAL, "Relevo local"),
                  (TERRAIN_HILLSLOPE, "Relevo de vertente"), (TERRAIN_REGIONAL, "Relevo regional"),
                  (POSITION, "Posição")]:
    for _c in _cols:
        GROUP_OF[_c] = _g

GROUP_ORDER = ["Clima", "Solo", "Material de origem", "Vegetação", "Uso da terra",
               "Relevo local", "Relevo de vertente", "Relevo regional", "Posição"]

LABELS = {
    "bdod": "Densidade do solo", "cec": "CTC", "cfvo": "Fragmentos grossos", "phh2o": "pH em água",
    "clay_fraction": "Argila", "sand_fraction": "Areia", "silt_fraction": "Silte",
    "stoniness_50": "Pedregosidade (50%)", "stoniness_90": "Pedregosidade (90%)", "wcsat": "Água na saturação",
    "iron_oxide": "Óxidos de Fe³⁺", "ferrous_iron": "Fe²⁺", "clay_minerals": "Argilominerais",
    "ndvi_min": "NDVI mínimo", "tmean": "Temperatura média anual", "temp_range": "Amplitude térmica anual",
    "precipitation": "Precipitação anual", "precip_seasonality": "Sazonalidade da precipitação",
    "ndvi": "NDVI", "evi": "EVI", "ndmi": "NDMI", "gcvi": "GCVI", "gli": "GLI", "nbr": "NBR",
    "brightness": "Brilho", "cosri": "COSRI",
    "slope": "Declividade", "aspect_sin": "Orientação (seno)", "aspect_cos": "Orientação (cosseno)",
    "eastness": "Eastness", "northness": "Northness", "convergence": "Convergência", "roughness": "Rugosidade",
    "vrm": "VRM", "tpi": "TPI (3 × 3)", "pcurv": "Curvatura de perfil", "tcurv": "Curvatura tangencial",
    "curv_long": "Curvatura longitudinal", "curv_cross": "Curvatura transversal", "curv_min": "Curvatura mínima",
    "curv_max": "Curvatura máxima", "cti": "Índice topográfico de umidade", "spi": "Índice de potência de fluxo",
    "midSlope": "Posição de meia encosta", "valleydepth": "Profundidade do vale", "hand": "HAND",
    "tpi_1000m": "TPI 1 km", "sd_1000m": "DP da elevação 1 km",
    "elevation": "Elevação", "dev_magnitude": "Magnitude do desvio de elevação",
    "dev_scale": "Escala do desvio de elevação", "rough_magnitude": "Magnitude da rugosidade",
    "rough_scale": "Escala da rugosidade", "tpi_5000m": "TPI 5 km", "sd_5000m": "DP da elevação 5 km",
    "tpi_15000m": "TPI 15 km", "sd_15000m": "DP da elevação 15 km", "log_drainage_area": "Área de drenagem (log)",
}
for _a in (0, 30, 60, 90, 120, 150):
    LABELS[f"OGC_{_a}"] = f"Coordenada oblíqua {_a}°"


def group_of(col: str) -> str:
    if col.startswith(f"{LULC}__"):
        return "Uso da terra"
    return GROUP_OF.get(col, "Outros")


def label_of(col: str) -> str:
    if col.startswith(f"{LULC}__"):
        return f"Uso da terra: classe {col.split('__', 1)[1]}"
    return LABELS.get(col, col)


# --------------------------------------------------------------------------------------------------
# Unidades Básicas de Relevo (Soares Neto et al.) e formas de terreno
# --------------------------------------------------------------------------------------------------
UBR_LABELS = {1: "Altos leques aluviais", 2: "Baixos leques aluviais", 3: "Colinas", 4: "Depressões",
              5: "Depressões dissecadas", 6: "Escarpas", 7: "Médios leques aluviais", 8: "Morros",
              9: "Planaltos rebaixados", 10: "Planaltos", 11: "Planaltos rebaixados", 12: "Planícies",
              13: "Platôs", 14: "Platôs dissecados", 15: "Serras", 16: "Terraços fluviais"}
UBR_GROUPS = {"Serras": "Serras", "Escarpas": "Serras",
              "Morros": "Morros e colinas", "Colinas": "Morros e colinas",
              "Depressões dissecadas": "Depressões", "Depressões": "Depressões",
              "Planaltos": "Planaltos", "Planaltos rebaixados": "Planaltos", "Platôs": "Planaltos",
              "Platôs dissecados": "Planaltos",
              "Planícies": "Planícies e terraços", "Terraços fluviais": "Planícies e terraços",
              "Altos leques aluviais": "Planícies e terraços", "Médios leques aluviais": "Planícies e terraços",
              "Baixos leques aluviais": "Planícies e terraços"}
LANDFORM_LABELS = {1: "Cx-Cx", 2: "Cx-Rt", 3: "Cc-Cx", 4: "Cc-Rt", 5: "Cc-Cc", 6: "Pl"}
LANDFORM_GROUPS = {"Cx-Cx": "Dispersora", "Cx-Rt": "Dispersora", "Cc-Cx": "Transição",
                   "Cc-Rt": "Acumuladora", "Cc-Cc": "Acumuladora", "Pl": "Acumuladora"}


# --------------------------------------------------------------------------------------------------
# Hiperparâmetros: fixados a priori (não ajustados nas dobras de avaliação, o que tornaria o R² otimista)
# --------------------------------------------------------------------------------------------------
HYPERPARAMS = {
    "MLR": {},
    "CART": {"max_depth": 8, "min_samples_leaf": 10},
    "RF": {"n_estimators": 500, "min_samples_leaf": 5, "max_features": 0.33},
    "XGB": {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8,
            "colsample_bytree": 0.8, "min_child_weight": 5, "objective": "reg:tweedie",
            "tweedie_variance_power": 1.5},
    "SVM": {"C": 3.0, "epsilon": 0.1, "gamma": "scale"},
    "Cubist": {"n_committees": 5, "neighbors": None},
}
MODEL_ORDER = ["MLR", "CART", "RF", "XGB", "SVM", "Cubist"]


@dataclass
class Config:
    # Caminhos. No Colab: DATA_DIR = pasta do Drive com os CSVs do Earth Engine.
    data_dir: Path = Path(os.environ.get("SC_DATA_DIR", "/content/drive/MyDrive/UNB_DOUTORADO"))
    training_csv: str = "trainings_v025.csv"
    grid_glob: str = "grade_predicao_v02*.csv"   # script 03 (uma ou mais partes); usado no kNNDM e nos mapas
    run_name: str = "etapa1_v025"

    # Campos da matriz (script 02).
    target: str = "estoque"            # g m-2, estoque ACUMULADO de 0 até 'profundidade'
    depth: str = "profundidade"        # profundidade inferior (cm) do estoque acumulado
    year: str = "ano"
    sample: str = "dataset_id"         # unidade da amostra: o PERFIL (perfis distintos podem ter a mesma coordenada)
    loc: str = "coord_key"
    pixel: str = "pixel_key"
    dataset: str = "dataset_id"
    lon_candidates: tuple = ("longitude", "lon")
    lat_candidates: tuple = ("latitude", "lat")
    landform: str = "lf_comp"
    ubr: str = "ubr_cod"

    # Alvo 0–30 cm. "harmonizado": observados + extrapolação por lei de potência S30 = Sd (30/d)^b para perfis
    # sem 30 cm (ver alvo.py); nenhum perfil é excluído, cada extrapolado leva o erro esperado da sua classe de
    # profundidade. "observado": só perfis com 30 cm (análise de sensibilidade, não a principal).
    # min_depth_harmonize > 0 exclui perfis mais rasos que esse valor (sensibilidade).
    target_rule: str = "harmonizado"
    target_depth: float = 30.0
    min_depth_harmonize: float = 0.0

    # Precisão das coordenadas originais (casas decimais). <= coarse_decimals: posição incerta em ~1 km ou mais.
    coarse_decimals: int = 2

    # Covariáveis.
    lulc_min_count: int = 15
    drop_features: List[str] = field(default_factory=list)

    # Validação.
    crs_metric: str = "EPSG:31982"
    k_folds: int = 10
    n_random_reps: int = 20
    random_test_size: float = 0.30
    n_pred_points_knndm: int = 5000
    n_boot: int = 2000
    seed: int = 42

    # Modelos e análises.
    models: List[str] = field(default_factory=lambda: list(MODEL_ORDER))
    ref_model: str = "RF"              # modelo dos testes da Etapa 1
    n_perm_repeats: int = 10
    injection_deltas: tuple = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)  # efeito local injetado, em DP do alvo
    n_boot_compartment: int = 30       # reamostragens para a estabilidade do sinal dentro de cada compartimento
    min_n_compartment: int = 60

    quick: bool = os.environ.get("SC_QUICK", "0") == "1"   # teste rápido do código (resultados não valem)

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        if self.quick:
            self.n_random_reps, self.n_boot, self.n_perm_repeats = 4, 200, 2
            self.n_boot_compartment = 5
            self.injection_deltas = (0.0, 0.1, 0.3)

    @property
    def out(self) -> Path:
        p = self.data_dir / f"outputs_{self.run_name}{'_QUICK' if self.quick else ''}"
        for d in ("", "tabelas", "figuras", "dados", "modelos"):
            (p / d).mkdir(parents=True, exist_ok=True)
        return p

    def hyperparams(self, name: str) -> dict:
        p = dict(HYPERPARAMS[name])
        if self.quick and "n_estimators" in p:
            p["n_estimators"] = 100
        return p
