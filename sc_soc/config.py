"""Configuração do pipeline da Etapa 1 (Capítulo 2 da tese).

O relevo (fator r do scorpan) é representado por variáveis geomorfométricas em três níveis:
  * atributos locais ........ Geomorpho90m, janela 3 x 3 (declividade do MERIT DEM pelo mesmo critério)
  * formas de relevo ........ classes de curvatura em janela 15 x 15 (lf_comp), 6 classes e 3 grupos funcionais
  * contexto regional ....... variáveis multiescala do Geomorpho90m e elevação (MERIT DEM)
A escala da rugosidade (rough_scale), em tercis, define o contexto regional nas análises de interação.

Os demais fatores scorpan formam a BASE de todos os modelos. As coordenadas oblíquas não entram: são proxies de
localização que competiriam com o contexto regional. As variáveis de relevo de outras fontes (HAND, profundidade
de vale, meia encosta, área de drenagem, TPI e desvio-padrão multiescala, curvaturas contínuas) não entram.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------------------------------
# Covariáveis
# --------------------------------------------------------------------------------------------------
SOIL = ["bdod", "cec", "cfvo", "phh2o", "clay_fraction", "sand_fraction", "silt_fraction",
        "stoniness_50", "stoniness_90", "wcsat"]
PARENT = ["iron_oxide", "ferrous_iron", "clay_minerals", "ndvi_min"]
CLIMATE = ["tmean", "temp_range", "precipitation", "precip_seasonality"]
VEGETATION = ["ndvi", "evi", "ndmi", "gcvi", "gli", "nbr", "brightness", "cosri"]
LULC = "lulc"

LOCAL = ["slope", "aspect_sin", "aspect_cos", "eastness", "northness", "convergence", "roughness", "vrm", "tpi",
         "pcurv", "tcurv", "cti", "spi"]
REGIONAL = ["elevation", "dev_magnitude", "dev_scale", "rough_magnitude", "rough_scale"]
CONTEXT_VAR = "rough_scale"

LANDFORM_FIELD = "lf_comp"
LANDFORM_CLASSES = {1: "Cx-Cx", 2: "Cx-Rt", 3: "Cc-Cx", 4: "Cc-Rt", 5: "Cc-Cc", 6: "Pl"}
LANDFORM_GROUP = {"Cx-Cx": "Dispersora", "Cx-Rt": "Dispersora", "Cc-Cx": "Transição",
                  "Cc-Rt": "Acumuladora", "Cc-Cc": "Acumuladora", "Pl": "Acumuladora"}
GROUP_ORDER = ["Dispersora", "Transição", "Acumuladora"]          # ordem pedogeomorfológica esperada (H1.2)
GROUP_RANK = {g: i + 1 for i, g in enumerate(GROUP_ORDER)}
CLASS_ORDER = ["Cx-Cx", "Cx-Rt", "Cc-Cx", "Cc-Rt", "Cc-Cc", "Pl"]
CONTEXT_LABELS = ["Escala fina", "Escala intermediária", "Escala ampla"]   # tercis de rough_scale

LEVEL_LABEL = {"Base": "Base (sem relevo)", "Local": "Atributos locais", "Formas": "Formas de relevo",
               "Regional": "Contexto regional"}

LABELS = {
    "slope": "Declividade", "aspect_sin": "Orientação (seno)", "aspect_cos": "Orientação (cosseno)",
    "eastness": "Eastness", "northness": "Northness", "convergence": "Convergência", "roughness": "Rugosidade",
    "vrm": "VRM", "tpi": "TPI", "pcurv": "Curvatura de perfil", "tcurv": "Curvatura tangencial",
    "cti": "Índice topográfico de umidade", "spi": "Índice de potência de fluxo",
    "elevation": "Elevação", "dev_magnitude": "Magnitude do desvio de elevação",
    "dev_scale": "Escala do desvio de elevação", "rough_magnitude": "Magnitude da rugosidade",
    "rough_scale": "Escala da rugosidade", "forma": "Forma de relevo",
}

# --------------------------------------------------------------------------------------------------
# Modelos: hiperparâmetros fixados a priori (nenhum ajuste nas dobras de avaliação)
# --------------------------------------------------------------------------------------------------
GAM_KNOTS = 5                                          # nós por covariável numérica (B-splines cúbicas)
GAM_ALPHAS = tuple(10.0 ** k for k in range(-2, 5))    # penalização escolhida por GCV só no treino
RF_PARAMS = {"n_estimators": 500, "min_samples_leaf": 5, "max_features": 0.33}
CART_PARAMS = {"max_depth": 3, "min_samples_leaf": 30}
# Boosting com a mesma configuração nas três variantes; muda só o que pode interagir (H1.3). O número de iterações
# sai de parada antecipada numa validação interna de 15 % do treino de cada dobra (nunca das dobras de avaliação):
# com cerca de 700 perfis e alvo de cauda longa, um número fixo de iterações sobreajusta.
GBM_PARAMS = {"max_iter": 1000, "learning_rate": 0.03, "max_leaf_nodes": 8, "min_samples_leaf": 30,
              "l2_regularization": 1.0, "early_stopping": True, "validation_fraction": 0.15,
              "n_iter_no_change": 30}
# Interações dirigidas pela teoria: variável de relevo local ou forma com o contexto regional.
INTERACTION_PAIRS = [("forma", "rough_scale"), ("cti", "rough_scale"), ("slope", "rough_scale")]

MODELS = ["GAM", "RF"]                                   # ablação por nível (H1.1)
LENSES = ["GAM", "CART", "RF", "GBM_restrito"]           # quatro estruturas, quatro suposições sobre a paisagem
GBM_VARIANTS = ["GBM_aditivo", "GBM_restrito", "GBM_livre"]   # teste da H1.3
MODEL_LABEL = {"GAM": "Aditivo penalizado", "RF": "Random Forest", "CART": "Árvore única",
               "GBM_aditivo": "Boosting aditivo", "GBM_restrito": "Boosting com interação dirigida",
               "GBM_livre": "Boosting irrestrito"}
LENS_ASSUMPTION = {"GAM": "gradiente contínuo e separável", "CART": "limiares e compartimentos",
                   "RF": "interações sem estrutura prévia", "GBM_restrito": "interação relevo × contexto regional"}


@dataclass
class Config:
    data_dir: Path = Path(os.environ.get("SC_DATA_DIR", "/content/drive/MyDrive/UNB_DOUTORADO"))
    training_csv: str = "trainings_v025.csv"
    grid_glob: str = "grade_predicao_v025_parte*.csv"
    run_name: str = "etapa1_v025"

    target: str = "estoque"            # g m-2, estoque ACUMULADO de 0 até 'profundidade'
    depth: str = "profundidade"
    sample: str = "dataset_id"         # unidade da amostra: o perfil
    loc: str = "coord_key"
    pixel: str = "pixel_key"
    year: str = "ano"
    lon_candidates: tuple = ("longitude", "lon")
    lat_candidates: tuple = ("latitude", "lat")

    target_rule: str = "harmonizado"   # "observado" = só perfis com 30 cm (sensibilidade)
    target_depth: float = 30.0
    min_depth_harmonize: float = 0.0
    lulc_min_count: int = 15

    crs_metric: str = "EPSG:31982"
    k_folds: int = 10
    n_random_reps: int = 20
    random_test_size: float = 0.30
    n_pred_points_knndm: int = 5000
    n_boot: int = 2000
    seed: int = 42

    h_n_points: int = 250              # pontos usados na estatística H
    h_n_null: int = 100                # réplicas da distribuição nula (aditiva) da estatística H
    n_perm_repeats: int = 10

    quick: bool = os.environ.get("SC_QUICK", "0") == "1"

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        if self.quick:
            self.n_random_reps, self.n_boot, self.n_perm_repeats = 4, 200, 2
            self.h_n_points, self.h_n_null = 120, 8

    @property
    def out(self) -> Path:
        p = self.data_dir / f"outputs_{self.run_name}{'_QUICK' if self.quick else ''}"
        for d in ("", "tabelas", "figuras", "dados"):
            (p / d).mkdir(parents=True, exist_ok=True)
        return p

    def gbm_params(self) -> dict:
        return dict(GBM_PARAMS)

    def rf_params(self) -> dict:
        p = dict(RF_PARAMS)
        if self.quick:
            p["n_estimators"] = 150
        return p
