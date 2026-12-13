"""Variável-alvo: estoque de COS na camada 0–30 cm a partir de estoques acumulados em profundidades diferentes.

Na matriz do SoilData, cada registro traz o estoque ACUMULADO de 0 até `profundidade` (cm). Um mesmo local pode
ter 0–10, 0–20 e 0–30 cm. Tirar a média desses valores (o que a versão anterior fazia) mistura camadas de
espessuras diferentes e subestima o estoque 0–30 cm.

Regra adotada
-------------
A unidade é o PERFIL (dataset_id), não a coordenada: perfis distintos com a mesma coordenada (comum quando a
coordenada da fonte foi arredondada) continuam sendo amostras distintas.

1. Repetições do mesmo perfil e profundidade: média.
2. Perfil com registro de 30 cm: usa o valor observado (fonte_alvo = "observado").
3. Perfil sem 30 cm: extrapola pela lei de potência do estoque acumulado, S(d) = a d^b, ou seja,
   S30 = Sd (30 / d)^b (fonte_alvo = "harmonizado"). O expoente b é a mediana de b_i = ln(S30_i / Sd_i) / ln(30 / d_i)
   nos perfis que têm d e 30 cm. Nenhum perfil é excluído por padrão; com min_depth_harmonize > 0, perfis mais rasos
   saem (só para a análise de sensibilidade).

A regra é validada por validação cruzada agrupada por perfil nos perfis que têm os dois valores: prevê-se o S30
a partir do Sd e compara-se com o S30 medido. O erro relativo por classe de profundidade de origem fica
associado a cada amostra harmonizada (erro_rel_p50, erro_rel_p90) para análises de sensibilidade.

Atenção pedológica: um perfil amostrado só até 20 cm pode ter contato lítico raso; nesse caso o estoque 0–30 cm
é igual ao 0–20 cm e a extrapolação o superestima. A sensibilidade "só observados" (target_rule = "observado")
existe para isso; conferir no SoilData os horizontes inferiores dos perfis harmonizados.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

DEPTH_BINS = [0, 14.9, 17, 19, 21, 26, 29.9]
DEPTH_BIN_LABELS = ["< 15 cm", "15–17 cm", "18–19 cm", "20–21 cm", "22–26 cm", "27–29 cm"]


def _layer_means(raw: pd.DataFrame, cfg) -> pd.DataFrame:
    return raw.groupby([cfg.sample, cfg.depth], as_index=False)[cfg.target].mean()


def _pairs(r: pd.DataFrame, cfg) -> pd.DataFrame:
    k = [cfg.sample]
    s30 = r[r[cfg.depth] == cfg.target_depth][k + [cfg.target]].rename(columns={cfg.target: "S30"})
    p = r[r[cfg.depth] < cfg.target_depth].merge(s30, on=k)
    p = p[(p[cfg.target] > 0) & (p["S30"] > 0)].copy()
    p["razao"] = p["S30"] / p[cfg.target]
    p["b"] = np.log(p["razao"]) / np.log(cfg.target_depth / p[cfg.depth])
    p["perfil"] = p[cfg.sample].astype(str)
    return p.reset_index(drop=True)


def validate_power_law(pairs: pd.DataFrame, cfg) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Validação cruzada (10 dobras agrupadas por perfil) da extrapolação S30 = Sd (30/d)^b."""
    pred = np.empty(len(pairs))
    for tr, te in GroupKFold(10).split(pairs, groups=pairs["perfil"]):
        b = pairs["b"].iloc[tr].median()
        d = pairs[cfg.depth].iloc[te].to_numpy()
        pred[te] = pairs[cfg.target].iloc[te].to_numpy() * (cfg.target_depth / d) ** b
    y = pairs["S30"].to_numpy()
    e = pred - y
    rel = np.abs(e) / y
    summary = pd.DataFrame([{
        "n_pares": len(y), "n_perfis": pairs["perfil"].nunique(),
        "b_mediano": pairs["b"].median(), "b_q25": pairs["b"].quantile(.25), "b_q75": pairs["b"].quantile(.75),
        "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), "MAE_gm2": np.mean(np.abs(e)),
        "vies_gm2": e.mean(), "erro_rel_mediano_pct": 100 * np.median(rel),
        "erro_rel_p90_pct": 100 * np.quantile(rel, .9)}])
    by_depth = (pd.DataFrame({"classe": pd.cut(pairs[cfg.depth], DEPTH_BINS, labels=DEPTH_BIN_LABELS), "rel": rel})
                .groupby("classe", observed=True)["rel"]
                .agg(n="size", erro_rel_p50=lambda s: 100 * s.median(), erro_rel_p90=lambda s: 100 * s.quantile(.9))
                .reset_index())
    return summary, by_depth, pred


def build_target(raw: pd.DataFrame, cfg) -> Tuple[pd.DataFrame, dict]:
    """Retorna uma linha por perfil com o estoque 0–30 cm e o relatório da harmonização."""
    raw = raw[raw[cfg.target] > 0]
    r = _layer_means(raw, cfg)
    k = [cfg.sample]
    pairs = _pairs(r, cfg)
    summary, by_depth, _ = validate_power_law(pairs, cfg)
    b = float(pairs["b"].median())

    last = r.sort_values(cfg.depth).groupby(k, as_index=False).last()      # profundidade máxima de cada perfil
    last = last.rename(columns={cfg.depth: "prof_origem", cfg.target: "estoque_origem"})
    obs = last["prof_origem"] == cfg.target_depth
    harm = (~obs) & (last["prof_origem"] >= cfg.min_depth_harmonize)
    last["fonte_alvo"] = np.where(obs, "observado", np.where(harm, "harmonizado", "descartado"))
    last["estoque_030"] = np.where(obs, last["estoque_origem"],
                                   last["estoque_origem"] * (cfg.target_depth / last["prof_origem"]) ** b)
    cls = pd.cut(last["prof_origem"], DEPTH_BINS, labels=DEPTH_BIN_LABELS)
    err = by_depth.set_index("classe")
    last["erro_rel_p50"] = np.where(harm, cls.map(err["erro_rel_p50"]).astype(float), 0.0)
    last["erro_rel_p90"] = np.where(harm, cls.map(err["erro_rel_p90"]).astype(float), 0.0)

    keep = ["observado"] + (["harmonizado"] if cfg.target_rule == "harmonizado" else [])
    out = last[last["fonte_alvo"].isin(keep)].reset_index(drop=True)
    report = {
        "b": b, "validacao": summary, "validacao_por_profundidade": by_depth,
        "contagem": last["fonte_alvo"].value_counts().rename_axis("fonte_alvo").reset_index(name="perfis"),
        "profundidade_origem_harmonizados": last.loc[harm, "prof_origem"].value_counts().sort_index()
        .rename_axis("prof_origem_cm").reset_index(name="perfis"),
        "pares": pairs,
    }
    return out, report
