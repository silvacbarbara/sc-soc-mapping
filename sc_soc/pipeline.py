"""Etapas do pipeline do Capítulo 2. Cada etapa grava tabelas e figuras e lê o que a anterior salvou.

    preparar(cfg)        alvo 0 a 30 cm, níveis do relevo, contexto e desenhos de validação
    h11_escala(cfg)      ablação por nível (GAM e RF, kNNDM e aleatória)
    h12_formas(cfg)      ordem das formas por contexto e reprodução pelos modelos
    h13_interacao(cfg)   boosting aditivo, dirigido e livre; estatística H com nula aditiva; RF menos GAM; resíduos
    lentes(cfg)          o que cada estrutura aprende (GAM, árvore, RF, boosting dirigido), estabilidade e concordância
    sintese(cfg)         quadro das hipóteses
    mapas(cfg)           estoque predito, área de aplicabilidade e contextos regionais na grade do script 03
"""
from __future__ import annotations

import json
import pickle
import platform
import time

import pandas as pd

from . import config as C
from . import etapa1 as E
from . import figuras as F
from .dados import load_grid, prepare, qc_tables
from .validacao import build_designs, distance_table


def _save(df, cfg, name, index=False):
    df.to_csv(cfg.out / "tabelas" / name, index=index)
    print(f"Tabela salva: {name}")
    return df


def _dump(obj, cfg, name):
    with open(cfg.out / "dados" / name, "wb") as fh:
        pickle.dump(obj, fh)


def _load(cfg, name):
    with open(cfg.out / "dados" / name, "rb") as fh:
        return pickle.load(fh)


def tab(cfg, name):
    return pd.read_csv(cfg.out / "tabelas" / name)


def preparar(cfg):
    t0 = time.time()
    grid = load_grid(cfg)
    ds = prepare(cfg, grid=grid)
    rep = ds.target_report
    _save(rep["validacao"], cfg, "t01a_harmonizacao_validacao.csv")
    _save(rep["validacao_por_profundidade"], cfg, "t01b_harmonizacao_erro_por_profundidade.csv")
    _save(rep["contagem"], cfg, "t01c_fonte_do_alvo.csv")
    for k, v in qc_tables(ds, cfg).items():
        _save(v, cfg, f"{k}.csv", index=k in ("qc_formas_por_contexto", "qc_grupos_por_contexto", "qc_alvo"))
    F.harmonization(rep, cfg)
    designs = build_designs(ds, cfg, grid)
    _save(distance_table(designs).round(2), cfg, "t02_distancias_validacao.csv")
    F.distances(designs, cfg)
    ds.df.assign(dobra_knndm=designs.knndm_folds).to_csv(cfg.out / "dados" / "perfis_preparados.csv", index=False)
    _dump((ds, designs), cfg, "dataset.pkl")
    print(f"Preparo em {time.time() - t0:.0f} s: {len(ds.df)} perfis; tercis de rough_scale "
          f"{ds.context_breaks[0]:.3g} e {ds.context_breaks[1]:.3g} ({ds.context_source}).")
    return ds, designs


def h11_escala(cfg):
    ds, designs = _load(cfg, "dataset.pkl")
    perf, delta, did, oof = E.ablation(ds, designs, cfg)
    _save(perf.round(4), cfg, "t03_H11_desempenho.csv")
    _save(delta.round(4), cfg, "t04_H11_delta_R2.csv")
    _save(did.round(4), cfg, "t05_H13_ganho_RF_menos_GAM.csv")
    _dump(oof, cfg, "oof.pkl")
    F.ablation(delta, cfg)
    return delta


def h12_formas(cfg):
    ds, designs = _load(cfg, "dataset.pkl")
    oof = _load(cfg, "oof.pkl")
    obs = _save(E.forms_observed(ds, oof, cfg).round(3), cfg, "t06_H12_ordem_observada.csv")
    meds = _save(E.forms_medians(ds).round(0), cfg, "t06b_H12_medianas_forma_contexto.csv")
    mod = _save(E.forms_model(ds, oof, cfg).round(3), cfg, "t07_H12_reproducao_modelos.csv")
    part = _save(E.forms_partial_effect(ds, cfg).round(1), cfg, "t08_H12_efeito_parcial.csv")
    F.forms(meds, part, cfg)
    return obs


def h13_interacao(cfg):
    ds, designs = _load(cfg, "dataset.pkl")
    oof = _load(cfg, "oof.pkl")
    gbm = _save(E.boosting_interaction(ds, designs, cfg).round(4), cfg, "t09a_H13_boosting.csv")
    h = _save(E.interaction_h(ds, cfg).round(4), cfg, "t09_H13_estatistica_H.csv")
    res = _save(E.residual_by_form_context(ds, oof, cfg).round(4), cfg, "t10_H13_residuo_forma_contexto.csv")
    het = _save(E.heterogeneity_of_form_effect(None, ds, oof, cfg).round(4), cfg, "t11_H13_heterogeneidade.csv")
    F.interaction(h, res, gbm, cfg)
    return gbm


def lentes(cfg):
    ds, designs = _load(cfg, "dataset.pkl")
    model, text, freq = E.cart_description(ds, cfg, designs)
    (cfg.out / "tabelas" / "t12_arvore_regras.txt").write_text(text)
    _save(freq.round(3), cfg, "t12b_arvore_estabilidade.csv")
    F.cart(model, ds.cols(*E.SETS[E.FULL]), cfg)
    oof = _load(cfg, "oof.pkl")
    L = E.lenses(ds, designs, cfg, oof)
    _save(L["credibilidade"].round(4), cfg, "t13a_lentes_credibilidade.csv")
    _save(L["niveis"].round(4), cfg, "t13b_lentes_importancia_niveis.csv")
    _save(L["matriz"].round(3), cfg, "t13c_lentes_matriz.csv")
    _save(L["concordancia"].round(3), cfg, "t13d_lentes_concordancia.csv")
    _save(L["curvas"].round(3), cfg, "t13e_lentes_curvas.csv")
    F.lens_levels(L["credibilidade"], L["niveis"], cfg)
    F.lens_curves(L["curvas"], L["concordancia"], cfg)
    return L["concordancia"]


descricao = lentes      # nome antigo


def sintese(cfg):
    q = E.synthesis(tab(cfg, "t04_H11_delta_R2.csv"), tab(cfg, "t05_H13_ganho_RF_menos_GAM.csv"),
                    tab(cfg, "t06_H12_ordem_observada.csv"), tab(cfg, "t07_H12_reproducao_modelos.csv"),
                    tab(cfg, "t09_H13_estatistica_H.csv"), tab(cfg, "t11_H13_heterogeneidade.csv"),
                    tab(cfg, "t09a_H13_boosting.csv"))
    _save(q, cfg, "t14_sintese_hipoteses.csv")
    ds, designs = _load(cfg, "dataset.pkl")
    (cfg.out / "registro_execucao.json").write_text(json.dumps({
        "data": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(), "perfis": int(len(ds.df)),
        "regra_alvo": cfg.target_rule, "b_lei_potencia": ds.target_report["b"],
        "tercis_rough_scale": ds.context_breaks, "fonte_tercis": ds.context_source, "kNNDM_q": int(designs.knndm_q),
        "gam": {"nos": C.GAM_KNOTS, "alphas": list(C.GAM_ALPHAS)}, "rf": cfg.rf_params(), "cart": C.CART_PARAMS,
        "boosting": cfg.gbm_params(), "pares_interacao": C.INTERACTION_PAIRS,
        "n_boot": cfg.n_boot, "particoes_aleatorias": cfg.n_random_reps, "H_pontos": cfg.h_n_points,
        "H_replicas_nulas": cfg.h_n_null, "quick": cfg.quick}, indent=2, ensure_ascii=False, default=str))
    return q


def tudo(cfg):
    preparar(cfg)
    h11_escala(cfg)
    h12_formas(cfg)
    h13_interacao(cfg)
    lentes(cfg)
    return sintese(cfg)


def mapas(cfg, model_name=None, set_name=None, geotiff=True):
    from .mapas import build_maps, write_geotiffs
    ds, designs = _load(cfg, "dataset.pkl")
    out, resumo, por_ctx = build_maps(ds, designs, cfg, model_name, set_name)
    (cfg.out / "mapas").mkdir(exist_ok=True)
    out.to_csv(cfg.out / "mapas" / "grade_predicao_mapa.csv", index=False)
    _save(resumo.round(3), cfg, "t15_mapa_resumo.csv")
    _save(por_ctx.round(3), cfg, "t15b_mapa_por_contexto.csv")
    if geotiff:
        write_geotiffs(out, cfg)
    F.maps(out, resumo, ds, cfg)
    return resumo
