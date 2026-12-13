"""Etapas do pipeline. Cada etapa lê o que a anterior salvou em <saida>/dados e grava tabelas e figuras.

    preparar(cfg)            → alvo 0–30 cm, contextos, desenhos de validação          (≈ 1 min)
    algoritmos(cfg)          → seis algoritmos × três validações                       (≈ 10–20 min no Colab)
    testes_relevo(cfg)       → T1–T7 com o modelo de referência                         (≈ 30–60 min no Colab)
    mapas(cfg)               → mapa do modelo de referência e área de aplicabilidade    (requer a grade do script 03)
"""
from __future__ import annotations

import glob
import json
import pickle
import platform
import time

import numpy as np
import pandas as pd

from . import config as C
from . import etapa1 as E
from . import figuras as F
from .dados import prepare, qc_tables
from .validacao import build_designs, distance_table


def _save(df: pd.DataFrame, cfg, name: str, index=False):
    df.to_csv(cfg.out / "tabelas" / name, index=index)
    print(f"Tabela salva: {name}")
    return df


def _dump(obj, cfg, name):
    with open(cfg.out / "dados" / name, "wb") as fh:
        pickle.dump(obj, fh)


def _load(cfg, name):
    with open(cfg.out / "dados" / name, "rb") as fh:
        return pickle.load(fh)


def load_grid(cfg):
    parts = sorted(glob.glob(str(cfg.data_dir / cfg.grid_glob)))
    if not parts:
        return None
    from .dados import clean_numeric
    g = clean_numeric(pd.concat([pd.read_csv(p, low_memory=False) for p in parts], ignore_index=True))
    lon = "lon" if "lon" in g else "longitude"
    lat = "lat" if "lat" in g else "latitude"
    return g.drop_duplicates(subset=[lon, lat]).dropna(subset=[lon, lat]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
def preparar(cfg):
    t0 = time.time()
    ds = prepare(cfg)
    rep = ds.target_report
    _save(rep["validacao"], cfg, "t01a_harmonizacao_validacao.csv")
    _save(rep["validacao_por_profundidade"], cfg, "t01b_harmonizacao_erro_por_profundidade.csv")
    _save(rep["contagem"], cfg, "t01c_fonte_do_alvo.csv")
    _save(rep["profundidade_origem_harmonizados"], cfg, "t01d_profundidade_origem_harmonizados.csv")
    for k, v in qc_tables(ds, cfg).items():
        _save(v, cfg, f"{k}.csv", index=not k.startswith("qc_resumo"))
    F.harmonization(rep, cfg, cfg.out)

    grid = load_grid(cfg)
    designs = build_designs(ds, cfg, grid)
    _save(distance_table(designs).round(2), cfg, "t02_distancias_validacao.csv")
    _save(designs.knndm_trace, cfg, "t02b_knndm_busca.csv")
    F.distances(designs, cfg.out)
    ds.df.assign(dobra_knndm=designs.knndm_folds).to_csv(cfg.out / "dados" / "amostras_preparadas.csv", index=False)
    _dump((ds, designs), cfg, "dataset.pkl")
    print(f"Preparo concluído em {time.time() - t0:.0f} s: {len(ds.df)} amostras, {len(ds.features)} covariáveis, "
          f"kNNDM com q = {designs.knndm_q}.")
    return ds, designs


def algoritmos(cfg):
    ds, designs = _load(cfg, "dataset.pkl")
    sets = E.feature_sets(ds)
    perf, preds = E.algorithms(ds, designs, cfg, sets["Completo (+ posição)"])
    _save(perf.round(4), cfg, "t03_desempenho_algoritmos.csv")
    _dump(preds, cfg, "predicoes_algoritmos.pkl")
    F.algorithms(perf, cfg.out)
    # Desempenho por compartimento (kNNDM e compartimento de fora) para todos os modelos.
    rows = []
    y = ds.df["y"].to_numpy(float)
    for m, p in preds.items():
        for d in ("kNNDM", "Compartimento de fora"):
            t = E.metrics_by_group(y, p[d], ds.df["compartimento"])
            rows.append(t.assign(modelo=m, validacao=d))
    _save(pd.concat(rows).round(3), cfg, "t03b_desempenho_por_compartimento.csv")
    return perf


def testes_relevo(cfg, run=("T1", "T2", "T3", "T4", "T5", "T6", "T7")):
    ds, designs = _load(cfg, "dataset.pkl")
    sets = E.feature_sets(ds)
    _save(pd.DataFrame({"conjunto": list(sets), "n_covariaveis": [len(v) for v in sets.values()]}), cfg,
          "t04a_conjuntos.csv")
    res = {}
    fine = ds.df["precisao_coord"].str.startswith("fina").to_numpy()

    if "T1" in run or "T4" in run or "T3" in run:
        perf, delta, oof, _ = E.ablation(ds, designs, cfg)
        _save(perf.round(4), cfg, "t04_T1_ablacao_desempenho.csv")
        _save(delta.round(4), cfg, "t04_T1_ablacao_delta.csv")
        _dump(oof, cfg, "oof_ablacao.pkl")
        F.ablation(delta, cfg.out)
        res["T1"] = delta

    if "T2" in run:
        perm = E.group_permutation(ds, designs, cfg, sets["Completo (+ posição)"])
        _save(perm.round(4), cfg, "t05_T2_permutacao_grupos.csv")
        F.permutation(perm, cfg.out)

    if "T3" in run:
        shares, feats, _ = E.shap_substitution(ds, cfg, sets)
        _save(shares.round(2), cfg, "t06_T3_shap_participacao_grupos.csv")
        _save(feats.round(2), cfg, "t06b_T3_shap_por_variavel.csv")
        F.shap_shares(shares, cfg.out)

    if "T4" in run or "T5" in run:
        oof = _load(cfg, "oof_ablacao.pkl")
        r_all = E.residual_signal(ds, oof["Base + regional"], cfg)
        tabs = [r_all]
        if "T5" in run:
            # T5: ablação e resíduo em cada classe de precisão posicional (modelos ajustados dentro da classe).
            dl = []
            for mask, nm in [(fine, "Coordenada fina"), (~fine, "Coordenada grossa")]:
                if mask.sum() < 100:
                    print(f"T5: {nm} com n = {mask.sum()}, insuficiente."); continue
                p_, d_, o_, _ = E.ablation(ds, designs, cfg, mask=mask, name=nm,
                                           sets={k: sets[k] for k in ("Base (sem relevo)", "Base + local",
                                                                      "Base + vertente", "Base + regional",
                                                                      "Base + relevo (3 escalas)")})
                dl.append(d_)
                full_oof = np.full(len(ds.df), np.nan)
                full_oof[mask] = o_["Base + regional"]
                tabs.append(E.residual_signal(ds, full_oof, cfg, mask=mask, name=nm))
            if dl:
                d5 = pd.concat(dl)
                _save(d5.round(4), cfg, "t07_T5_ablacao_por_precisao.csv")
                F.ablation(d5.assign(conjunto=d5["subconjunto"] + ": " + d5["conjunto"]), cfg.out,
                           stem="fig04b_ablacao_por_precisao", title="Contribuição do relevo por precisão da coordenada")
        rs = pd.concat(tabs)
        _save(rs.round(4), cfg, "t07_T4_sinal_residuo.csv")
        F.residual_signal(rs, cfg.out)

    if "T6" in run:
        dets = [E.detection_limit(ds, designs, cfg, sets)]
        if fine.sum() >= 100:
            dets.append(E.detection_limit(ds, designs, cfg, sets, mask=fine, name="Coordenada fina"))
        det = pd.concat(dets)
        _save(det.round(4), cfg, "t08_T6_limite_deteccao.csv")
        sep = [E.scale_separability(ds, designs, cfg)]
        if fine.sum() >= 100:
            sep.append(E.scale_separability(ds, designs, cfg, mask=fine, name="Coordenada fina"))
        _save(pd.concat(sep).round(3), cfg, "t08b_T6_separabilidade_escalas.csv")
        obs = None
        try:
            d1 = pd.read_csv(cfg.out / "tabelas" / "t04_T1_ablacao_delta.csv")
            obs = float(d1.query("conjunto == 'Base + relevo (3 escalas)' and referencia == 'Base + regional'")["dR2_kNNDM"].iloc[0])
        except Exception:
            pass
        F.detection(det, obs, cfg.out)

    if "T7" in run:
        stab = E.compartment_stability(ds, cfg, sets["Base + relevo (3 escalas)"])
        _save(stab.round(3), cfg, "t09_T7_estabilidade_compartimentos.csv")
        F.stability(stab, cfg.out)

    # Viés por contexto e autocorrelação dos resíduos (modelo completo, kNNDM).
    try:
        oof = _load(cfg, "oof_ablacao.pkl")["Completo (+ posição)"]
        y = ds.df["y"].to_numpy(float)
        b = pd.concat([E.metrics_by_group(y, oof, ds.df[l]).assign(nivel=l) for l in ("compartimento", "forma_grupo")])
        b = b[b["grupo"] != "sem classe"]
        _save(b.round(2), cfg, "t10_vies_por_contexto.csv")
        F.bias_context(b, cfg.out)
        I, p = E.morans_i(y - oof, ds.xy, seed=cfg.seed)
        _save(pd.DataFrame([{"I_moran_residuo_kNNDM": I, "p_permutacao": p}]).round(4), cfg, "t10b_moran_residuos.csv")
    except FileNotFoundError:
        pass

    (cfg.out / "registro_execucao.json").write_text(json.dumps({
        "data": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(),
        "n_amostras": int(len(ds.df)), "regra_alvo": cfg.target_rule, "b_lei_potencia": ds.target_report["b"],
        "kNNDM_q": int(designs.knndm_q), "modelo_referencia": cfg.ref_model,
        "hiperparametros": {m: cfg.hyperparams(m) for m in cfg.models}, "quick": cfg.quick,
        "n_boot": cfg.n_boot, "n_particoes_7030": cfg.n_random_reps}, indent=2, ensure_ascii=False, default=str))
    return res


def mapas(cfg, map_year_note="vegetação de MAP_YEAR (script 01)"):
    """Mapa do modelo de referência (conjunto completo) e área de aplicabilidade."""
    import matplotlib.pyplot as plt
    ds, designs = _load(cfg, "dataset.pkl")
    grid = load_grid(cfg)
    if grid is None:
        print("Sem grade de predição (script 03): mapas não gerados."); return None
    sets = E.feature_sets(ds)
    cols = sets["Completo (+ posição)"]
    from .modelos import make_model
    m = make_model(cfg.ref_model, cfg)
    m.fit(ds.df[cols], ds.df["y"])
    g = grid.copy()
    cls = g["lulc"].round().astype("Int64").astype(str)
    cls = cls.where(cls.isin(ds.lulc_classes), "outros")
    for c in [c for c in cols if c.startswith("lulc__")]:
        g[c] = (cls == c.split("__", 1)[1]).astype(float)
    for c in cols:
        if c not in g:
            g[c] = np.nan
    g[cols] = g[cols].replace([np.inf, -np.inf], np.nan)
    shares, feats, mats = E.shap_substitution(ds, cfg, {"Completo (+ posição)": cols, "Completo sem clima e posição": cols})
    w = mats["Completo (+ posição)"][1].abs().mean()
    aoa = E.AOA(ds.df[cols], w, designs.knndm_folds)
    lon = "lon" if "lon" in g else "longitude"
    lat = "lat" if "lat" in g else "latitude"
    outg = g[[lon, lat]].copy()
    outg["pred"] = np.clip(m.predict(g[cols]), 0, None)
    outg["DI"] = aoa.di(g[cols])
    outg["AOA"] = (outg["DI"] <= aoa.threshold).astype(int)
    outg.to_csv(cfg.out / "dados" / "grade_predicao_aoa.csv", index=False)
    print(f"Área dentro da AOA: {outg['AOA'].mean():.1%}")
    return outg


# ----------------------------------------------------------------------------------------------
def quadro_evidencias(cfg) -> pd.DataFrame:
    """Uma linha por assinatura diagnóstica, com o valor observado e a leitura (regra explícita, revisar no texto).
    Um efeito conta como presente quando o limite inferior do IC 95% é > 0."""
    T = lambda n: pd.read_csv(cfg.out / "tabelas" / n)
    fmt = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}; {hi:+.3f}]"
    rows = []

    def add(teste, pergunta, valor, presente, se_presente, se_ausente):
        rows.append({"teste": teste, "pergunta": pergunta, "observado": valor,
                     "leitura": se_presente if presente else se_ausente})

    try:
        d = T("t04_T1_ablacao_delta.csv").set_index(["conjunto", "referencia"])
        for s, ref, q in [("Base + local", "Base (sem relevo)", "relevo local sobre a base"),
                          ("Base + vertente", "Base (sem relevo)", "relevo de vertente sobre a base"),
                          ("Base + regional", "Base (sem relevo)", "relevo regional sobre a base"),
                          ("Base + relevo (3 escalas)", "Base + regional", "local + vertente além do regional")]:
            r = d.loc[(s, ref)]
            add("T1", f"ΔR² kNNDM: {q}", fmt(r.dR2_kNNDM, r.dR2_kNNDM_inf, r.dR2_kNNDM_sup), r.dR2_kNNDM_inf > 0,
                "acrescenta na transferência", "sem ganho detectável na transferência")
        r = d.loc[("Completo sem clima e posição", "Completo (+ posição)")]
        add("T3", "ΔR² kNNDM ao retirar clima e posição", fmt(r.dR2_kNNDM, r.dR2_kNNDM_inf, r.dR2_kNNDM_sup),
            r.dR2_kNNDM_sup < 0, "perda: o relevo não substitui todo o gradiente climático",
            "sem perda detectável: o relevo substitui clima e posição")
    except FileNotFoundError:
        pass
    try:
        p = T("t05_T2_permutacao_grupos.csv").set_index(["grupo", "validacao"])
        for g in ("Relevo local", "Relevo de vertente", "Relevo regional", "Clima"):
            if (g, "kNNDM") in p.index:
                a, b = p.loc[(g, "kNNDM")], p.loc[(g, "70/30")]
                add("T2", f"Perda de R² ao embaralhar {g.lower()} (kNNDM | 70/30)",
                    f"{a.perda_R2:+.3f} | {b.perda_R2:+.3f}", a.inf > 0,
                    "importa na transferência", "não importa na transferência")
    except FileNotFoundError:
        pass
    try:
        s = T("t06_T3_shap_participacao_grupos.csv").pivot(index="grupo", columns="conjunto", values="participacao_pct")
        reg = s.loc["Relevo regional"]
        add("T3", "Participação do relevo regional no |SHAP| (completo → sem clima e posição)",
            f"{reg['Completo (+ posição)']:.1f}% → {reg['Completo sem clima e posição']:.1f}%",
            reg["Completo sem clima e posição"] > 1.2 * reg["Completo (+ posição)"],
            "aumenta: o relevo regional assume o gradiente", "pouca mudança")
    except (FileNotFoundError, KeyError):
        pass
    try:
        rs = T("t07_T4_sinal_residuo.csv")
        for sub, g in rs.groupby("subconjunto"):
            sig = g[(g.rho_inf > 0) | (g.rho_sup < 0)]
            sigw = g[(g.rho_dentro_inf > 0) | (g.rho_dentro_sup < 0)]
            add("T4" if sub == "Todas" else "T5", f"Resíduo do modelo regional × atributos locais/vertente ({sub})",
                f"{len(sig)} de {len(g)} com IC sem o zero (global); {len(sigw)} dentro do compartimento; "
                f"máx |ρ| = {g.rho.abs().max():.2f}", len(sig) > 0 or len(sigw) > 0,
                "há sinal local não capturado pelo contexto regional: " + ", ".join(dict.fromkeys(sig.variavel.tolist() + sigw.variavel.tolist())),
                "sem sinal local no resíduo")
    except FileNotFoundError:
        pass
    try:
        d5 = T("t07_T5_ablacao_por_precisao.csv")
        for sub, g in d5.groupby("subconjunto"):
            r = g.set_index(["conjunto", "referencia"]).loc[("Base + relevo (3 escalas)", "Base + regional")]
            add("T5", f"ΔR² kNNDM local + vertente além do regional ({sub})",
                fmt(r.dR2_kNNDM, r.dR2_kNNDM_inf, r.dR2_kNNDM_sup), r.dR2_kNNDM_inf > 0,
                "acrescenta", "sem ganho detectável")
    except (FileNotFoundError, KeyError):
        pass
    try:
        det = T("t08_T6_limite_deteccao.csv")
        for sub, g in det.groupby("subconjunto"):
            ok = g[g.detecta_ablacao.astype(bool) & (g.delta_DP > 0)]
            lim = ok.delta_DP.min() if len(ok) else np.nan
            v = (f"detectado a partir de δ = {lim:.2f} DP (≈ {ok.efeito_gm2_por_DP_indice.min():.0f} g m⁻² por DP do índice; "
                 f"{ok.var_injetada_pct.min():.1f}% da variância)" if len(ok) else "não detectado em nenhum δ testado")
            add("T6", f"Menor efeito catenário detectável pela ablação ({sub})", v, len(ok) > 0,
                "o desenho tem poder para efeitos desse tamanho: ausência de ganho em T1 limita o efeito local a menos que isso",
                "o desenho não detecta nem efeitos grandes: T1 não informa sobre o relevo local")
    except FileNotFoundError:
        pass
    try:
        sp = T("t08b_T6_separabilidade_escalas.csv")
        for sub, g in sp.groupby("subconjunto"):
            ci = g.loc[g.variavel == "indice_catenario", "R2_previsto_pelo_regional"]
            loc = g[g.escala == "Relevo local"]["R2_previsto_pelo_regional"]
            add("T6", f"Separabilidade: R² kNNDM do relevo regional prevendo atributos locais ({sub})",
                f"índice catenário {ci.iloc[0]:.2f}; atributos locais (mediana) {loc.median():.2f}" if len(ci) else "",
                len(ci) and ci.iloc[0] > 0.3, "escalas pouco separáveis: o regional absorve parte do sinal local",
                "escalas separáveis")
    except FileNotFoundError:
        pass
    try:
        st = T("t09_T7_estabilidade_compartimentos.csv")
        st["estavel"] = (st.frac_positivo >= .8) | (st.frac_negativo >= .8)
        n_est = st.groupby("variavel").estavel.sum()
        opp = st[st.estavel].assign(s=np.sign(st.frac_positivo - st.frac_negativo)).groupby("variavel").s.nunique()
        add("T7", "Atributos com sinal estável (≥ 80% das reamostragens) em ≥ 2 compartimentos",
            ", ".join(f"{v} ({int(n)})" for v, n in n_est[n_est >= 2].items()) or "nenhum",
            (n_est >= 2).any(), "efeito reprodutível dentro de compartimentos" +
            (f"; sinal oposto entre compartimentos: {', '.join(opp[opp > 1].index)}" if (opp > 1).any() else ""),
            "sem efeito estável dentro dos compartimentos")
    except FileNotFoundError:
        pass
    q = pd.DataFrame(rows)
    q.to_csv(cfg.out / "tabelas" / "t11_quadro_evidencias.csv", index=False)
    return q
