"""Análises do Capítulo 2 (Etapa 1). Uma função por hipótese.

H1.1 Escala ...... ablação aditiva por nível de representação do relevo, nas estruturas aditiva (GAM) e interativa
                   (RF), sob transferência (kNNDM) e interpolação (partições aleatórias por pixel).
H1.2 Formas ...... ordem dispersora < transição < acumuladora no estoque observado dentro de cada contexto regional,
                   e se os modelos reproduzem essa ordem (predições fora da amostra e efeito parcial da forma).
H1.3 Interação ... (a) estatística H de Friedman entre forma e contexto regional no RF, comparada com uma
                   distribuição nula aditiva; (b) diferença entre o ganho do relevo no RF e no GAM; (c) resíduo do
                   modelo sem formas por forma e contexto.
Matriz ........... papel de cada variável de relevo na estrutura do Capítulo 3.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

from . import config as C
from .modelos import (ClusterBootstrap, delta_oof, delta_repeated, diff_in_diff_oof, make_model, oof_predictions,
                      r2, repeated_predictions, summarize_oof, summarize_repeated)

SETS = {
    "Base": ["Base"],
    "Base + Local": ["Base", "Local"],
    "Base + Formas": ["Base", "Formas"],
    "Base + Regional": ["Base", "Regional"],
    "Base + Regional + Local": ["Base", "Regional", "Local"],
    "Base + Regional + Formas": ["Base", "Regional", "Formas"],
    "Base + Relevo (3 níveis)": ["Base", "Regional", "Local", "Formas"],
}
CONTRASTS = [
    ("Base + Local", "Base"), ("Base + Formas", "Base"), ("Base + Regional", "Base"),
    ("Base + Relevo (3 níveis)", "Base"),
    ("Base + Regional + Local", "Base + Regional"), ("Base + Regional + Formas", "Base + Regional"),
    ("Base + Relevo (3 níveis)", "Base + Regional"),
]
FULL = "Base + Relevo (3 níveis)"
NO_FORM = "Base + Regional + Local"


def spearman(a, b, min_n=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() >= min_n else np.nan


# ----------------------------------------------------------------------------------------------
# H1.1 Escala
# ----------------------------------------------------------------------------------------------
def ablation(ds, designs, cfg):
    y = ds.y
    knn = designs.knndm_splits()
    rnd = designs.random_splits
    boot = ClusterBootstrap(ds.unit, cfg.n_boot, cfg.seed)
    oof, rep, perf = {}, {}, []
    for m in C.MODELS:
        for s, lv in SETS.items():
            X = ds.df[ds.cols(*lv)]
            oof[(m, s)] = oof_predictions(m, cfg, X, y, knn)
            rep[(m, s)] = repeated_predictions(m, cfg, X, y, rnd)
            a, b = summarize_oof(y, oof[(m, s)], boot), summarize_repeated(y, rep[(m, s)], rnd)
            perf.append({"modelo": m, "conjunto": s, "n_cov": X.shape[1],
                         **{f"{k}_kNNDM": a[k] for k in ("R2", "R2_inf", "R2_sup", "rho", "MAE")},
                         **{f"{k}_aleatoria": b[k] for k in ("R2", "R2_inf", "R2_sup", "rho", "MAE")}})
            print(f"H1.1 {m:3s} {s:26s} R² kNNDM {a['R2']:.3f} | aleatória {b['R2']:.3f}")
    delta = []
    for m in C.MODELS:
        for s, ref in CONTRASTS:
            dk = delta_oof(y, oof[(m, ref)], oof[(m, s)], boot)
            dr = delta_repeated(y, rep[(m, ref)], rep[(m, s)], rnd)
            delta.append({"modelo": m, "conjunto": s, "referencia": ref,
                          "dR2_kNNDM": dk[0], "dR2_kNNDM_inf": dk[1], "dR2_kNNDM_sup": dk[2],
                          "dR2_aleatoria": dr[0], "dR2_aleatoria_inf": dr[1], "dR2_aleatoria_sup": dr[2]})
    # Diferença entre estruturas: ganho do relevo local e das formas além do contexto, RF menos GAM (H1.3b).
    did = []
    for s in ("Base + Regional + Local", "Base + Regional + Formas", FULL):
        k = diff_in_diff_oof(y, oof[("GAM", "Base + Regional")], oof[("GAM", s)],
                             oof[("RF", "Base + Regional")], oof[("RF", s)], boot)
        d_r = np.array([(r2(y[te], c) - r2(y[te], d)) - (r2(y[te], a) - r2(y[te], b))
                        for (_, te), a, b, c, d in zip(rnd, rep[("GAM", s)], rep[("GAM", "Base + Regional")],
                                                       rep[("RF", s)], rep[("RF", "Base + Regional")])])
        did.append({"conjunto": s, "referencia": "Base + Regional",
                    "dif_RF_menos_GAM_kNNDM": k[0], "inf_kNNDM": k[1], "sup_kNNDM": k[2],
                    "dif_RF_menos_GAM_aleatoria": d_r.mean(), "inf_aleatoria": np.percentile(d_r, 2.5),
                    "sup_aleatoria": np.percentile(d_r, 97.5)})
    return pd.DataFrame(perf), pd.DataFrame(delta), pd.DataFrame(did), oof


# ----------------------------------------------------------------------------------------------
# H1.2 Formas de relevo
# ----------------------------------------------------------------------------------------------
def _by_context(df):
    yield "Todos os contextos", np.ones(len(df), bool)
    for c in C.CONTEXT_LABELS:
        yield c, (df["contexto"] == c).to_numpy()


def forms_observed(ds, oof, cfg) -> pd.DataFrame:
    """Ordem das formas no estoque observado, bruto e ajustado (resíduo do RF com base e contexto regional)."""
    df = ds.df
    rank = df["forma_rank"].to_numpy(float)
    res = np.log1p(ds.y) - np.log1p(oof[("RF", "Base + Regional")])
    rows = []
    for ctx, m in _by_context(df):
        ok = m & np.isfinite(rank)
        if ok.sum() < 30:
            continue
        boot = ClusterBootstrap(pd.factorize(ds.unit[ok])[0], cfg.n_boot, cfg.seed)
        for nome, v in [("estoque observado", ds.y), ("resíduo após base e contexto regional", res)]:
            lo, hi = boot.ci(spearman, rank[ok], v[ok])
            rows.append({"contexto": ctx, "variavel": nome, "n": int(ok.sum()),
                         "rho_ordem": spearman(rank[ok], v[ok]), "rho_inf": lo, "rho_sup": hi})
    return pd.DataFrame(rows)


def forms_medians(ds) -> pd.DataFrame:
    df = ds.df.dropna(subset=["forma"])
    out = []
    for nivel, col, order in [("grupo", "forma_grupo", C.GROUP_ORDER), ("classe", "forma", C.CLASS_ORDER)]:
        g = (df.groupby(["contexto", col])["y"].agg(n="size", mediana="median", q25=lambda s: s.quantile(.25),
                                                   q75=lambda s: s.quantile(.75)).reset_index()
             .rename(columns={col: "forma"}))
        g.insert(0, "nivel", nivel)
        out.append(g)
    return pd.concat(out)


def forms_model(ds, oof, cfg) -> pd.DataFrame:
    """Os modelos reproduzem a ordem nas predições fora da amostra (kNNDM) e qual o viés por forma."""
    df = ds.df
    rank = df["forma_rank"].to_numpy(float)
    rows = []
    for m in C.MODELS:
        p = oof[(m, FULL)]
        for ctx, msk in _by_context(df):
            ok = msk & np.isfinite(rank)
            if ok.sum() < 30:
                continue
            rows.append({"modelo": m, "contexto": ctx, "forma": "ordem (rho)", "n": int(ok.sum()),
                         "valor": spearman(rank[ok], p[ok]), "inf": np.nan, "sup": np.nan, "medida": "rho_ordem_predita"})
            for g in C.GROUP_ORDER:
                s = ok & (df["forma_grupo"] == g).to_numpy()
                if s.sum() < 10:
                    continue
                e = ds.y[s] - p[s]
                rng = np.random.default_rng(cfg.seed)
                b = [rng.choice(e, len(e)).mean() for _ in range(500)]
                rows.append({"modelo": m, "contexto": ctx, "forma": g, "n": int(s.sum()), "valor": e.mean(),
                             "inf": np.percentile(b, 2.5), "sup": np.percentile(b, 97.5), "medida": "vies_gm2"})
    return pd.DataFrame(rows)


def forms_partial_effect(ds, cfg) -> pd.DataFrame:
    """Efeito parcial da forma em cada contexto: predição média ao atribuir a mesma classe a todos os perfis
    do contexto (modelos ajustados com todos os perfis e o conjunto completo)."""
    cols = ds.cols(*SETS[FULL])
    fcols = ds.levels["Formas"]
    rows = []
    for m in C.MODELS:
        model = make_model(m, cfg).fit(ds.df[cols], ds.y)
        for ctx, msk in _by_context(ds.df):
            X = ds.df.loc[msk, cols]
            pd_cls = {}
            for k in C.CLASS_ORDER:
                Xk = X.copy()
                Xk[fcols] = 0.0
                Xk[f"forma__{k}"] = 1.0
                pd_cls[k] = float(np.clip(model.predict(Xk), 0, None).mean())
            freq = ds.df.loc[msk, "forma"].value_counts()
            for k, v in pd_cls.items():
                rows.append({"modelo": m, "contexto": ctx, "nivel": "classe", "forma": k, "efeito_parcial_gm2": v})
            for g in C.GROUP_ORDER:
                ks = [k for k in C.CLASS_ORDER if C.LANDFORM_GROUP[k] == g]
                w = np.array([freq.get(k, 0) for k in ks], float)
                w = w / w.sum() if w.sum() else np.ones(len(ks)) / len(ks)
                rows.append({"modelo": m, "contexto": ctx, "nivel": "grupo", "forma": g,
                             "efeito_parcial_gm2": float(np.dot(w, [pd_cls[k] for k in ks]))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# H1.3 Interação
# ----------------------------------------------------------------------------------------------
def _setter_numeric(col):
    def f(X, values):
        X[col] = values
        return X
    return f


def _setter_form(fcols):
    def f(X, values):          # values: matriz n x 6 de indicadoras
        X[fcols] = values
        return X
    return f


def friedman_h(predict, X: pd.DataFrame, getj, setj, getk, setk) -> float:
    """H² de Friedman e Popescu (2008) para o par (j, k), calculada nos n pontos de X."""
    n = len(X)
    vj, vk = getj(X), getk(X)
    rep = pd.concat([X] * n, ignore_index=True)      # bloco i = todos os pontos com o valor do ponto i

    def pd_of(setters):
        Z = rep.copy()
        for setter, v in setters:
            Z = setter(Z, np.repeat(v, n, axis=0) if v.ndim > 1 else np.repeat(v, n))
        return predict(Z).reshape(n, n).mean(axis=1)

    pj = pd_of([(setj, vj)])
    pk = pd_of([(setk, vk)])
    pjk = pd_of([(setj, vj), (setk, vk)])
    pj, pk, pjk = pj - pj.mean(), pk - pk.mean(), pjk - pjk.mean()
    return float(np.sum((pjk - pj - pk) ** 2) / np.sum(pjk ** 2))


def interaction_h(ds, cfg, pairs=None) -> pd.DataFrame:
    """Estatística H entre a forma (e atributos locais) e o contexto regional no RF, com distribuição nula aditiva:
    y* = predição do GAM + resíduos permutados, RF reajustado em y*, H recalculada (h_n_null réplicas)."""
    cols = ds.cols(*SETS[FULL])
    fcols = ds.levels["Formas"]
    ok = ds.df["forma"].notna().to_numpy() & ds.df[C.CONTEXT_VAR].notna().to_numpy()
    df = ds.df.loc[ok].reset_index(drop=True)
    X, y = df[cols], df["y"].to_numpy(float)
    rng = np.random.default_rng(cfg.seed)
    pts = rng.choice(len(df), min(cfg.h_n_points, len(df)), replace=False)
    Xs = X.iloc[pts].reset_index(drop=True)
    ctx = C.CONTEXT_VAR
    get_ctx = lambda Z: Z[ctx].to_numpy(float)
    pairs = pairs or [("forma", None), ("cti", None), ("slope", None)]
    gam = make_model("GAM", cfg).fit(X, y)
    g_pred = np.clip(gam.predict(X), 0, None)
    resid = y - g_pred
    rows = []
    for var, _ in pairs:
        if var == "forma":
            getj, setj = (lambda Z: Z[fcols].to_numpy(float)), _setter_form(fcols)
        else:
            getj, setj = (lambda Z, v=var: Z[v].to_numpy(float)), _setter_numeric(var)
        rf = make_model("RF", cfg).fit(X, y)
        h_obs = friedman_h(lambda Z: rf.predict(Z), Xs.copy(), getj, setj, get_ctx, _setter_numeric(ctx))
        null = []
        for b in range(cfg.h_n_null):
            ystar = np.clip(g_pred + rng.permutation(resid), 0, None)
            rfb = make_model("RF", cfg, seed=cfg.seed + b + 1).fit(X, ystar)
            null.append(friedman_h(lambda Z: rfb.predict(Z), Xs.copy(), getj, setj, get_ctx, _setter_numeric(ctx)))
        null = np.array(null)
        rows.append({"par": f"{C.LABELS.get(var, var)} × {C.LABELS[ctx]}", "variavel": var, "H2": h_obs,
                     "H2_nula_mediana": np.median(null), "H2_nula_p95": np.percentile(null, 95),
                     "p_valor": (np.sum(null >= h_obs) + 1) / (len(null) + 1), "n_pontos": len(Xs),
                     "n_replicas_nulas": len(null)})
        print(f"H1.3 H² {var} × {ctx}: {h_obs:.3f} (nula p95 {np.percentile(null, 95):.3f}, p = {rows[-1]['p_valor']:.3f})")
    return pd.DataFrame(rows)


def residual_by_form_context(ds, oof, cfg) -> pd.DataFrame:
    """Resíduo relativo do RF sem formas (base, contexto e atributos locais) por grupo de forma e contexto."""
    res = np.log1p(ds.y) - np.log1p(oof[("RF", NO_FORM)])
    df = ds.df.assign(res=res)
    rows = []
    for (ctx, g), s in df.dropna(subset=["forma_grupo", "contexto"]).groupby(["contexto", "forma_grupo"]):
        e = s["res"].to_numpy()
        rng = np.random.default_rng(cfg.seed)
        b = [rng.choice(e, len(e)).mean() for _ in range(1000)]
        rows.append({"contexto": ctx, "forma": g, "n": len(e), "residuo_medio_log": e.mean(),
                     "inf": np.percentile(b, 2.5), "sup": np.percentile(b, 97.5)})
    return pd.DataFrame(rows)


def heterogeneity_of_form_effect(fo: pd.DataFrame, ds, oof, cfg) -> pd.DataFrame:
    """Diferença entre o maior e o menor rho da ordem das formas entre contextos (resíduo ajustado). A amplitude é
    sempre positiva, então o teste compara o valor observado com a distribuição obtida ao permutar o contexto entre
    os pixels (nula de efeito da forma igual em todos os contextos)."""
    res = np.log1p(ds.y) - np.log1p(oof[("RF", "Base + Regional")])
    df = ds.df
    rank = df["forma_rank"].to_numpy(float)
    ctx = df["contexto"].to_numpy(object)
    ok = np.isfinite(rank) & pd.notna(ctx)
    r, e, c, u = rank[ok], res[ok], ctx[ok], pd.factorize(ds.unit[ok])[0]

    def amp(cc):
        vals = [spearman(r[cc == k], e[cc == k]) for k in C.CONTEXT_LABELS if (cc == k).sum() > 10]
        return np.nanmax(vals) - np.nanmin(vals)

    obs = amp(c)
    # Permuta o contexto por pixel, para que perfis do mesmo pixel continuem juntos.
    unit_ctx = pd.Series(c).groupby(u).first().to_numpy()
    rng = np.random.default_rng(cfg.seed)
    null = np.array([amp(rng.permutation(unit_ctx)[u]) for _ in range(max(cfg.n_boot // 2, 200))])
    return pd.DataFrame([{"medida": "amplitude do rho da ordem das formas entre contextos", "valor": obs,
                          "nula_mediana": np.median(null), "nula_p95": np.percentile(null, 95),
                          "p_valor": (np.sum(null >= obs) + 1) / (len(null) + 1)}])


# ----------------------------------------------------------------------------------------------
# Árvore descritiva e matriz de conhecimento
# ----------------------------------------------------------------------------------------------
def cart_description(ds, cfg, n_boot=200):
    from sklearn.tree import export_text
    cols = ds.cols(*SETS[FULL])
    m = make_model("CART", cfg).fit(ds.df[cols], ds.y)
    text = export_text(m.named_steps["model"], feature_names=cols, decimals=1)
    level_of = {c: lv for lv, cs in ds.levels.items() for c in cs}
    rng = np.random.default_rng(cfg.seed)
    roots = []
    for _ in range(n_boot):
        s = rng.choice(len(ds.y), len(ds.y), replace=True)
        t = make_model("CART", cfg).fit(ds.df[cols].iloc[s], ds.y[s]).named_steps["model"].tree_
        roots += [cols[t.feature[0]]] + [cols[f] for f in t.feature[[t.children_left[0], t.children_right[0]]] if f >= 0]
    freq = (pd.Series(roots).value_counts(normalize=True).rename("frequencia").rename_axis("variavel").reset_index())
    freq["nivel"] = freq["variavel"].map(level_of)
    return m, text, freq


def ale_1d(predict, X: pd.DataFrame, f: str, n_bins: int = 8):
    x = X[f].to_numpy(float)
    ok = np.isfinite(x)
    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return None
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    eff = []
    for k in range(len(edges) - 1):
        s = ok & (idx == k)
        if not s.any():
            eff.append(0.0)
            continue
        lo, hi = X.loc[s].copy(), X.loc[s].copy()
        lo[f], hi[f] = edges[k], edges[k + 1]
        eff.append(float(np.mean(predict(hi) - predict(lo))))
    return edges, np.concatenate([[0.0], np.cumsum(eff)])


def knowledge_matrix(ds, designs, cfg, part_eff: pd.DataFrame) -> pd.DataFrame:
    """Para cada variável de relevo: importância por permutação no RF sob kNNDM e sinal do efeito (ALE) em cada
    contexto. Daí o papel sugerido na estrutura do Capítulo 3."""
    cols = ds.cols(*SETS[FULL])
    X, y = ds.df[cols], ds.y
    rng = np.random.default_rng(cfg.seed)
    fitted = []
    base = np.full(len(y), np.nan)
    for tr, te in designs.knndm_splits():
        m = make_model("RF", cfg).fit(X.iloc[tr], y[tr])
        base[te] = m.predict(X.iloc[te])
        fitted.append((m, te))
    r0 = r2(y, base)
    full = make_model("RF", cfg).fit(X, y)
    variables = [(v, "Local") for v in ds.levels["Local"]] + [(v, "Regional") for v in ds.levels["Regional"]] + \
                [("forma", "Formas")]
    rows = []
    for v, lv in variables:
        vc = ds.levels["Formas"] if v == "forma" else [v]
        losses = []
        for _ in range(cfg.n_perm_repeats):
            p = np.full(len(y), np.nan)
            for m, te in fitted:
                Xp = X.iloc[te].copy()
                Xp[vc] = Xp[vc].to_numpy()[rng.permutation(len(te))]
                p[te] = m.predict(Xp)
            losses.append(r0 - r2(y, p))
        signs = {}
        if v == "forma":
            g = part_eff[(part_eff.modelo == "RF") & (part_eff.nivel == "grupo")]
            for ctx in C.CONTEXT_LABELS:
                s = g[g.contexto == ctx].set_index("forma").reindex(C.GROUP_ORDER)["efeito_parcial_gm2"]
                signs[ctx] = spearman([1, 2, 3], s.to_numpy(), min_n=3) if s.notna().all() else np.nan
        else:
            for ctx in C.CONTEXT_LABELS:
                sub = X[(ds.df["contexto"] == ctx).to_numpy()]
                a = ale_1d(full.predict, sub.reset_index(drop=True), v) if len(sub) > 30 else None
                signs[ctx] = spearman(a[0], a[1], min_n=3) if a else np.nan
        sg = np.array([signs[c] for c in C.CONTEXT_LABELS], float)
        if np.mean(losses) <= 0:
            papel = "sem contribuição na transferência"
        elif lv == "Regional":
            papel = "descritor do contexto regional"
        elif np.all(sg >= 0.5) or np.all(sg <= -0.5):
            papel = "efeito comum aos contextos (restrição de forma)"
        elif np.nanmax(sg) >= 0.5 and np.nanmin(sg) <= -0.5:
            papel = "efeito que muda de sinal com o contexto (hierárquico)"
        else:
            papel = "efeito que muda de intensidade com o contexto (hierárquico)"
        rows.append({"variavel": v, "rotulo": C.LABELS.get(v, v), "nivel": C.LEVEL_LABEL[lv],
                     "perda_R2_kNNDM": np.mean(losses), "perda_min": np.min(losses), "perda_max": np.max(losses),
                     **{f"sinal_{c}": signs[c] for c in C.CONTEXT_LABELS}, "papel_no_capitulo_3": papel})
    return pd.DataFrame(rows).sort_values("perda_R2_kNNDM", ascending=False)


# ----------------------------------------------------------------------------------------------
# Síntese das hipóteses
# ----------------------------------------------------------------------------------------------
def synthesis(delta, did, fo_obs, fo_model, hstat, het) -> pd.DataFrame:
    fmt = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}; {hi:+.3f}]"
    rows = []
    d = delta.set_index(["modelo", "conjunto", "referencia"])
    for m in C.MODELS:
        for s, ref, txt in [("Base + Regional", "Base", "contexto regional sobre a base"),
                            ("Base + Regional + Local", "Base + Regional", "atributos locais além do contexto"),
                            ("Base + Regional + Formas", "Base + Regional", "formas além do contexto")]:
            r = d.loc[(m, s, ref)]
            rows.append({"hipotese": "H1.1", "evidencia": f"{C.MODEL_LABEL[m]}, ΔR² kNNDM, {txt}",
                         "observado": fmt(r.dR2_kNNDM, r.dR2_kNNDM_inf, r.dR2_kNNDM_sup),
                         "efeito_presente": bool(r.dR2_kNNDM_inf > 0)})
    for _, r in fo_obs.iterrows():
        rows.append({"hipotese": "H1.2", "evidencia": f"Ordem das formas, {r.variavel}, {r.contexto}",
                     "observado": fmt(r.rho_ordem, r.rho_inf, r.rho_sup), "efeito_presente": bool(r.rho_inf > 0)})
    om = fo_model[(fo_model.medida == "rho_ordem_predita") & (fo_model.contexto == "Todos os contextos")]
    for _, r in om.iterrows():
        rows.append({"hipotese": "H1.2", "evidencia": f"Ordem das formas nas predições kNNDM, {C.MODEL_LABEL[r.modelo]}",
                     "observado": f"{r.valor:+.3f}", "efeito_presente": bool(r.valor >= 0.1)})
    for _, r in hstat.iterrows():
        rows.append({"hipotese": "H1.3", "evidencia": f"H² de Friedman, {r.par} (nula aditiva)",
                     "observado": f"{r.H2:.3f} (p95 nula {r.H2_nula_p95:.3f}; p = {r.p_valor:.3f})",
                     "efeito_presente": bool(r.p_valor < 0.05)})
    for _, r in did.iterrows():
        rows.append({"hipotese": "H1.3", "evidencia": f"Ganho do RF menos ganho do GAM, {r.conjunto} vs contexto",
                     "observado": fmt(r.dif_RF_menos_GAM_kNNDM, r.inf_kNNDM, r.sup_kNNDM),
                     "efeito_presente": bool(r.inf_kNNDM > 0)})
    for _, r in het.iterrows():
        rows.append({"hipotese": "H1.3", "evidencia": "Amplitude do efeito da forma entre contextos (permutação)",
                     "observado": f"{r.valor:.3f} (p95 nula {r.nula_p95:.3f}; p = {r.p_valor:.3f})",
                     "efeito_presente": bool(r.p_valor < 0.05)})
    return pd.DataFrame(rows)
