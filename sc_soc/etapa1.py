"""Análises do Capítulo 2 (Etapa 1). Uma função por hipótese.

H1.1 Escala ...... ablação aditiva por nível de representação do relevo, nas estruturas aditiva (GAM) e interativa
                   (RF), sob transferência (kNNDM) e interpolação (partições aleatórias por pixel).
H1.2 Formas ...... ordem dispersora < transição < acumuladora no estoque observado dentro de cada contexto regional,
                   e se os modelos reproduzem essa ordem (predições fora da amostra e efeito parcial da forma).
H1.3 Interação ... (a) estatística H de Friedman entre forma e contexto regional no RF, comparada com uma
                   distribuição nula aditiva; (b) diferença entre o ganho do relevo no RF e no GAM; (c) resíduo do
                   modelo sem formas por forma e contexto.
                   (d) principal: boosting aditivo contra boosting com interação dirigida (mesma família).
Lentes ........... quatro estruturas como suposições diferentes sobre a paisagem: o que cada uma aprende, se a
                   relação é estável entre dobras e se concorda entre estruturas. Daí o papel no Capítulo 3.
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
def cart_description(ds, cfg, designs=None, n_boot=200):
    """Árvore rasa com todos os perfis e sua estabilidade: em reamostragens por pixel e nas dobras kNNDM, com que
    frequência cada variável abre a árvore (raiz) ou aparece até a profundidade 2, e onde fica o limiar da raiz."""
    from sklearn.tree import export_text
    cols = ds.cols(*SETS[FULL])
    X, y = ds.df[cols].reset_index(drop=True), ds.y
    m = make_model("CART", cfg).fit(X, y)
    text = export_text(m.named_steps["model"], feature_names=cols, decimals=1)
    level_of = {c: lv for lv, cs in ds.levels.items() for c in cs}
    rng = np.random.default_rng(cfg.seed)
    members = pd.Series(np.arange(len(y))).groupby(ds.unit).apply(np.asarray).tolist()
    samples = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(n_boot)]
    if designs is not None:
        samples += [tr for tr, _ in designs.knndm_splits()]
    roots, upto2 = [], []
    for sidx in samples:
        t = make_model("CART", cfg).fit(X.iloc[sidx], y[sidx]).named_steps["model"].tree_
        if t.feature[0] < 0:
            continue
        roots.append((cols[t.feature[0]], t.threshold[0]))
        kids = [t.children_left[0], t.children_right[0]]
        upto2 += [cols[t.feature[0]]] + [cols[t.feature[k]] for k in kids if t.feature[k] >= 0]
    r = pd.DataFrame(roots, columns=["variavel", "limiar"])
    out = (r.groupby("variavel")["limiar"].agg(freq_raiz="size", limiar_mediana="median",
                                               limiar_p25=lambda v: v.quantile(.25), limiar_p75=lambda v: v.quantile(.75))
           .reset_index())
    out["freq_raiz"] = out["freq_raiz"] / len(r)
    f2 = pd.Series(upto2).value_counts().div(len(r)).rename("freq_ate_prof_2").rename_axis("variavel").reset_index()
    out = f2.merge(out, on="variavel", how="left").fillna({"freq_raiz": 0.0})
    out.insert(1, "nivel", out["variavel"].map(lambda c: C.LEVEL_LABEL.get(level_of.get(c, ""), level_of.get(c, ""))))
    out["n_reamostragens"] = len(r)
    return m, text, out.sort_values(["freq_raiz", "freq_ate_prof_2"], ascending=False)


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


# ----------------------------------------------------------------------------------------------
# Lentes: o que cada estrutura aprende da relação entre relevo e COS
# ----------------------------------------------------------------------------------------------
def _fold_fits(name, cfg, X, y, splits):
    fits, oof = [], np.full(len(y), np.nan)
    for tr, te in splits:
        m = make_model(name, cfg).fit(X.iloc[tr], y[tr])
        oof[te] = np.clip(m.predict(X.iloc[te]), 0, None)
        fits.append((m, te))
    return fits, oof


def _perm_loss(fits, X, y, p0, cols, reps, rng, boot):
    """Perda de R² sob kNNDM ao permutar juntas as colunas `cols` dentro de cada dobra de teste. IC por bootstrap
    de pixels sobre as predições (permutações repetidas `reps` vezes)."""
    P = np.full((len(y), reps), np.nan)
    for m, te in fits:
        blocks = []
        for _ in range(reps):
            Xp = X.iloc[te].copy()
            Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(te))]
            blocks.append(Xp)
        P[te] = np.clip(m.predict(pd.concat(blocks, ignore_index=True)), 0, None).reshape(reps, len(te)).T
    fn = lambda yy, a, B: r2(yy, a) - np.mean([r2(yy, B[:, k]) for k in range(B.shape[1])])
    lo, hi = boot.ci(fn, y, p0, P)
    return fn(y, p0, P), lo, hi


def _ale_batch(predict, X: pd.DataFrame, f: str, edges: np.ndarray) -> np.ndarray:
    """ALE de primeira ordem com limites fixos (comparáveis entre dobras e estruturas), centrado na média dos
    perfis. Uma única chamada de predição por variável."""
    x = X[f].to_numpy(float)
    ok = np.isfinite(x)
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    lo, hi, who = [], [], []
    for k in range(len(edges) - 1):
        s = np.where(ok & (idx == k))[0]
        if len(s) == 0:
            continue
        a, b = X.iloc[s].copy(), X.iloc[s].copy()
        a[f], b[f] = edges[k], edges[k + 1]
        lo.append(a), hi.append(b), who.append(np.full(len(s), k))
    who = np.concatenate(who)
    pr = predict(pd.concat(lo + hi, ignore_index=True))
    d = pr[len(who):] - pr[:len(who)]
    eff = np.array([d[who == k].mean() if (who == k).any() else 0.0 for k in range(len(edges) - 1)])
    curve = np.concatenate([[0.0], np.cumsum(eff)])
    # centra pela média dos perfis (valor do ALE interpolado em cada perfil)
    return curve - np.interp(x[ok], edges, curve).mean()


def _form_effect(predict, X: pd.DataFrame, fcols, freq) -> np.ndarray:
    """Efeito parcial dos três grupos funcionais (média das classes ponderada pela frequência), centrado."""
    blocks = []
    for k in C.CLASS_ORDER:
        Z = X.copy()
        Z[fcols] = 0.0
        Z[f"forma__{k}"] = 1.0
        blocks.append(Z)
    pr = predict(pd.concat(blocks, ignore_index=True)).reshape(len(C.CLASS_ORDER), len(X)).mean(axis=1)
    cls = dict(zip(C.CLASS_ORDER, pr))
    out = []
    for g in C.GROUP_ORDER:
        ks = [k for k in C.CLASS_ORDER if C.LANDFORM_GROUP[k] == g]
        w = np.array([freq.get(k, 0) for k in ks], float)
        w = w / w.sum() if w.sum() else np.ones(len(ks)) / len(ks)
        out.append(float(np.dot(w, [cls[k] for k in ks])))
    out = np.array(out)
    return out - out.mean()


def _sign(rho, thr=0.5):
    return 0 if not np.isfinite(rho) or abs(rho) < thr else int(np.sign(rho))


def _papel(lv, loss_inf, sg_ctx):
    sg = np.array(sg_ctx, float)
    if not loss_inf > 0:
        return "sem contribuição na transferência"
    if lv == "Regional":
        return "descritor do contexto regional"
    if np.all(sg >= 0.5) or np.all(sg <= -0.5):
        return "efeito comum aos contextos (restrição de forma)"
    if np.nanmax(sg) >= 0.5 and np.nanmin(sg) <= -0.5:
        return "efeito que muda de sinal com o contexto (hierárquico)"
    return "efeito que muda de intensidade com o contexto (hierárquico)"


def lenses(ds, designs, cfg, oof_ablation: Optional[dict] = None, n_bins: int = 8) -> Dict[str, pd.DataFrame]:
    """Quatro estruturas (aditiva, por limiares, interativa livre e interativa dirigida) ajustadas ao mesmo
    conjunto completo e às mesmas dobras kNNDM. Para cada uma: credibilidade (ganho do relevo sobre a base),
    importância por nível e por variável (permutação sob kNNDM, IC por pixel), curva ALE em cada dobra (forma e
    estabilidade do sinal) e sinal por contexto. Depois, a concordância entre estruturas por variável."""
    cols = ds.cols(*SETS[FULL])
    X, y = ds.df[cols].reset_index(drop=True), ds.y
    splits = designs.knndm_splits()
    boot = ClusterBootstrap(ds.unit, cfg.n_boot, cfg.seed)
    fcols = ds.levels["Formas"]
    freq = ds.df["forma"].value_counts().to_dict()
    numeric = [(v, "Local") for v in ds.levels["Local"]] + [(v, "Regional") for v in ds.levels["Regional"]]
    edges = {v: np.unique(np.nanquantile(X[v].to_numpy(float), np.linspace(0, 1, n_bins + 1))) for v, _ in numeric}
    numeric = [(v, lv) for v, lv in numeric if len(edges[v]) >= 3]
    variables = numeric + [("forma", "Formas")]
    ctx = ds.df["contexto"].to_numpy(object)
    rng = np.random.default_rng(cfg.seed)
    cred, levels, matrix, curves = [], [], [], []
    for S in C.LENSES:
        print(f"Lentes: {C.MODEL_LABEL[S]}")
        fits, p0 = _fold_fits(S, cfg, X, y, splits)
        if oof_ablation and (S, "Base") in oof_ablation:
            pb = oof_ablation[(S, "Base")]
        else:
            pb = oof_predictions(S, cfg, ds.df[ds.cols("Base")].reset_index(drop=True), y, splits)
        d = delta_oof(y, pb, p0, boot)
        cred.append({"estrutura": S, "rotulo": C.MODEL_LABEL[S], "suposicao": C.LENS_ASSUMPTION[S],
                     "R2_base_kNNDM": r2(y, pb), "R2_relevo_kNNDM": r2(y, p0), "dR2_relevo": d[0],
                     "dR2_inf": d[1], "dR2_sup": d[2], "credivel": bool(d[1] > 0)})
        for lv in ("Local", "Formas", "Regional"):
            v, lo, hi = _perm_loss(fits, X, y, p0, ds.levels[lv], cfg.n_perm_repeats, rng, boot)
            levels.append({"estrutura": S, "nivel": C.LEVEL_LABEL[lv], "perda_R2_kNNDM": v, "inf": lo, "sup": hi})
        full = make_model(S, cfg).fit(X, y)
        for v, lv in variables:
            vc = fcols if v == "forma" else [v]
            loss, lo, hi = _perm_loss(fits, X, y, p0, vc, cfg.n_perm_repeats, rng, boot)
            if v == "forma":
                xs = np.arange(1, 4, dtype=float)
                fc = np.array([_form_effect(m.predict, X, fcols, freq) for m, _ in fits])
                ctx_curves = {c: _form_effect(full.predict, X[ctx == c].reset_index(drop=True), fcols, freq)
                              for c in C.CONTEXT_LABELS if (ctx == c).sum() > 30}
            else:
                xs = edges[v]
                fc = np.array([_ale_batch(m.predict, X, v, xs) for m, _ in fits])
                ctx_curves = {}
                for c in C.CONTEXT_LABELS:
                    sub = X[ctx == c].reset_index(drop=True)
                    if len(sub) > 30:
                        e = np.unique(np.nanquantile(sub[v].to_numpy(float), np.linspace(0, 1, n_bins + 1)))
                        ctx_curves[c] = (e, _ale_batch(full.predict, sub, v, e)) if len(e) >= 3 else None
            med = np.median(fc, axis=0)
            rho_med = spearman(xs, med, min_n=3)
            fold_signs = np.array([_sign(spearman(xs, c, min_n=3)) for c in fc])
            s_med = _sign(rho_med)
            estab = float(np.mean(fold_signs == s_med)) if s_med != 0 else float(np.mean(fold_signs == 0))
            sg_ctx = []
            for c in C.CONTEXT_LABELS:
                cc = ctx_curves.get(c)
                if cc is None:
                    sg_ctx.append(np.nan)
                elif v == "forma":
                    sg_ctx.append(spearman(xs, cc, min_n=3))
                else:
                    sg_ctx.append(spearman(cc[0], cc[1], min_n=3))
            matrix.append({"estrutura": S, "variavel": v, "rotulo": C.LABELS.get(v, v), "nivel": C.LEVEL_LABEL[lv],
                           "perda_R2_kNNDM": loss, "perda_inf": lo, "perda_sup": hi, "rho_curva": rho_med,
                           "sinal": s_med, "estabilidade_sinal": estab,
                           "amplitude_gm2": float(med.max() - med.min()),
                           **{f"sinal_{c}": sg for c, sg in zip(C.CONTEXT_LABELS, sg_ctx)},
                           "papel": _papel(lv, lo, sg_ctx)})
            xvals = X[v].to_numpy(float) if v != "forma" else None
            for i, xv in enumerate(xs):
                pct = float(np.nanmean(xvals <= xv) * 100) if xvals is not None else np.nan
                curves.append({"estrutura": S, "variavel": v, "x": xv, "percentil": pct, "mediana": med[i],
                               "p10": np.percentile(fc[:, i], 10), "p90": np.percentile(fc[:, i], 90)})
    matrix = pd.DataFrame(matrix)
    curves = pd.DataFrame(curves)
    conc = concordance(matrix, curves, pd.DataFrame(cred))
    return {"credibilidade": pd.DataFrame(cred), "niveis": pd.DataFrame(levels), "matriz": matrix,
            "concordancia": conc, "curvas": curves}


def concordance(matrix: pd.DataFrame, curves: pd.DataFrame, cred: pd.DataFrame) -> pd.DataFrame:
    """Por variável: sinal aprendido por cada estrutura, correlação média entre as curvas medianas e a leitura.
    Só contam como evidência as estruturas em que a variável reduz o erro na transferência (IC da perda > 0)."""
    sym = {1: "+", -1: "−", 0: "0"}
    rows = []
    for v, g in matrix.groupby("variavel", sort=False):
        g = g.set_index("estrutura").reindex(C.LENSES)
        informative = g.index[g["perda_inf"] > 0].tolist()
        cv = curves[curves.variavel == v].pivot(index="x", columns="estrutura", values="mediana")
        cv = cv[[s for s in C.LENSES if s in cv.columns]]
        rs = [np.corrcoef(cv[a], cv[b])[0, 1] for i, a in enumerate(cv.columns) for b in cv.columns[i + 1:]
              if cv[a].std() > 0 and cv[b].std() > 0]
        sig = g["sinal"].astype(int)
        nz = sig[sig != 0]
        if not informative:
            leitura = "sem sinal na transferência em nenhuma estrutura"
        elif len(nz) == len(sig) and nz.nunique() == 1:
            leitura = "relação robusta às estruturas"
        elif nz.nunique() > 1:
            leitura = "relação dependente da estrutura (sinais opostos)"
        else:
            leitura = "concordância parcial (parte das estruturas sem tendência)"
        rows.append({"variavel": v, "rotulo": g["rotulo"].dropna().iloc[0], "nivel": g["nivel"].dropna().iloc[0],
                     **{f"sinal_{s}": sym[int(sig[s])] for s in C.LENSES},
                     "estruturas_informativas": ", ".join(C.MODEL_LABEL[s] for s in informative) or "nenhuma",
                     "perda_media_R2": float(g["perda_R2_kNNDM"].mean()),
                     "r_medio_entre_curvas": float(np.mean(rs)) if rs else np.nan, "leitura": leitura})
    return pd.DataFrame(rows).sort_values("perda_media_R2", ascending=False)


def boosting_interaction(ds, designs, cfg) -> pd.DataFrame:
    """H1.3 com uma única família de modelo: boosting aditivo, com interação dirigida (relevo local e forma ×
    contexto regional) e irrestrito, com a mesma configuração. Diferenças pareadas sob kNNDM e aleatória."""
    cols = ds.cols(*SETS[FULL])
    X, y = ds.df[cols], ds.y
    knn, rnd = designs.knndm_splits(), designs.random_splits
    boot = ClusterBootstrap(ds.unit, cfg.n_boot, cfg.seed)
    oof = {m: oof_predictions(m, cfg, X, y, knn) for m in C.GBM_VARIANTS}
    rep = {m: repeated_predictions(m, cfg, X, y, rnd) for m in C.GBM_VARIANTS}
    rows = []
    for m in C.GBM_VARIANTS:
        a, b = summarize_oof(y, oof[m], boot), summarize_repeated(y, rep[m], rnd)
        rows.append({"comparacao": C.MODEL_LABEL[m], "tipo": "desempenho", "valor_kNNDM": a["R2"],
                     "inf_kNNDM": a["R2_inf"], "sup_kNNDM": a["R2_sup"], "valor_aleatoria": b["R2"],
                     "inf_aleatoria": b["R2_inf"], "sup_aleatoria": b["R2_sup"]})
        print(f"H1.3 {C.MODEL_LABEL[m]:32s} R² kNNDM {a['R2']:.3f} | aleatória {b['R2']:.3f}")
    for hi_, lo_, txt in [("GBM_restrito", "GBM_aditivo", "interação dirigida menos aditivo"),
                          ("GBM_livre", "GBM_restrito", "irrestrito menos interação dirigida"),
                          ("GBM_livre", "GBM_aditivo", "irrestrito menos aditivo")]:
        dk = delta_oof(y, oof[lo_], oof[hi_], boot)
        dr = delta_repeated(y, rep[lo_], rep[hi_], rnd)
        rows.append({"comparacao": txt, "tipo": "ΔR²", "valor_kNNDM": dk[0], "inf_kNNDM": dk[1], "sup_kNNDM": dk[2],
                     "valor_aleatoria": dr[0], "inf_aleatoria": dr[1], "sup_aleatoria": dr[2]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Síntese das hipóteses
# ----------------------------------------------------------------------------------------------
def synthesis(delta, did, fo_obs, fo_model, hstat, het, gbm=None) -> pd.DataFrame:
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
    if gbm is not None:
        for _, r in gbm[gbm.tipo == "ΔR²"].iterrows():
            rows.append({"hipotese": "H1.3", "evidencia": f"Boosting, ΔR² kNNDM, {r.comparacao}",
                         "observado": fmt(r.valor_kNNDM, r.inf_kNNDM, r.sup_kNNDM),
                         "efeito_presente": bool(r.inf_kNNDM > 0)})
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
