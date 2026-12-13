"""Análises da Etapa 1: o que o relevo representa nos modelos de COS.

Cada função responde a uma das assinaturas diagnósticas que distinguem as duas leituras do relevo:

    | Teste                                   | Processo local                     | Marcador regional               |
    |-----------------------------------------|------------------------------------|---------------------------------|
    | T1 ablação aditiva por escala           | local/vertente acrescentam ΔR²     | ganho só no regional            |
    | T2 permutação de grupos (kNNDM × 70/30) | importância local persiste na      | regional domina; local só na    |
    |                                         | transferência                      | interpolação                    |
    | T3 substituição (sem clima e posição)   | relevo não substitui o clima       | relevo assume o gradiente       |
    | T4 sinal no resíduo do modelo regional  | resíduo correlaciona com atributos | ρ ≈ 0                           |
    |                                         | locais, também dentro do           |                                 |
    |                                         | compartimento                      |                                 |
    | T5 precisão posicional                  | sinal local aparece nas amostras   | sem diferença entre classes     |
    |                                         | com coordenada fina                |                                 |
    | T6 limite de detecção (sinal injetado)  | — calibra T1 e T4: menor efeito local que o desenho detecta —        |
    | T7 não estacionariedade                 | sinal estável dentro do            | sinais instáveis ou nulos       |
    |                                         | compartimento                      |                                 |
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

from . import config as C
from .modelos import (ClusterBootstrap, fit_predict, make_model, metrics, oof_predictions, paired_delta_oof,
                      paired_delta_repeated, r2, repeated_predictions, summarize_oof, summarize_repeated)


# --------------------------------------------------------------------------------------------------
# Conjuntos de covariáveis
# --------------------------------------------------------------------------------------------------
def feature_sets(ds) -> Dict[str, List[str]]:
    g = ds.groups
    get = lambda *names: [c for n in names for c in g.get(n, [])]
    base = get("Clima", "Solo", "Material de origem", "Vegetação", "Uso da terra")
    loc, hill, reg, pos = get("Relevo local"), get("Relevo de vertente"), get("Relevo regional"), get("Posição")
    clim = get("Clima")
    full = base + loc + hill + reg + pos
    return {
        "Base (sem relevo)": base,
        "Base + local": base + loc,
        "Base + vertente": base + hill,
        "Base + regional": base + reg,
        "Base + regional + local": base + reg + loc,
        "Base + regional + vertente": base + reg + hill,
        "Base + relevo (3 escalas)": base + loc + hill + reg,
        "Completo (+ posição)": full,
        "Só relevo local": loc,
        "Só relevo de vertente": hill,
        "Só relevo regional": reg,
        "Só relevo (3 escalas)": loc + hill + reg,
        "Completo sem clima e posição": [c for c in full if c not in clim + pos],
    }


# Contrastes (conjunto, referência) reportados como ΔR² pareado.
CONTRASTS = [
    ("Base + local", "Base (sem relevo)"),
    ("Base + vertente", "Base (sem relevo)"),
    ("Base + regional", "Base (sem relevo)"),
    ("Base + relevo (3 escalas)", "Base (sem relevo)"),
    ("Base + regional + local", "Base + regional"),          # o local acrescenta algo além do regional?
    ("Base + regional + vertente", "Base + regional"),
    ("Base + relevo (3 escalas)", "Base + regional"),
    ("Completo (+ posição)", "Base + relevo (3 escalas)"),
    ("Completo sem clima e posição", "Completo (+ posição)"),  # substituição
]


# --------------------------------------------------------------------------------------------------
# Subconjuntos (precisão posicional): mesmas dobras kNNDM, partições aleatórias refeitas no subconjunto
# --------------------------------------------------------------------------------------------------
class View:
    """Recorte do conjunto de dados com os desenhos de validação correspondentes."""

    def __init__(self, ds, designs, cfg, mask: Optional[np.ndarray] = None, name: str = "Todas"):
        mask = np.ones(len(ds.df), bool) if mask is None else np.asarray(mask, bool)
        self.name, self.mask = name, mask
        self.df = ds.df.loc[mask].reset_index(drop=True)
        self.y = self.df["y"].to_numpy(float)
        self.unit = pd.factorize(ds.unit[mask])[0]
        folds = designs.knndm_folds[mask]
        self.knndm_splits = [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in np.unique(folds)]
        if mask.all():
            self.random_splits = designs.random_splits
        else:
            gss = GroupShuffleSplit(n_splits=cfg.n_random_reps, test_size=cfg.random_test_size, random_state=cfg.seed)
            self.random_splits = list(gss.split(np.zeros(len(self.y)), groups=self.unit))
        comp = designs.compartment_folds[mask]
        self.comp_splits = [(np.where(comp != k)[0], np.where(comp == k)[0]) for k in np.unique(comp)]
        self.boot = ClusterBootstrap(self.unit, cfg.n_boot, cfg.seed)

    def X(self, cols):
        return self.df[cols]


# --------------------------------------------------------------------------------------------------
# Desempenho dos seis algoritmos (contexto)
# --------------------------------------------------------------------------------------------------
def algorithms(ds, designs, cfg, cols: List[str]):
    v = View(ds, designs, cfg)
    rows, preds = [], {}
    for name in cfg.models:
        oof_k = oof_predictions(name, cfg, v.X(cols), v.y, v.knndm_splits)
        oof_c = oof_predictions(name, cfg, v.X(cols), v.y, v.comp_splits)
        rep = repeated_predictions(name, cfg, v.X(cols), v.y, v.random_splits)
        preds[name] = {"kNNDM": oof_k, "Compartimento de fora": oof_c, "70/30": rep}
        for design, res in [("kNNDM", summarize_oof(v.y, oof_k, v.boot)),
                            ("Compartimento de fora", summarize_oof(v.y, oof_c, v.boot)),
                            ("70/30", summarize_repeated(v.y, rep, v.random_splits))]:
            rows.append({"modelo": name, "validacao": design, **res})
        print(f"{name}: R² kNNDM = {rows[-3]['R2']:.3f}; 70/30 = {rows[-1]['R2']:.3f}")
    return pd.DataFrame(rows), preds


def metrics_by_group(y, pred, labels, boot_n=500, seed=0) -> pd.DataFrame:
    rows = []
    for g, idx in pd.Series(np.arange(len(y))).groupby(np.asarray(labels)):
        idx = idx.to_numpy()
        if len(idx) < 10:
            continue
        m = metrics(y[idx], pred[idx])
        rng = np.random.default_rng(seed)
        b = [np.mean(y[s] - pred[s]) for s in (rng.choice(idx, len(idx)) for _ in range(boot_n))]
        rows.append({"grupo": g, "n": len(idx), **m, "vies_inf": np.percentile(b, 2.5), "vies_sup": np.percentile(b, 97.5)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# T1 — ablação aditiva por escala (e T3, parte do desempenho)
# --------------------------------------------------------------------------------------------------
def ablation(ds, designs, cfg, mask=None, name="Todas", model=None, sets=None, contrasts=CONTRASTS):
    model = model or cfg.ref_model
    v = View(ds, designs, cfg, mask, name)
    sets = sets or feature_sets(ds)
    oof, rep, rows = {}, {}, []
    for s, cols in sets.items():
        oof[s] = oof_predictions(model, cfg, v.X(cols), v.y, v.knndm_splits)
        rep[s] = repeated_predictions(model, cfg, v.X(cols), v.y, v.random_splits)
        a, b = summarize_oof(v.y, oof[s], v.boot), summarize_repeated(v.y, rep[s], v.random_splits)
        rows.append({"subconjunto": name, "conjunto": s, "n_cov": len(cols), "n": len(v.y),
                     **{f"{k}_kNNDM": a[k] for k in ("R2", "R2_inf", "R2_sup", "rho", "MAE")},
                     **{f"{k}_7030": b[k] for k in ("R2", "R2_inf", "R2_sup", "rho", "MAE")}})
    perf = pd.DataFrame(rows)
    drows = []
    for s, ref in contrasts:
        if s not in oof or ref not in oof:
            continue
        dk = paired_delta_oof(v.y, oof[ref], oof[s], v.boot)
        dr = paired_delta_repeated(v.y, rep[ref], rep[s], v.random_splits)
        drows.append({"subconjunto": name, "conjunto": s, "referencia": ref,
                      "dR2_kNNDM": dk[0], "dR2_kNNDM_inf": dk[1], "dR2_kNNDM_sup": dk[2],
                      "dR2_7030": dr[0], "dR2_7030_inf": dr[1], "dR2_7030_sup": dr[2]})
    return perf, pd.DataFrame(drows), oof, v


# --------------------------------------------------------------------------------------------------
# T2 — importância por permutação de grupos: transferência (kNNDM) versus interpolação (70/30)
# --------------------------------------------------------------------------------------------------
def group_permutation(ds, designs, cfg, cols, model=None) -> pd.DataFrame:
    model = model or cfg.ref_model
    v = View(ds, designs, cfg)
    X = v.X(cols)
    groups = {g: [c for c in cols if C.group_of(c) == g] for g in C.GROUP_ORDER}
    groups = {g: c for g, c in groups.items() if c}
    rng = np.random.default_rng(cfg.seed)
    rows = []
    # kNNDM: predições fora da amostra com o grupo embaralhado dentro de cada dobra de teste; perda no R² agrupado.
    fitted = [(fit_predict(model, cfg, X.iloc[tr], v.y[tr], X.iloc[te])[0], te) for tr, te in v.knndm_splits]
    base = np.full(len(v.y), np.nan)
    for m, te in fitted:
        base[te] = np.clip(m.predict(X.iloc[te]), 0, None)
    r2_base = r2(v.y, base)
    for g, gc in groups.items():
        losses = []
        for _ in range(cfg.n_perm_repeats):
            perm = np.full(len(v.y), np.nan)
            for m, te in fitted:
                Xp = X.iloc[te].copy()
                Xp[gc] = Xp[gc].to_numpy()[rng.permutation(len(te))]
                perm[te] = np.clip(m.predict(Xp), 0, None)
            losses.append(r2_base - r2(v.y, perm))
        rows.append({"grupo": g, "validacao": "kNNDM", "perda_R2": np.mean(losses),
                     "inf": np.min(losses), "sup": np.max(losses)})
    # 70/30: perda média entre partições.
    per = {g: [] for g in groups}
    for r, (tr, te) in enumerate(v.random_splits):
        m, p = fit_predict(model, cfg, X.iloc[tr], v.y[tr], X.iloc[te], seed=cfg.seed + r)
        rb = r2(v.y[te], p)
        for g, gc in groups.items():
            l = []
            for _ in range(cfg.n_perm_repeats):
                Xp = X.iloc[te].copy()
                Xp[gc] = Xp[gc].to_numpy()[rng.permutation(len(te))]
                l.append(rb - r2(v.y[te], np.clip(m.predict(Xp), 0, None)))
            per[g].append(np.mean(l))
    for g, l in per.items():
        rows.append({"grupo": g, "validacao": "70/30", "perda_R2": np.mean(l),
                     "inf": np.percentile(l, 2.5), "sup": np.percentile(l, 97.5)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# T3 — substituição: participação no |SHAP| com e sem clima e posição
# --------------------------------------------------------------------------------------------------
def shap_substitution(ds, cfg, sets, model=None):
    import shap
    model = model or cfg.ref_model
    y = ds.df["y"].to_numpy(float)
    shares, feats, mats = [], [], {}
    for s in ("Completo (+ posição)", "Completo sem clima e posição"):
        cols = sets[s]
        m = make_model(model, cfg)
        m.fit(ds.df[cols], y)
        Xi = m.named_steps["imp"].transform(ds.df[cols])
        sv = np.asarray(shap.TreeExplainer(m.named_steps["model"]).shap_values(Xi))
        S = pd.DataFrame(sv, columns=cols)
        mats[s] = (m, S)
        a = S.abs().mean()
        g = a.groupby(lambda c: C.group_of(c)).sum()
        for k, val in (100 * g / g.sum()).items():
            shares.append({"conjunto": s, "grupo": k, "participacao_pct": val})
        for c, val in a.items():
            feats.append({"conjunto": s, "variavel": c, "rotulo": C.label_of(c), "grupo": C.group_of(c),
                          "shap_medio_abs": val})
    feats = pd.DataFrame(feats)
    feats["posto"] = feats.groupby("conjunto")["shap_medio_abs"].rank(ascending=False).astype(int)
    return pd.DataFrame(shares), feats, mats


# --------------------------------------------------------------------------------------------------
# T4 — sinal local remanescente no resíduo do modelo com contexto regional
# --------------------------------------------------------------------------------------------------
def residual_signal(ds, oof_regional, cfg, mask=None, name="Todas") -> pd.DataFrame:
    mask = np.ones(len(ds.df), bool) if mask is None else np.asarray(mask, bool)
    df = ds.df.loc[mask].reset_index(drop=True)
    y, p = df["y"].to_numpy(float), np.asarray(oof_regional)[mask]
    res = np.log1p(y) - np.log1p(p)            # resíduo relativo (log): menos dominado pelos estoques altos
    unit = pd.factorize(ds.unit[mask])[0]
    boot = ClusterBootstrap(unit, cfg.n_boot, cfg.seed)
    comp = df["compartimento"].to_numpy()
    rows = []
    for c in C.TERRAIN_LOCAL + C.TERRAIN_HILLSLOPE:
        if c not in df:
            continue
        x = df[c].to_numpy(float)
        ok = np.isfinite(x)
        xr, rr = x.copy(), res.copy()
        # versão dentro do compartimento: retira a média de cada compartimento das duas variáveis
        for k in np.unique(comp):
            s = comp == k
            xr[s] = x[s] - np.nanmean(x[s])
            rr[s] = res[s] - res[s].mean()
        f = lambda a, b: spearmanr(a, b, nan_policy="omit").statistic
        lo, hi = boot.ci(f, x, res)
        lo_w, hi_w = boot.ci(f, xr, rr)
        rows.append({"subconjunto": name, "variavel": c, "rotulo": C.label_of(c), "escala": C.group_of(c),
                     "n": int(ok.sum()), "rho": f(x, res), "rho_inf": lo, "rho_sup": hi,
                     "rho_dentro_comp": f(xr, rr), "rho_dentro_inf": lo_w, "rho_dentro_sup": hi_w})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# T6 — limite de detecção: efeito catenário sintético de magnitude conhecida
# --------------------------------------------------------------------------------------------------
def catena_index(df: pd.DataFrame) -> np.ndarray:
    """Índice de posição acumuladora: média de z(CTI), −z(declividade) e −z(TPI 3 × 3), padronizada.
    Valores altos = posições côncavas, de baixa declividade e úmidas (acúmulo esperado de COS)."""
    z = lambda s: (s - s.mean()) / s.std()
    c = pd.concat([z(df["cti"]), -z(df["slope"]), -z(df["tpi"])], axis=1).mean(axis=1, skipna=True)
    return ((c - c.mean()) / c.std()).fillna(0).to_numpy()


def detection_limit(ds, designs, cfg, sets, mask=None, name="Todas", model=None) -> pd.DataFrame:
    """Injeta y* = y + δ·DP(y)·índice catenário e mede se a ablação (ΔR² do relevo local + vertente sobre o
    modelo regional, kNNDM) e o teste do resíduo detectam o efeito. O índice é calculado com as covariáveis
    extraídas, então o resultado é o melhor caso: sem erro posicional."""
    model = model or cfg.ref_model
    v = View(ds, designs, cfg, mask, name)
    ci = catena_index(v.df)
    sd = v.y.std()
    reg, full = sets["Base + regional"], sets["Base + relevo (3 escalas)"]
    rows = []
    for d in cfg.injection_deltas:
        ys = np.clip(v.y + d * sd * ci, 0, None)
        o_reg = oof_predictions(model, cfg, v.X(reg), ys, v.knndm_splits)
        o_full = oof_predictions(model, cfg, v.X(full), ys, v.knndm_splits)
        dr2, lo, hi = paired_delta_oof(ys, o_reg, o_full, v.boot)
        res = np.log1p(ys) - np.log1p(o_reg)
        f = lambda a, b: spearmanr(a, b).statistic
        rlo, rhi = v.boot.ci(f, ci, res)
        inj = ys - v.y
        rows.append({"subconjunto": name, "delta_DP": d, "efeito_gm2_por_DP_indice": d * sd,
                     # fração da variância do alvo sintético explicada pelo componente injetado (inclui a covariância
                     # com o estoque real: o índice catenário já se correlaciona com o estoque observado)
                     "var_injetada_pct": 100 * (1 - np.var(ys - inj) / np.var(ys)) if d > 0 else 0.0,
                     "R2_regional": r2(ys, o_reg), "R2_com_local": r2(ys, o_full),
                     "dR2_kNNDM": dr2, "dR2_inf": lo, "dR2_sup": hi, "detecta_ablacao": lo > 0,
                     "rho_residuo": f(ci, res), "rho_inf": rlo, "rho_sup": rhi, "detecta_residuo": rlo > 0})
        print(f"[{name}] δ = {d:.2f} DP: ΔR² = {dr2:.3f} [{lo:.3f}; {hi:.3f}]; ρ resíduo = {rows[-1]['rho_residuo']:.2f}")
    return pd.DataFrame(rows)


def scale_separability(ds, designs, cfg, mask=None, name="Todas", model=None) -> pd.DataFrame:
    """Quanto de cada atributo local e de vertente (e do índice catenário) é previsível pelo relevo regional
    (R² kNNDM de um RF que prevê o atributo a partir das covariáveis do relevo regional). Valores altos significam
    que, nesta amostra e resolução, a escala local não é separável da regional: a ablação 'local além do regional'
    não consegue atribuir a ele um efeito que o regional também representa."""
    model = model or cfg.ref_model
    v = View(ds, designs, cfg, mask, name)
    reg = [c for c in C.TERRAIN_REGIONAL if c in v.df]
    targets = {c: v.df[c].to_numpy(float) for c in C.TERRAIN_LOCAL + C.TERRAIN_HILLSLOPE if c in v.df}
    targets["indice_catenario"] = catena_index(v.df)
    rows = []
    for c, t in targets.items():
        ok = np.isfinite(t)
        if ok.sum() < 50:
            continue
        sp = [(tr[ok[tr]], te[ok[te]]) for tr, te in v.knndm_splits]
        Xr = v.df[reg]
        oof = np.full(len(t), np.nan)
        for tr, te in sp:
            m = make_model(model, cfg)
            m.fit(Xr.iloc[tr], t[tr])
            oof[te] = m.predict(Xr.iloc[te])
        rows.append({"subconjunto": name, "variavel": c, "rotulo": C.label_of(c) if c in C.LABELS else "Índice catenário",
                     "escala": C.group_of(c) if c in C.GROUP_OF else "Índice", "R2_previsto_pelo_regional": r2(t[ok], oof[ok])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# T7 — não estacionariedade: sinal dos atributos de relevo em modelos ajustados dentro de cada compartimento
# --------------------------------------------------------------------------------------------------
def ale_1d(predict, X: pd.DataFrame, f: str, n_bins: int = 10) -> pd.DataFrame:
    x = X[f].to_numpy(float)
    ok = np.isfinite(x)
    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return pd.DataFrame(columns=["x", "ale"])
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    eff, cnt = [], []
    for k in range(len(edges) - 1):
        s = ok & (idx == k)
        if not s.any():
            eff.append(0.0); cnt.append(0); continue
        lo, hi = X.loc[s].copy(), X.loc[s].copy()
        lo[f], hi[f] = edges[k], edges[k + 1]
        eff.append(float(np.mean(predict(hi) - predict(lo)))); cnt.append(int(s.sum()))
    ale = np.concatenate([[0.0], np.cumsum(eff)])
    cnt = np.asarray(cnt)
    ale -= np.sum((ale[:-1] + ale[1:]) / 2 * cnt) / max(cnt.sum(), 1)
    return pd.DataFrame({"x": edges, "ale": ale})


TERRAIN_T7 = ["cti", "slope", "tpi", "curv_min", "curv_max", "hand", "valleydepth", "tpi_1000m", "elevation"]


def compartment_stability(ds, cfg, cols, variables=TERRAIN_T7, model=None) -> pd.DataFrame:
    """Para cada compartimento com n suficiente: B reamostragens bootstrap, um modelo por reamostragem, sinal da
    curva ALE (ρ de Spearman entre x e ALE). Retorna a fração de reamostragens com sinal + e − e a amplitude.
    Sinal estável e de mesmo sentido em todos = efeito comum; estável e oposto = não estacionário;
    instável = sem sinal detectável naquele compartimento."""
    model = model or cfg.ref_model
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for comp, idx in ds.df.groupby("compartimento").groups.items():
        idx = np.asarray(idx)
        if len(idx) < cfg.min_n_compartment or comp == "sem classe":
            continue
        sub = ds.df.loc[idx].reset_index(drop=True)
        store = {v: [] for v in variables if v in cols}
        for b in range(cfg.n_boot_compartment):
            s = rng.choice(len(sub), len(sub), replace=True)
            m = make_model(model, cfg, seed=cfg.seed + b)
            m.fit(sub.loc[s, cols], sub.loc[s, "y"])
            for v in store:
                cur = ale_1d(m.predict, sub[cols], v)
                if len(cur) >= 3:
                    store[v].append((spearmanr(cur["x"], cur["ale"]).statistic, cur["ale"].max() - cur["ale"].min()))
        for v, vals in store.items():
            if not vals:
                continue
            rho = np.array([a for a, _ in vals]); amp = np.array([b for _, b in vals])
            rows.append({"compartimento": comp, "n": len(idx), "variavel": v, "rotulo": C.label_of(v),
                         "escala": C.group_of(v), "frac_positivo": np.mean(rho >= 0.5),
                         "frac_negativo": np.mean(rho <= -0.5), "amplitude_mediana_gm2": np.median(amp)})
        print(f"T7: {comp} (n = {len(idx)}) pronto")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# Diagnóstico espacial dos resíduos: Moran e dissimilaridade (AOA)
# --------------------------------------------------------------------------------------------------
def morans_i(values, xy, k=8, n_perm=999, seed=0) -> Tuple[float, float]:
    from sklearn.neighbors import NearestNeighbors
    z = np.asarray(values, float) - np.mean(values)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    I = lambda zz: (len(zz) / (len(zz) * k)) * np.sum(zz[:, None] * zz[nn]) / np.sum(zz ** 2)
    obs = I(z)
    rng = np.random.default_rng(seed)
    perm = np.array([I(rng.permutation(z)) for _ in range(n_perm)])
    return obs, (np.sum(perm >= obs) + 1) / (n_perm + 1)


class AOA:
    """Índice de dissimilaridade (Meyer e Pebesma, 2021), com pesos = |SHAP| médio das covariáveis."""

    def __init__(self, X: pd.DataFrame, weights: pd.Series, folds: np.ndarray):
        from scipy.spatial.distance import pdist
        from sklearn.neighbors import NearestNeighbors
        self.cols = list(X.columns)
        self.med = X.median()
        Xf = X.fillna(self.med)
        self.mu, self.sd = Xf.mean(), Xf.std(ddof=0).replace(0, 1)
        w = weights.reindex(self.cols).fillna(0)
        self.w = (w / w.sum()).to_numpy()
        T = self._scale(Xf)
        self.dbar = pdist(T).mean()
        di = np.empty(len(T))
        for f in np.unique(folds):
            te, tr = folds == f, folds != f
            di[te] = NearestNeighbors(n_neighbors=1).fit(T[tr]).kneighbors(T[te])[0][:, 0] / self.dbar
        self.di_cv = di
        q1, q3 = np.percentile(di, [25, 75])
        self.threshold = di[di <= q3 + 1.5 * (q3 - q1)].max()
        self.nn = NearestNeighbors(n_neighbors=1).fit(T)

    def _scale(self, X):
        return ((X[self.cols].fillna(self.med) - self.mu) / self.sd).to_numpy() * self.w

    def di(self, X):
        return self.nn.kneighbors(self._scale(X))[0][:, 0] / self.dbar
