"""Figuras do Capítulo 2. Largura de página (7,2 pol.), fontes de 9, 8 e 7 pt, cores seguras para daltonismo
e grupos distinguíveis também por marcador."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

W = 7.2
GREY = "#6B6B6B"
MODEL_STYLE = {"GAM": ("#E69F00", "s"), "RF": ("#0072B2", "o"), "CART": ("#CC79A7", "D"),
               "GBM_restrito": ("#009E73", "^")}
LENS_DASH = {"GAM": "-", "CART": (0, (1, 1.2)), "RF": "-", "GBM_restrito": (0, (4, 1.5))}
DESIGN_FILL = {"kNNDM": True, "aleatoria": False}
GROUP_COLOR = {"Dispersora": "#D55E00", "Transição": "#999999", "Acumuladora": "#009E73"}
GROUP_MARK = {"Dispersora": "v", "Transição": "o", "Acumuladora": "^"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "axes.linewidth": 0.8})


def save(fig, cfg, stem):
    fig.savefig(cfg.out / "figuras" / f"{stem}.png")
    plt.close(fig)
    print(f"Figura salva: {stem}.png")


def titled(ax, s, text, **kw):
    """Título com a letra do painel na mesma linha, à esquerda (evita sobreposição com rótulos longos)."""
    ax.set_title(f"$\\bf{{{s}}}$   {text}", loc="left", **kw)


def letter(ax, s):
    ax.text(-0.12, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def harmonization(rep, cfg):
    # Methods: fig01_harmonizacao_alvo.png
    # 1. Perfis com estoque acumulado em d < 30 cm e em 30 cm no mesmo perfil.
    # 2. (a) razão S30/Sd por profundidade de origem e a curva (30/d)^b, b = mediana dos perfis.
    # 3. (b) S30 extrapolado de Sd por validação cruzada agrupada por perfil (10 dobras) contra S30 medido.
    from .alvo import validate_power_law
    style()
    p = rep["pares"]
    _, _, pred = validate_power_law(p, cfg)
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.0))
    rng = np.random.default_rng(0)
    ax[0].scatter(p[cfg.depth] + rng.uniform(-.3, .3, len(p)), p["razao"], s=6, alpha=.35, color=GREY, lw=0)
    d = np.linspace(p[cfg.depth].min(), 30, 100)
    ax[0].plot(d, (30 / d) ** rep["b"], color="#0072B2", lw=1.8, label=f"(30/d)^b, b = {rep['b']:.2f}")
    ax[0].set(xlabel="Profundidade de origem d (cm)", ylabel="Razão S₃₀ / S_d",
              title="Estoque acumulado segue uma lei de potência")
    ax[0].legend(loc="upper right")
    lim = [0, np.nanpercentile(p["S30"], 99.5) * 1.05]
    ax[1].scatter(p["S30"], pred, s=6, alpha=.4, color="#0072B2", lw=0)
    ax[1].plot(lim, lim, color=GREY, lw=1, ls="--")
    v = rep["validacao"].iloc[0]
    ax[1].text(0.04, 0.96, f"R² = {v['R2']:.2f}\nerro relativo mediano {v['erro_rel_mediano_pct']:.1f} %\n"
               f"n = {int(v['n_pares'])} pares", transform=ax[1].transAxes, va="top", fontsize=8)
    ax[1].set(xlim=lim, ylim=lim, xlabel="S₃₀ medido (g m⁻²)", ylabel="S₃₀ extrapolado (g m⁻²)",
              title="Extrapolação validada nos perfis completos")
    for a, s in zip(ax, "ab"):
        letter(a, s)
    fig.tight_layout()
    save(fig, cfg, "fig01_harmonizacao_alvo")


def distances(designs, cfg):
    # Methods: fig02_distancias_validacao.png
    # 1. Distância de cada ponto de predição à amostra mais próxima (uso do mapa).
    # 2. Distância de cada amostra de teste à de treino mais próxima em cada desenho (unidade, pixel de 90 m).
    style()
    fig, ax = plt.subplots(figsize=(W / 2, 2.8))
    st = {"Predição → amostras (uso do mapa)": ("black", "-", 2.2), "Partição aleatória": ("#E69F00", "--", 1.4),
          "kNNDM": ("#0072B2", "-", 1.6), "Contexto de fora": ("#009E73", "-.", 1.4)}
    for k, v in designs.distances.items():
        s = np.sort(v) / 1000
        c, ls, lw = st[k]
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=c, ls=ls, lw=lw, label=k)
    ax.set_xscale("symlog", linthresh=1)
    ax.set(xlabel="Distância ao vizinho de treino (km)", ylabel="Proporção acumulada",
           title="kNNDM reproduz as distâncias de uso do mapa")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, cfg, "fig02_distancias_validacao")


def ablation(delta, cfg):
    # Methods: fig03_ablacao_niveis.png
    # 1. GAM e RF ajustados com conjuntos aninhados de covariáveis (base e níveis de relevo), mesmas dobras.
    # 2. ΔR² = R²(conjunto) − R²(referência). kNNDM, IC 95 % por bootstrap pareado de pixels.
    # 3. Partições aleatórias, percentis 2,5 e 97,5 das diferenças pareadas entre 20 partições.
    style()
    d = delta.copy()
    labs = (d["conjunto"] + "  vs  " + d["referencia"]).unique().tolist()
    fig, axes = plt.subplots(1, 2, figsize=(W, 0.33 * len(labs) + 1.2), sharey=True)
    for ax, des, tit in zip(axes, ["kNNDM", "aleatoria"], ["Transferência (kNNDM)", "Interpolação (aleatória)"]):
        for j, m in enumerate(C.MODELS):
            s = d[d.modelo == m].assign(lab=lambda x: x.conjunto + "  vs  " + x.referencia).set_index("lab").reindex(labs)
            yy = np.arange(len(labs)) + (j - 0.5) * 0.3
            c, mk = MODEL_STYLE[m]
            ax.errorbar(s[f"dR2_{des}"], yy, xerr=[s[f"dR2_{des}"] - s[f"dR2_{des}_inf"], s[f"dR2_{des}_sup"] - s[f"dR2_{des}"]],
                        fmt=mk, color=c, ms=4, capsize=2, lw=1, label=C.MODEL_LABEL[m])
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set(xlabel="ΔR²", title=tit)
    axes[0].set_yticks(range(len(labs)), labs)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.6, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, cfg, "fig03_ablacao_niveis")


def forms(meds, part, cfg):
    # Methods: fig04_formas_contexto.png
    # 1. (a) Estoque mediano observado por grupo funcional de forma em cada tercil da escala da rugosidade.
    # 2. (b, c) Efeito parcial da forma: predição média ao atribuir a mesma classe a todos os perfis do contexto,
    #    agregada por grupo (média ponderada pela frequência das classes), GAM e RF ajustados com todos os perfis.
    style()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.7), sharey=True)
    x = np.arange(len(C.CONTEXT_LABELS))
    g = meds[meds.nivel == "grupo"]
    for i, grp in enumerate(C.GROUP_ORDER):
        s = g[g.forma == grp].set_index("contexto").reindex(C.CONTEXT_LABELS)
        axes[0].errorbar(x + (i - 1) * 0.15, s["mediana"], yerr=[s["mediana"] - s["q25"], s["q75"] - s["mediana"]],
                         fmt=GROUP_MARK[grp], color=GROUP_COLOR[grp], ms=5, capsize=2, lw=1, label=grp)
    axes[0].set(title="Observado (mediana e quartis)", ylabel="Estoque de COS 0 a 30 cm (g m⁻²)")
    for ax, m in zip(axes[1:], C.MODELS):
        p = part[(part.modelo == m) & (part.nivel == "grupo")]
        for i, grp in enumerate(C.GROUP_ORDER):
            s = p[p.forma == grp].set_index("contexto").reindex(C.CONTEXT_LABELS)
            ax.plot(x + (i - 1) * 0.15, s["efeito_parcial_gm2"], GROUP_MARK[grp], color=GROUP_COLOR[grp], ms=6)
        ax.set(title=f"Efeito parcial, {C.MODEL_LABEL[m]}")
    for ax, s in zip(axes, "abc"):
        ax.set_xticks(x, ["Fina", "Intermediária", "Ampla"])
        ax.set_xlabel("Escala da rugosidade")
        letter(ax, s)
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout(w_pad=2.5)
    save(fig, cfg, "fig04_formas_contexto")


def interaction(hstat, resid, gbm, cfg):
    # Methods: fig05_interacao_contexto.png
    # 1. (a) Boosting de gradiente com a mesma configuração em três variantes: aditivo, com interação dirigida (forma,
    #    CTI e declividade × escala da rugosidade) e irrestrito. ΔR² pareado; kNNDM com IC 95 % por bootstrap de
    #    pixels, partições aleatórias com percentis 2,5 e 97,5 entre partições.
    # 2. (b) H² de Friedman entre cada variável e a escala da rugosidade no RF (ponto) e faixa até o p95 da
    #    distribuição nula aditiva (GAM + resíduos permutados, RF reajustado).
    # 3. (c) Resíduo relativo médio do RF sem formas, log(1 + obs) − log(1 + pred), por grupo e contexto, IC 95 %.
    style()
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.1), gridspec_kw={"width_ratios": [1.15, 0.8, 1.1]})
    g = gbm[gbm.tipo == "ΔR²"].reset_index(drop=True)
    yy = np.arange(len(g))
    for j, (des, fill, lab) in enumerate([("kNNDM", True, "Transferência (kNNDM)"),
                                          ("aleatoria", False, "Interpolação (aleatória)")]):
        v = g[f"valor_{des}"]
        axes[0].errorbar(v, yy + (j - 0.5) * 0.28, xerr=[v - g[f"inf_{des}"], g[f"sup_{des}"] - v], fmt="o",
                         color="#009E73", mfc="#009E73" if fill else "white", ms=5, capsize=2, lw=1, label=lab)
    axes[0].axvline(0, color=GREY, lw=0.8)
    axes[0].set_yticks(yy, [t.replace(" menos ", "\nmenos ").capitalize() for t in g["comparacao"]])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("ΔR²")
    titled(axes[0], "a", "Boosting, muda só a interação")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7)
    yy = np.arange(len(hstat))
    axes[1].hlines(yy, 0, hstat["H2_nula_p95"], color="#BBBBBB", lw=6, label="nula aditiva, até p95")
    axes[1].plot(hstat["H2"], yy, "o", color="#0072B2", ms=6, label="observado (RF)")
    short = {"forma": "Forma", "cti": "CTI", "slope": "Declividade"}
    axes[1].set_yticks(yy, [short.get(v, v) for v in hstat["variavel"]])
    axes[1].invert_yaxis()
    axes[1].xaxis.set_major_locator(MaxNLocator(3))
    axes[1].set_xlabel("H² com a escala da rugosidade")
    titled(axes[1], "b", "Interação no RF")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7)
    x = np.arange(len(C.CONTEXT_LABELS))
    for i, grp in enumerate(C.GROUP_ORDER):
        s = resid[resid.forma == grp].set_index("contexto").reindex(C.CONTEXT_LABELS)
        axes[2].errorbar(x + (i - 1) * 0.15, s["residuo_medio_log"], yerr=[s["residuo_medio_log"] - s["inf"],
                         s["sup"] - s["residuo_medio_log"]], fmt=GROUP_MARK[grp], color=GROUP_COLOR[grp], ms=5,
                         capsize=2, lw=1, label=grp)
    axes[2].axhline(0, color=GREY, lw=0.8)
    axes[2].set_xticks(x, ["Fina", "Interm.", "Ampla"])
    axes[2].set(xlabel="Escala da rugosidade", ylabel="Resíduo relativo médio\n(> 0, modelo subestima)")
    titled(axes[2], "c", "Resíduo do RF sem formas")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=7, handletextpad=0.2,
                   columnspacing=0.8)
    fig.tight_layout(w_pad=1.2)
    save(fig, cfg, "fig05_interacao_contexto")


def cart(model, cols, cfg):
    # Methods: fig06_arvore_descritiva.png
    # 1. Árvore de regressão de profundidade 3 (mínimo de 30 perfis por folha) com o conjunto completo.
    from sklearn.tree import plot_tree
    style()
    fig, ax = plt.subplots(figsize=(W, 3.6))
    names = [C.LABELS.get(c, c.replace("forma__", "Forma ").replace("lulc__", "Uso ")) for c in cols]
    plot_tree(model.named_steps["model"], feature_names=names, filled=True, impurity=False, precision=0,
              fontsize=6, ax=ax, rounded=True)
    ax.set_title("Regras descritivas de uma árvore rasa")
    save(fig, cfg, "fig06_arvore_descritiva")


def _raster(out, values, spacing=1000.0):
    col = np.round((out["x_m"] - out["x_m"].min()) / spacing).astype(int).to_numpy()
    row = np.round((out["y_m"].max() - out["y_m"]) / spacing).astype(int).to_numpy()
    a = np.full((row.max() + 1, col.max() + 1), np.nan)
    a[row, col] = values
    ext = [out["x_m"].min() - spacing / 2, out["x_m"].max() + spacing / 2,
           out["y_m"].min() - spacing / 2, out["y_m"].max() + spacing / 2]
    return a, ext


def maps(out, resumo, ds, cfg):
    # Methods: fig07_mapas.png
    # 1. Modelo de maior R² sob kNNDM (t03) ajustado com todos os perfis e aplicado à grade do script 03 (pontos a 1 km).
    # 2. (a) Estoque de COS de 0 a 30 cm predito; vegetação e uso da terra do ano do mapa (MAP_YEAR do script 01).
    # 3. (b) Área de aplicabilidade (Meyer e Pebesma, 2021): DI com pesos da importância por permutação, limiar das dobras kNNDM.
    # 4. (c) Contexto regional: tercis da escala da rugosidade (Geomorpho90m) na grade; perfis em preto.
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    style()
    r = resumo.iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.1))
    v = out["estoque_030_gm2"].to_numpy(float)
    a, ext = _raster(out, v)
    im = axes[0].imshow(a, extent=ext, cmap="YlOrBr", vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98),
                        interpolation="nearest")
    cax = axes[0].inset_axes([0.05, -0.08, 0.9, 0.04])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("g m⁻² (0 a 30 cm)", fontsize=7)
    axes[0].set_title(f"Estoque predito, {C.MODEL_LABEL[r['modelo']]}")
    a, _ = _raster(out, out["dentro_AOA"].to_numpy(float))
    axes[1].imshow(a, extent=ext, cmap=ListedColormap(["#CC3311", "#DDDDDD"]), vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(f"Área de aplicabilidade")
    axes[1].legend(handles=[Patch(color="#DDDDDD", label="dentro"),
                            Patch(color="#CC3311", label=f"fora ({100 * (1 - r['fracao_dentro_AOA']):.0f} %)")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=7)
    codes = {c: i for i, c in enumerate(C.CONTEXT_LABELS)}
    cols = ["#4477AA", "#CCBB44", "#228833"]
    a, _ = _raster(out, out["contexto"].map(codes).astype(float).to_numpy())
    axes[2].imshow(a, extent=ext, cmap=ListedColormap(cols), vmin=-0.5, vmax=2.5, interpolation="nearest")
    axes[2].scatter(ds.df["x_m"], ds.df["y_m"], s=0.8, c="black", linewidths=0)
    axes[2].set_title("Contexto regional")
    axes[2].legend(handles=[Patch(color=c, label=l.replace("Escala ", "")) for c, l in zip(cols, C.CONTEXT_LABELS)]
                   + [plt.Line2D([], [], marker="o", ls="", color="black", ms=2, label="perfis")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=7)
    for ax, s in zip(axes, "abc"):
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        letter(ax, s)
    fig.tight_layout(w_pad=1.0)
    save(fig, cfg, "fig07_mapas")


def lens_levels(cred, levels, cfg):
    # Methods: fig08_lentes_niveis.png
    # 1. Quatro estruturas ajustadas ao conjunto completo (base e três níveis de relevo) nas mesmas dobras kNNDM.
    # 2. (a) Ganho do relevo sobre a base em cada estrutura, ΔR² pareado com IC 95 % por bootstrap de pixels.
    # 3. (b) Perda de R² sob kNNDM ao permutar juntas as variáveis de cada nível dentro da dobra de teste
    #    (repetições de permutação; IC 95 % por bootstrap de pixels).
    style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1, 1.3]})
    S = [s for s in C.LENSES if s in set(cred.estrutura)]
    c = cred.set_index("estrutura").reindex(S)
    yy = np.arange(len(S))
    for i, s in enumerate(S):
        col, mk = MODEL_STYLE[s]
        r = c.loc[s]
        axes[0].errorbar(r.dR2_relevo, i, xerr=[[r.dR2_relevo - r.dR2_inf], [r.dR2_sup - r.dR2_relevo]], fmt=mk,
                         color=col, ms=5, capsize=2, lw=1)
    axes[0].axvline(0, color=GREY, lw=0.8)
    axes[0].set_yticks(yy, [C.MODEL_LABEL[s].replace(" com ", "\ncom ") for s in S])
    axes[0].invert_yaxis()
    axes[0].set(xlabel="ΔR² kNNDM, relevo sobre a base", title="Ganho do relevo sobre a base")
    lv = [C.LEVEL_LABEL[k] for k in ("Regional", "Local", "Formas")]
    for j, s in enumerate(S):
        col, mk = MODEL_STYLE[s]
        d = levels[levels.estrutura == s].set_index("nivel").reindex(lv)
        y2 = np.arange(len(lv)) + (j - (len(S) - 1) / 2) * 0.17
        axes[1].errorbar(d["perda_R2_kNNDM"], y2, xerr=[d["perda_R2_kNNDM"] - d["inf"], d["sup"] - d["perda_R2_kNNDM"]],
                         fmt=mk, color=col, ms=4, capsize=1.5, lw=1, label=C.MODEL_LABEL[s])
    axes[1].axvline(0, color=GREY, lw=0.8)
    axes[1].set_yticks(range(len(lv)), lv)
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Perda de R² kNNDM ao permutar o nível", title="Perda ao permutar cada nível")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=7)
    for a, s in zip(axes, "ab"):
        letter(a, s)
    fig.tight_layout(rect=[0, 0.07, 1, 1], w_pad=2.5)
    save(fig, cfg, "fig08_lentes_niveis")


def lens_curves(curves, conc, cfg, n_vars=6):
    # Methods: fig09_lentes_curvas.png
    # 1. Mesmas quatro estruturas e dobras kNNDM da fig08; variáveis ordenadas pela perda média de R² entre estruturas.
    # 2. Variáveis contínuas: ALE de primeira ordem com limites fixos nos octis da variável, centrado na média dos
    #    perfis, calculado com o modelo de cada dobra; linha = mediana das dobras, faixa = percentis 10 e 90;
    #    eixo x em percentis da variável.
    # 3. Forma de relevo: efeito parcial de cada grupo funcional (média das classes ponderada pela frequência),
    #    centrado, também por dobra.
    style()
    short = {"relação robusta às estruturas": "robusta às estruturas",
             "relação dependente da estrutura (sinais opostos)": "depende da estrutura",
             "concordância parcial (parte das estruturas sem tendência)": "concordância parcial",
             "sem sinal na transferência em nenhuma estrutura": "sem ganho na transferência"}
    top = conc["variavel"].tolist()[:n_vars]
    ncol = 3
    nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(W, 2.3 * nrow + 0.4))
    axes = np.atleast_1d(axes).ravel()
    S = [s for s in C.LENSES if s in set(curves.estrutura)]
    for ax, v, lt in zip(axes, top, "abcdef"):
        for s in S:
            col, mk = MODEL_STYLE[s]
            d = curves[(curves.estrutura == s) & (curves.variavel == v)].sort_values("x")
            xx = d["x"] if v == "forma" else d["percentil"]
            ax.fill_between(xx, d["p10"], d["p90"], color=col, alpha=0.12, lw=0)
            ax.plot(xx, d["mediana"], color=col, ls=LENS_DASH[s], lw=1.4, marker=mk, ms=3, label=C.MODEL_LABEL[s])
        ax.axhline(0, color=GREY, lw=0.6)
        leit = short.get(conc.set_index("variavel").loc[v, "leitura"], "")
        titled(ax, lt, C.LABELS.get(v, v), fontsize=8)
        ax.text(0.02, 0.97, leit, transform=ax.transAxes, fontsize=7, color=GREY, va="top")
        if v == "forma":
            ax.set_xticks([1, 2, 3], ["Dispersora", "Transição", "Acumuladora"])
        else:
            ax.set_xticks([0, 50, 100])
            ax.set_xlabel("Percentil", fontsize=7)
    for ax in axes[len(top):]:
        ax.axis("off")
    for ax in axes[::ncol]:
        ax.set_ylabel("Efeito (g m⁻²)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), fontsize=7)
    fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=1.2, w_pad=1.5)
    save(fig, cfg, "fig09_lentes_curvas")
