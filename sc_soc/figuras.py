"""Figuras da Etapa 1 (matplotlib puro). Largura de página (7,2 in = 183 mm); fontes de 9/8/7 pt; cores seguras
para daltonismo (Okabe-Ito); grupos distinguíveis também por marcador."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

W = 7.2
OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
DESIGN_STYLE = {"kNNDM": ("#0072B2", "o"), "70/30": ("#E69F00", "s"), "Compartimento de fora": ("#009E73", "^")}
GROUP_COLORS = {"Clima": "#E69F00", "Solo": "#8C5A2B", "Material de origem": "#B07AA1", "Vegetação": "#009E73",
                "Uso da terra": "#7F7F7F", "Relevo local": "#56B4E9", "Relevo de vertente": "#0072B2",
                "Relevo regional": "#003F5C", "Posição": "#CC79A7", "Outros": "#BBBBBB"}
GREY = "#6B6B6B"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "xtick.direction": "out",
        "ytick.direction": "out", "axes.linewidth": 0.8})


def save(fig, out: Path, stem: str):
    style()
    fig.savefig(out / "figuras" / f"{stem}.png")
    plt.close(fig)
    print(f"Figura salva: {stem}.png")


def letter(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


# ----------------------------------------------------------------------------------------------
def harmonization(rep, cfg, out):
    """# Methods: fig01_harmonizacao_alvo.png
    # 1. Perfis com estoque acumulado em d (15–29 cm) e em 30 cm no mesmo local e ano.
    # 2. (a) razão S30/Sd por profundidade de origem e a curva (30/d)^b com b = mediana dos perfis.
    # 3. (b) S30 previsto a partir de Sd por validação cruzada agrupada por perfil (10 dobras) versus S30 medido."""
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
              title="O estoque acumulado segue uma lei de potência")
    ax[0].legend(loc="upper right")
    lim = [0, np.nanpercentile(p["S30"], 99.5) * 1.05]
    ax[1].scatter(p["S30"], pred, s=6, alpha=.4, color="#0072B2", lw=0)
    ax[1].plot(lim, lim, color=GREY, lw=1, ls="--")
    v = rep["validacao"].iloc[0]
    ax[1].text(0.04, 0.96, f"R² = {v['R2']:.2f}\nerro relativo mediano = {v['erro_rel_mediano_pct']:.1f}%\n"
               f"n = {int(v['n_pares'])} pares", transform=ax[1].transAxes, va="top", fontsize=8)
    ax[1].set(xlim=lim, ylim=lim, xlabel="S₃₀ medido (g m⁻²)", ylabel="S₃₀ extrapolado de S_d (g m⁻²)",
              title="Extrapolação validada nos perfis com 30 cm")
    for a, s in zip(ax, "ab"):
        letter(a, s)
    fig.tight_layout()
    save(fig, out, "fig01_harmonizacao_alvo")


def distances(designs, out):
    """# Methods: fig02_distancias_validacao.png
    # 1. Distância de cada ponto de predição à amostra mais próxima (uso do mapa).
    # 2. Distância de cada amostra de teste à amostra de treino mais próxima em cada desenho (unidade: pixel de 90 m).
    # 3. Curvas de distribuição acumulada; eixo x em escala simétrica-log."""
    style()
    fig, ax = plt.subplots(figsize=(W / 2, 2.8))
    styles = {"Predição → amostras (uso do mapa)": ("black", "-", 2.2), "Partição aleatória": ("#E69F00", "--", 1.4),
              "kNNDM": ("#0072B2", "-", 1.6), "Compartimento de fora": ("#009E73", "-.", 1.4)}
    for k, v in designs.distances.items():
        s = np.sort(v) / 1000
        c, ls, lw = styles[k]
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=c, ls=ls, lw=lw, label=k)
    ax.set_xscale("symlog", linthresh=1)
    ax.set(xlabel="Distância ao vizinho de treino (km)", ylabel="Proporção acumulada",
           title="kNNDM reproduz as distâncias de uso do mapa")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, out, "fig02_distancias_validacao")


def algorithms(perf, out):
    """# Methods: fig03_desempenho_algoritmos.png
    # 1. Seis algoritmos com o conjunto completo de covariáveis e hiperparâmetros fixos a priori.
    # 2. kNNDM e compartimento de fora: métricas das predições fora da amostra agrupadas; IC 95% por bootstrap de pixels.
    # 3. 70/30: média de 20 partições aleatórias por pixel; barras = percentis 2,5–97,5."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
    models = [m for m in C.MODEL_ORDER if m in perf["modelo"].unique()]
    for ax, met, lab in zip(axes, ["R2", "rho"], ["R²", "ρ de Spearman"]):
        for i, (d, (c, mk)) in enumerate(DESIGN_STYLE.items()):
            s = perf[perf["validacao"] == d].set_index("modelo").reindex(models)
            x = np.arange(len(models)) + (i - 1) * 0.22
            ax.errorbar(x, s[met], yerr=[s[met] - s[f"{met}_inf"], s[f"{met}_sup"] - s[met]], fmt=mk, color=c,
                        ms=4, capsize=2, lw=1, label=d)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xticks(range(len(models)), models)
        ax.set(ylabel=lab, title=f"{lab} por algoritmo e validação")
    axes[0].legend(loc="upper left", fontsize=7)
    for a, s in zip(axes, "ab"):
        letter(a, s)
    fig.tight_layout()
    save(fig, out, "fig03_desempenho_algoritmos")


def ablation(delta, out, stem="fig04_ablacao_escala", title=None):
    """# Methods: fig04_ablacao_escala.png
    # 1. Modelo de referência (RF) ajustado com conjuntos aninhados de covariáveis.
    # 2. ΔR² = R²(conjunto) − R²(referência) com as mesmas dobras.
    # 3. kNNDM: IC 95% por bootstrap pareado de pixels; 70/30: percentis 2,5–97,5 das diferenças pareadas por partição."""
    style()
    d = delta.copy()
    d["lab"] = d["conjunto"] + "  vs  " + d["referencia"]
    fig, ax = plt.subplots(figsize=(W, 0.32 * len(d) + 1.0))
    yy = np.arange(len(d))
    for off, (key, (c, mk), name) in zip([-0.15, 0.15], [("kNNDM", DESIGN_STYLE["kNNDM"], "kNNDM"),
                                                          ("7030", DESIGN_STYLE["70/30"], "70/30")]):
        ax.errorbar(d[f"dR2_{key}"], yy + off, xerr=[d[f"dR2_{key}"] - d[f"dR2_{key}_inf"],
                                                    d[f"dR2_{key}_sup"] - d[f"dR2_{key}"]],
                    fmt=mk, color=c, ms=4, capsize=2, lw=1, label=name)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(yy, d["lab"])
    ax.invert_yaxis()
    ax.set(xlabel="ΔR² (conjunto − referência)", title=title or "Contribuição do relevo por escala (RF)")
    ax.legend(loc="lower right")
    save(fig, out, stem)


def permutation(perm, out):
    """# Methods: fig05_permutacao_grupos.png
    # 1. RF com o conjunto completo; cada grupo de covariáveis embaralhado no conjunto de teste.
    # 2. kNNDM: perda no R² agrupado (média de repetições; barras = mínimo–máximo).
    # 3. 70/30: perda média entre partições (barras = percentis 2,5–97,5)."""
    style()
    groups = [g for g in C.GROUP_ORDER if g in perm["grupo"].unique()]
    fig, ax = plt.subplots(figsize=(W / 2, 3.0))
    for off, d in zip([-0.17, 0.17], ["kNNDM", "70/30"]):
        s = perm[perm["validacao"] == d].set_index("grupo").reindex(groups)
        c, mk = DESIGN_STYLE[d]
        ax.errorbar(s["perda_R2"], np.arange(len(groups)) + off, xerr=[s["perda_R2"] - s["inf"], s["sup"] - s["perda_R2"]],
                    fmt=mk, color=c, ms=4, capsize=2, lw=1, label=d)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set(xlabel="Perda de R² ao embaralhar o grupo", title="Importância na transferência e na interpolação")
    ax.legend(loc="lower right")
    save(fig, out, "fig05_permutacao_grupos")


def shap_shares(shares, out):
    """# Methods: fig06_substituicao_shap.png
    # 1. RF ajustado em todas as amostras, com e sem clima e coordenadas oblíquas.
    # 2. |SHAP| médio (TreeExplainer) somado por grupo e expresso em % do total de cada modelo."""
    style()
    groups = [g for g in C.GROUP_ORDER if g in shares["grupo"].unique()]
    p = shares.pivot(index="grupo", columns="conjunto", values="participacao_pct").reindex(groups).fillna(0)
    fig, ax = plt.subplots(figsize=(W / 2, 3.0))
    yy = np.arange(len(groups))
    ax.barh(yy - 0.2, p.get("Completo (+ posição)", 0), height=0.38, color="#BBBBBB", label="Completo")
    ax.barh(yy + 0.2, p.get("Completo sem clima e posição", 0), height=0.38, color="#0072B2",
            hatch="///", edgecolor="white", label="Sem clima e posição")
    ax.set_yticks(yy, groups)
    ax.invert_yaxis()
    ax.set(xlabel="Participação no |SHAP| médio (%)", title="O relevo regional ocupa o lugar do clima?")
    ax.legend(loc="lower right")
    save(fig, out, "fig06_substituicao_shap")


def residual_signal(res, out):
    """# Methods: fig07_sinal_residuo.png
    # 1. Resíduo log(1+obs) − log(1+pred) das predições kNNDM do RF com base + relevo regional.
    # 2. ρ de Spearman entre o resíduo e cada atributo local e de vertente; IC 95% por bootstrap de pixels.
    # 3. 'Dentro do compartimento': resíduo e atributo centrados na média de cada compartimento.
    # 4. Painéis por classe de precisão das coordenadas originais."""
    style()
    subs = list(res["subconjunto"].unique())
    fig, axes = plt.subplots(1, len(subs), figsize=(W, 0.24 * res["variavel"].nunique() + 1.2), sharey=True,
                             squeeze=False)
    order = res.drop_duplicates("variavel")[["variavel", "rotulo"]]
    for ax, s in zip(axes[0], subs):
        d = res[res["subconjunto"] == s].set_index("variavel").reindex(order["variavel"])
        yy = np.arange(len(d))
        ax.errorbar(d["rho"], yy - 0.15, xerr=[d["rho"] - d["rho_inf"], d["rho_sup"] - d["rho"]], fmt="o",
                    color="#0072B2", ms=3.5, capsize=1.5, lw=0.9, label="Global")
        ax.errorbar(d["rho_dentro_comp"], yy + 0.15, xerr=[d["rho_dentro_comp"] - d["rho_dentro_inf"],
                                                         d["rho_dentro_sup"] - d["rho_dentro_comp"]],
                    fmt="s", color="#E69F00", ms=3.5, capsize=1.5, lw=0.9, label="Dentro do compartimento")
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set_yticks(yy, order["rotulo"])
        ax.set(xlabel="ρ (resíduo × atributo)", title=f"{s} (n = {int(d['n'].max())})")
    axes[0][0].invert_yaxis()
    axes[0][0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    save(fig, out, "fig07_sinal_residuo")


def detection(det, observed, out):
    """# Methods: fig08_limite_deteccao.png
    # 1. Alvo sintético y* = y + δ·DP(y)·índice catenário (z do CTI, −z declividade, −z TPI).
    # 2. ΔR² kNNDM do RF (base + relevo nas 3 escalas versus base + regional), IC 95% por bootstrap pareado de pixels.
    # 3. Linha tracejada: ΔR² observado nos dados reais (sem injeção)."""
    style()
    subs = list(det["subconjunto"].unique())
    fig, ax = plt.subplots(figsize=(W / 2, 2.8))
    for (s, c, mk) in zip(subs, ["#0072B2", "#E69F00", "#009E73"], ["o", "s", "^"]):
        d = det[det["subconjunto"] == s]
        ax.errorbar(d["delta_DP"], d["dR2_kNNDM"], yerr=[d["dR2_kNNDM"] - d["dR2_inf"], d["dR2_sup"] - d["dR2_kNNDM"]],
                    fmt=f"{mk}-", color=c, ms=4, capsize=2, lw=1, label=s)
    ax.axhline(0, color=GREY, lw=0.8)
    if observed is not None:
        ax.axhline(observed, color="black", lw=1, ls="--")
        ax.text(ax.get_xlim()[1], observed, " observado", va="bottom", ha="right", fontsize=7)
    ax.set(xlabel="Efeito local injetado (DP do estoque por DP do índice)", ylabel="ΔR² do relevo local + vertente",
           title="A partir de que efeito o desenho detecta o relevo local?")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, out, "fig08_limite_deteccao")


def stability(stab, out):
    """# Methods: fig09_estabilidade_compartimentos.png
    # 1. Um RF por compartimento em cada reamostragem bootstrap das amostras do compartimento.
    # 2. Sinal do efeito = ρ de Spearman entre a covariável e sua curva ALE (|ρ| ≥ 0,5).
    # 3. Célula = fração de reamostragens com sinal + menos fração com sinal −."""
    style()
    stab = stab.copy()
    stab["saldo"] = stab["frac_positivo"] - stab["frac_negativo"]
    m = stab.pivot(index="rotulo", columns="compartimento", values="saldo")
    fig, ax = plt.subplots(figsize=(W, 0.3 * len(m) + 1.4))
    im = ax.imshow(m.to_numpy(float), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=15)
    ax.set_yticks(range(m.shape[0]), m.index)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else "black")
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=[-1, 0, 1])
    cb.set_label("Fração com sinal + − fração com sinal −", fontsize=8)
    ax.set_title("Estabilidade do sinal do relevo dentro de cada compartimento")
    save(fig, out, "fig09_estabilidade_compartimentos")


def bias_context(bias, out):
    """# Methods: fig10_vies_contexto.png
    # 1. Resíduo obs − pred das predições kNNDM do RF com o conjunto completo.
    # 2. Viés médio por compartimento e por grupo funcional de forma de terreno; IC 95% por bootstrap das amostras."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    for ax, lvl, t in zip(axes, ["compartimento", "forma_grupo"], ["Por compartimento", "Por forma de terreno"]):
        d = bias[bias["nivel"] == lvl]
        x = np.arange(len(d))
        ax.errorbar(x, d["vies"], yerr=[d["vies"] - d["vies_inf"], d["vies_sup"] - d["vies"]], fmt="o",
                    color="#0072B2", ms=4, capsize=2, lw=1)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xticks(x, [f"{g}\n(n = {n})" for g, n in zip(d["grupo"], d["n"])], rotation=0, fontsize=7)
        ax.set(title=t)
    axes[0].set_ylabel("Viés (obs − pred, g m⁻²)\n> 0 subestima")
    for a, s in zip(axes, "ab"):
        letter(a, s)
    fig.tight_layout()
    save(fig, out, "fig10_vies_contexto")
