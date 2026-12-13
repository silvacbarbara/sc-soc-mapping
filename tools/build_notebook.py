"""Gera notebooks/etapa1_relevo_cos.ipynb (Google Colab). Rodar: python tools/build_notebook.py"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# Capítulo 2. O que as variáveis geomorfométricas representam nos modelos de estoque de COS

O relevo (fator r do scorpan) entra nos modelos por variáveis geomorfométricas em três níveis.

| Nível | Variáveis | Vizinhança |
|---|---|---|
| Atributos locais | declividade, orientação, eastness, northness, convergência, rugosidade, VRM, TPI, curvaturas de perfil e tangencial, CTI, SPI | Geomorpho90m, 3 × 3 |
| Formas de relevo | 6 classes (Cx-Cx, Cx-Rt, Cc-Cx, Cc-Rt, Cc-Cc, Pl) e 3 grupos funcionais (dispersora, transição, acumuladora) | 15 × 15 |
| Contexto regional | elevação, magnitude e escala do desvio de elevação e da rugosidade | multiescala |

A escala da rugosidade, em tercis, define o contexto regional. Os demais fatores scorpan formam a base de todos os
modelos. Duas estruturas de modelo são comparadas, o aditivo penalizado (sem interação) e o Random Forest
(interações livres), sob validação de transferência (kNNDM) e de interpolação (partições aleatórias por pixel).

| Bloco | Conteúdo | Tempo aproximado no Colab |
|---|---|---|
| 1 | Preparo dos dados e da validação | 1 min |
| 2 | H1.1 Escala | 15 a 25 min |
| 3 | H1.2 Formas de relevo | 2 min |
| 4 | H1.3 Interação | 20 a 40 min |
| 5 | Árvore descritiva e matriz de conhecimento | 5 min |
| 6 | Síntese das hipóteses | segundos |
| 7 | Sensibilidade com perfis medidos até 30 cm | 40 a 70 min |
| 8 | Mapas de estoque, área de aplicabilidade e contextos | 5 a 10 min |

Tudo é gravado no Drive em `UNB_DOUTORADO/outputs_etapa1_v025/`. Cada bloco lê o que o anterior salvou.
""")

code(r"""
from google.colab import drive
drive.mount("/content/drive")

BRANCH = "etapa1-v025"   # depois do merge, trocar para "main"
!rm -rf /content/sc-soc-mapping
!git clone -q -b {BRANCH} https://github.com/silvacbarbara/sc-soc-mapping.git /content/sc-soc-mapping
!pip -q install pyproj rasterio

import sys, warnings
sys.path.insert(0, "/content/sc-soc-mapping")
warnings.filterwarnings("ignore")
import pandas as pd
from IPython.display import Image, display
from sc_soc.config import Config
from sc_soc import pipeline as P
""")

md(r"""
## Configuração

`quick=True` testa o código em poucos minutos, mas os números não valem para o texto.
""")
code(r"""
cfg = Config(
    data_dir="/content/drive/MyDrive/UNB_DOUTORADO",
    training_csv="trainings_v025.csv",
    grid_glob="grade_predicao_v025_parte*.csv",
    target_rule="harmonizado",
    run_name="etapa1_v025",
    quick=False,
)
fig = lambda n: display(Image(filename=str(cfg.out / "figuras" / n), width=900))
tab = lambda n: P.tab(cfg, n)
print(cfg.out)
""")

md(r"""
## 1. Preparo

O campo `estoque` é o estoque acumulado de 0 até `profundidade`. Perfis com registro de 30 cm usam o valor medido e
os demais são extrapolados por $S_{30} = S_d\,(30/d)^b$, com *b* estimado nos perfis completos. A validação da regra
está em `t01a` e `t01b`. Nenhum perfil é excluído, e perfis no mesmo pixel de 90 m ficam sempre na mesma dobra.
""")
code(r"""
ds, designs = P.preparar(cfg)
display(tab("qc_resumo.csv").T)
display(tab("t01a_harmonizacao_validacao.csv").round(3).T)
display(tab("qc_grupos_por_contexto.csv"))
fig("fig01_harmonizacao_alvo.png")
display(tab("t02_distancias_validacao.csv"))
fig("fig02_distancias_validacao.png")
""")

md(r"""
## 2. H1.1 Escala

Sob transferência (kNNDM), apenas o contexto regional deve acrescentar desempenho à base, e atributos locais e formas
acrescentariam só sob interpolação. ΔR² pareado com IC 95 % por bootstrap de pixels. Um efeito conta como presente
quando o limite inferior do IC é maior que zero.
""")
code(r"""
P.h11_escala(cfg)
display(tab("t03_H11_desempenho.csv")[["modelo", "conjunto", "R2_kNNDM", "R2_kNNDM_inf", "R2_kNNDM_sup", "R2_aleatoria"]].round(3))
display(tab("t04_H11_delta_R2.csv").round(3))
fig("fig03_ablacao_niveis.png")
""")

md(r"""
## 3. H1.2 Formas de relevo

Dentro de cada contexto regional, o estoque observado deve seguir a ordem dispersora < transição < acumuladora
(ρ de Spearman entre a ordem e o estoque). A versão ajustada usa o resíduo do RF com base e contexto regional. Os
modelos devem reproduzir essa ordem nas predições kNNDM e no efeito parcial da forma. As classes são formas de
paisagem (15 × 15 a 90 m, cerca de 1,35 km), e não posições na vertente.
""")
code(r"""
P.h12_formas(cfg)
display(tab("t06_H12_ordem_observada.csv"))
display(tab("t07_H12_reproducao_modelos.csv"))
fig("fig04_formas_contexto.png")
""")

md(r"""
## 4. H1.3 Interação

Três evidências. (a) Estatística H de Friedman entre a forma (e CTI e declividade) e a escala da rugosidade no RF,
comparada com uma distribuição nula aditiva, obtida com dados simulados pelo GAM, resíduos permutados e RF
reajustado. A nula é necessária porque a H tende a ser positiva mesmo sem interação real. (b) Ganho do relevo local e
das formas além do contexto no RF menos o mesmo ganho no GAM. (c) Resíduo do RF sem formas por forma e contexto.
""")
code(r"""
P.h13_interacao(cfg)
display(tab("t09_H13_estatistica_H.csv"))
display(tab("t05_H13_ganho_RF_menos_GAM.csv").round(3))
display(tab("t11_H13_heterogeneidade.csv"))
fig("fig05_interacao_contexto.png")
""")

md(r"""
## 5. Árvore descritiva e matriz de conhecimento

A árvore rasa mostra que regras aparecem e com que frequência a mesma variável abre a árvore em reamostragens. A
matriz de conhecimento resume, para cada variável de relevo, a importância na transferência e o sinal do efeito em
cada contexto, e sugere o papel na estrutura do Capítulo 3.
""")
code(r"""
P.descricao(cfg)
print((cfg.out / "tabelas" / "t12_arvore_regras.txt").read_text())
display(tab("t12b_arvore_estabilidade.csv").head(10))
fig("fig06_arvore_descritiva.png")
display(tab("t13_matriz_conhecimento.csv"))
""")

md("## 6. Síntese das hipóteses")
code(r"""
pd.set_option("display.max_colwidth", 120)
display(P.sintese(cfg))
""")

md(r"""
## 7. Sensibilidade com perfis medidos até 30 cm

Se as conclusões de H1.1 a H1.3 se mantêm, a harmonização das profundidades não as produz.
""")
code(r"""
cfg_obs = Config(data_dir=cfg.data_dir, training_csv=cfg.training_csv, grid_glob=cfg.grid_glob,
                 target_rule="observado", run_name="etapa1_v025_observados", quick=cfg.quick)
P.tudo(cfg_obs)
display(P.tab(cfg_obs, "t14_sintese_hipoteses.csv"))
""")

md(r"""
## 8. Mapas

O modelo do mapa é o de maior R² sob kNNDM (tabela `t03`), ajustado com todos os perfis e aplicado à grade do
script 03 (pontos a cada 1 km, vegetação e uso da terra de MAP_YEAR). Saem três mapas: estoque de COS de 0 a 30 cm,
área de aplicabilidade (Meyer e Pebesma, 2021) e contextos regionais. Os GeoTIFFs (EPSG:31982, 1 km) e o CSV da grade
ficam em `mapas/`. Para mapear outro modelo, use por exemplo `P.mapas(cfg, "RF", "Base + Regional")`.
""")
code(r"""
display(P.mapas(cfg))
display(tab("t15b_mapa_por_contexto.csv"))
fig("fig07_mapas.png")
""")

nb = {"cells": CELLS, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
out = Path(__file__).resolve().parents[1] / "notebooks" / "etapa1_relevo_cos.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(out)
