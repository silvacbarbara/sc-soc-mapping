"""Gera notebooks/etapa1_relevo_cos.ipynb (Colab) a partir das células abaixo. Rodar: python tools/build_notebook.py"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# Etapa 1 — O que o relevo representa nos modelos de estoque de COS (0–30 cm), Santa Catarina

Notebook do Colab. O código fica no pacote `sc_soc` do repositório; aqui só se configura, executa e lê os resultados.
Tudo é salvo no Drive em `UNB_DOUTORADO/outputs_<run_name>/` (`tabelas/`, `figuras/`, `dados/`), e cada etapa lê o
que a anterior salvou: dá para parar e retomar.

| Bloco | O que faz | Tempo aproximado (Colab CPU) |
|---|---|---|
| 1 | Alvo 0–30 cm (harmonização das profundidades), contextos, desenhos de validação | 1 min |
| 2 | Seis algoritmos × três validações (contexto) | 15–25 min |
| 3 | Testes T1–T7 sobre o que o relevo representa (modelo de referência: RF) | 40–70 min |
| 4 | Quadro-síntese das evidências | segundos |

**Leitura das duas hipóteses.** Se o relevo informa o modelo como *processo local* de redistribuição, os atributos
locais e de vertente devem acrescentar desempenho na transferência espacial (kNNDM), manter importância fora da
interpolação, explicar o resíduo do modelo regional e ter sinal estável dentro dos compartimentos. Se o relevo
funciona como *marcador regional*, o ganho fica no relevo regional, o relevo substitui o clima quando este sai do
modelo e o resíduo não guarda sinal local. T5 e T6 dizem se a ausência de sinal local é ausência de efeito ou
limite dos dados (precisão das coordenadas e tamanho de efeito detectável).
""")

md("## 0. Ambiente")
code(r"""
from google.colab import drive
drive.mount("/content/drive")

BRANCH = "etapa1-v025"   # depois do merge, trocar para "main"
!rm -rf /content/sc-soc-mapping
!git clone -q -b {BRANCH} https://github.com/silvacbarbara/sc-soc-mapping.git /content/sc-soc-mapping
!pip -q install xgboost shap cubist pyproj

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

* `target_rule = "harmonizado"`: observados de 30 cm + locais sem 30 cm extrapolados pela lei de potência (ver bloco 1).
  Para a análise de sensibilidade, rode tudo de novo com `target_rule = "observado"` e `run_name = "etapa1_v025_obs"`.
* `quick = True` testa o código em poucos minutos; os números **não** valem para o texto.
""")
code(r"""
cfg = Config(
    data_dir="/content/drive/MyDrive/UNB_DOUTORADO",
    training_csv="trainings_v025.csv",
    grid_glob="grade_predicao_v024_parte*.csv",   # só as coordenadas são usadas no kNNDM; atualize se exportar a v025
    target_rule="harmonizado",
    run_name="etapa1_v025",
    quick=False,
)
OUT = cfg.out
print(OUT)

def tab(name):
    return pd.read_csv(OUT / "tabelas" / name)

def fig(name):
    display(Image(filename=str(OUT / "figuras" / name), width=900))
""")

md(r"""
## 1. Alvo 0–30 cm, contextos e desenhos de validação

O campo `estoque` é o estoque **acumulado** de 0 até `profundidade`. Regra (`sc_soc/alvo.py`):

1. local-ano com registro de 30 cm → valor observado;
2. sem 30 cm e profundidade máxima *d* ≥ 15 cm → $S_{30} = S_d\,(30/d)^b$, com *b* = mediana de
   $\ln(S_{30}/S_d)/\ln(30/d)$ nos perfis que têm os dois valores;
3. *d* < 15 cm → descartado.

A regra é validada nos perfis que têm *d* e 30 cm (validação cruzada agrupada por perfil): a tabela `t01a` traz
R², erro absoluto e relativo, e `t01b` o erro por profundidade de origem, que fica associado a cada amostra
harmonizada (`erro_rel_p50`, `erro_rel_p90`).

**Cuidado pedológico:** um perfil descrito só até 20 cm pode ter contato lítico raso. Nesse caso o estoque 0–30 cm é
o próprio 0–20 cm e a extrapolação o superestima. Confira no SoilData os perfis harmonizados
(`dados/amostras_preparadas.csv`, `fonte_alvo == "harmonizado"`) e rode a sensibilidade só com observados.
""")
code(r"""
ds, designs = P.preparar(cfg)
display(tab("qc_resumo.csv").T)
display(tab("t01a_harmonizacao_validacao.csv").round(3).T)
display(tab("t01b_harmonizacao_erro_por_profundidade.csv").round(1))
display(tab("qc_precisao_por_fonte.csv"))
display(tab("qc_variancia_no_pixel.csv").round(2))   # variância entre perfis do mesmo pixel / variância total
fig("fig01_harmonizacao_alvo.png")
display(tab("t02_distancias_validacao.csv"))
fig("fig02_distancias_validacao.png")
""")

md(r"""
**Perfis no mesmo pixel.** Nenhum perfil é eliminado por dividir pixel com outro: cada perfil é uma amostra. O pixel
de 90 m só define as dobras (perfis do mesmo pixel nunca ficam um no treino e outro no teste) e o bootstrap.
`qc_variancia_no_pixel` mede a variância do estoque entre perfis do mesmo pixel em relação à variância total: essa
parte nenhuma covariável de 90 m explica, e ela é um limite para o R².

**Precisão das coordenadas.** `precisao_coord` vem do número de casas decimais da coordenada original (a menos
precisa entre longitude e latitude). Coordenadas com até 2 casas (0,01° ≈ 1,1 km) não resolvem atributos calculados
em janelas de ~270 m. A reexportação com 5 casas não muda isso: o valor continua sendo o da fonte (ex.: `-51.50000`).
""")

md(r"""
## 2. Seis algoritmos (contexto)

Hiperparâmetros fixos a priori (`sc_soc/config.py`), iguais em todas as análises. Três validações: kNNDM
(transferência, distâncias iguais às do uso do mapa), partições aleatórias 70/30 por pixel (interpolação) e
compartimento de fora. ICs: bootstrap de pixels (kNNDM, compartimento) e percentis entre partições (70/30).
""")
code(r"""
perf = P.algoritmos(cfg)
display(perf[["modelo", "validacao", "R2", "R2_inf", "R2_sup", "rho", "CCC", "MAE", "vies"]].round(3))
fig("fig03_desempenho_algoritmos.png")
""")

md(r"""
## 3. Testes sobre o que o relevo representa

Cada teste pode ser rodado sozinho, por exemplo `P.testes_relevo(cfg, run=("T6",))`.
T4 e T5 usam as predições salvas por T1.

| Teste | Pergunta | Tabela / figura |
|---|---|---|
| T1 | Quanto cada escala do relevo acrescenta (ΔR² pareado, kNNDM e 70/30)? | `t04_T1_*`, `fig04` |
| T2 | Que grupos importam na transferência e na interpolação? | `t05`, `fig05` |
| T3 | O relevo assume o papel do clima quando este sai? | `t06`, `fig06` |
| T4 | O resíduo do modelo regional guarda sinal local (também dentro do compartimento)? | `t07_T4`, `fig07` |
| T5 | O sinal local aparece nas amostras com coordenada fina? | `t07_T5`, `fig04b` |
| T6 | Qual o menor efeito local que este desenho detectaria? | `t08`, `fig08` |
| T7 | O sinal do relevo é estável dentro de cada compartimento? | `t09`, `fig09` |
""")
code(r"""
P.testes_relevo(cfg)
""")
code(r"""
display(tab("t04_T1_ablacao_delta.csv").round(3)); fig("fig04_ablacao_escala.png")
display(tab("t05_T2_permutacao_grupos.csv").round(3)); fig("fig05_permutacao_grupos.png")
display(tab("t06_T3_shap_participacao_grupos.csv").pivot(index="grupo", columns="conjunto", values="participacao_pct").round(1))
fig("fig06_substituicao_shap.png")
""")
code(r"""
display(tab("t07_T5_ablacao_por_precisao.csv").round(3)); fig("fig04b_ablacao_por_precisao.png")
fig("fig07_sinal_residuo.png")
display(tab("t08_T6_limite_deteccao.csv").round(3)); fig("fig08_limite_deteccao.png")
fig("fig09_estabilidade_compartimentos.png")
display(tab("t10_vies_por_contexto.csv").round(0)); fig("fig10_vies_contexto.png")
display(tab("t10b_moran_residuos.csv"))
""")

md("## 4. Quadro-síntese das evidências (para o texto)")
code(r"""
display(P.quadro_evidencias(cfg))
""")

md(r"""
## 5. Sensibilidade: só estoques observados em 30 cm

Repete tudo com `target_rule = "observado"`. Se as conclusões de T1–T7 se mantêm, a harmonização não as produz.
""")
code(r"""
cfg_obs = Config(data_dir=cfg.data_dir, training_csv=cfg.training_csv, grid_glob=cfg.grid_glob,
                 target_rule="observado", run_name="etapa1_v025_obs", quick=cfg.quick)
P.preparar(cfg_obs)
P.testes_relevo(cfg_obs, run=("T1", "T4", "T5"))
display(P.quadro_evidencias(cfg_obs))
""")

nb = {"cells": CELLS, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
out = Path(__file__).resolve().parents[1] / "notebooks" / "etapa1_relevo_cos.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(out)
