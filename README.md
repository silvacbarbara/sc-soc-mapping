# sc-soc-mapping

Modelagem do estoque de carbono orgânico do solo (COS) em Santa Catarina —
doutorado, Universidade de Brasília (UnB).

## Estrutura

| Caminho | Conteúdo |
|---------|----------|
| `gee/00_sample_diagnostics.js` | Diagnóstico das amostras de estoque de COS (locais, camadas, duplicatas, anos, levantamentos, UBR) |
| `gee/01_environmental_covariates.js` | Exportação das covariáveis ambientais (SCORPAN) no Google Earth Engine |
| `gee/02_training_matrix.js` | Matriz de treinamento: covariáveis estáticas + dinâmicas do ano de coleta de cada amostra |
| `gee/03_prediction_grid.js` | Grade regular (1 km) com as covariáveis do mapa, em CSV para o notebook (kNNDM, mapas, AOA) |
| `notebooks/etapa1_relevo_cos.ipynb` | **Capítulo 2 (V025)**: três níveis de relevo (atributos locais, formas, contexto regional), aditivo penalizado e Random Forest, hipóteses H1.1 a H1.3 (Colab) |
| `sc_soc/` | Pacote chamado pelo notebook: `alvo.py` (harmonização das profundidades), `dados.py` (níveis do relevo e contexto), `validacao.py` (kNNDM e partições aleatórias), `modelos.py` (GAM, RF, árvore), `etapa1.py` (H1.1 a H1.3, matriz de conhecimento), `figuras.py`, `pipeline.py` |
| `tools/build_notebook.py` | Gera o notebook da Etapa 1 |
| `notebooks/artigo1_modelagem.ipynb` | Versão anterior (V024), mantida para referência: média de estoques de profundidades diferentes, hiperparâmetros ajustados nas dobras de avaliação |
| `docs/01_environmental_covariates_changelog.md` | Alterações metodológicas entre versões do script 01 |

## Fluxo

1. `gee/00` – diagnóstico das amostras (profundidade, duplicatas, anos, levantamentos).
2. `gee/01` – covariáveis: mosaico estático + coleção dinâmica por ano de coleta (90 m).
3. `gee/02` – matriz de treinamento → `trainings_v024_csv.csv` (Drive).
4. `gee/03` – grade de predição → `grade_predicao_v024_parte*.csv` (Drive, uma tarefa por faixa de latitude).
5. `notebooks/etapa1_relevo_cos.ipynb` (Colab) – clona este repositório, lê `trainings_v025.csv` e a grade da pasta
   `UNB_DOUTORADO` do Drive e grava tudo em `UNB_DOUTORADO/outputs_etapa1_v025/`.

## Etapa 1: decisões que o texto deve declarar

* **Alvo.** `estoque` é o estoque acumulado de 0 até `profundidade`. Usa-se o valor de 30 cm quando existe; sem ele,
  extrapola-se por lei de potência, S30 = Sd (30/d)^b, para d ≥ 15 cm, com b estimado nos perfis que têm d e 30 cm
  e validado por validação cruzada agrupada por perfil. Sensibilidade: só observados (`target_rule="observado"`).
* **Unidade de validação.** Pixel de 90 m (amostras do mesmo pixel nunca ficam em treino e teste ao mesmo tempo).
* **Hiperparâmetros** fixos a priori (`sc_soc/config.py`), não ajustados nas dobras usadas para avaliar.
* **Escalas do relevo** exatamente como no cabeçalho de `gee/01_environmental_covariates.js`.
* **Precisão das coordenadas** registrada por amostra (`precisao_coord`) e usada no teste T5.
