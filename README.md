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
| `notebooks/artigo1_modelagem.ipynb` | Artigo 1: seis modelos (MLR, CART, RF, XGB, SVM, Cubist) e análises de escala e contexto do relevo |
| `docs/01_environmental_covariates_changelog.md` | Alterações metodológicas entre versões do script 01 |

## Fluxo

1. `gee/00` – diagnóstico das amostras (profundidade, duplicatas, anos, levantamentos).
2. `gee/01` – covariáveis: mosaico estático + coleção dinâmica por ano de coleta (90 m).
3. `gee/02` – matriz de treinamento → `trainings_v024_csv.csv` (Drive).
4. `gee/03` – grade de predição → `grade_predicao_v024_parte*.csv` (Drive, uma tarefa por faixa de latitude).
5. `notebooks/artigo1_modelagem.ipynb` (Colab) – lê os dois CSVs da pasta `UNB_DOUTORADO` do Drive.
