# sc-soc-mapping

Modelagem do estoque de carbono orgânico do solo (COS) em Santa Catarina —
doutorado, Universidade de Brasília (UnB).

## Estrutura

| Caminho | Conteúdo |
|---------|----------|
| `gee/00_sample_diagnostics.js` | Diagnóstico das amostras de estoque de COS (locais, camadas, duplicatas, anos, levantamentos, UBR) |
| `gee/01_environmental_covariates.js` | Exportação das covariáveis ambientais (SCORPAN) no Google Earth Engine |
| `gee/02_training_matrix.js` | Matriz de treinamento: covariáveis estáticas + dinâmicas do ano de coleta de cada amostra |
| `docs/01_environmental_covariates_changelog.md` | Alterações metodológicas entre versões do script 01 |
