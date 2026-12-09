# 01 — Covariáveis ambientais: notas da V024

Script: `gee/01_environmental_covariates.js` (Google Earth Engine, JavaScript).

## Estrutura

| Saída | Conteúdo |
|-------|----------|
| `predictions/container_estatico_v024` | Solo, clima, minerais, relevo (local, vertente, regional), OGC, contexto |
| `predictions/dinamico_v024/veg_<ano>` | Índices de vegetação por ano de coleta (Landsat ano ± 1) e LULC do MapBiomas Coleção 11 do mesmo ano (`lulc`, categórica) |

- **Grade:** 90 m em EPSG:31982 (SIRGAS 2000 / UTM 22S), definida só nos parâmetros da exportação (`crs` e `scale`). Não há `reproject`, `reduceResolution` nem `crsTransform`. O Earth Engine reamostra cada camada por vizinho mais próximo na própria exportação, o que é mais rápido. As camadas de 30 m (Landsat, SoilGrids gap-fill, MapBiomas) ficam representadas por um pixel de cada célula de 90 m.
- **Treinamento:** o mosaico estático mais a imagem do ano de coleta de cada amostra.
- **Mapa:** o mosaico estático mais a imagem de `MAP_YEAR`.

## Decisões em relação à V023

- **Covariáveis derivadas de COS:** `soc`, `ormc` e `blacksoil` foram removidas, porque tornam o modelo circular em relação ao alvo.
- **Variáveis redundantes:** foram removidos `carbonate_proxy`, `hydroxyl_index`, o aspecto em graus, `tmin`/`tmax` e `climatic_deficit`. A banda `slope` fica só em %, e as OGC só com a coordenada x rotacionada.
- **Clima:** passou a ser o WorldClim V1 (1960–1990), com `tmean`, `temp_range`, `precipitation` e `precip_seasonality`.
- **Vegetação dinâmica:** uma imagem por ano de coleta. O TM e o ETM+ são harmonizados ao OLI com os coeficientes OLS de Roy et al. (2016), aplicados também ao TM por aproximação.
- **Índices minerais:** só usam solo exposto do Landsat 8/9 entre 2013 e 2024 (NDVI < 0,25 e NBR2 < 0,075, com pelo menos 3 observações). Pixels sem observação suficiente ficam sem valor, em vez de serem preenchidos com vegetação.
- **Uso e cobertura:** volta o LULC, agora na coleção dinâmica, com a classe do ano de coleta de cada amostra (`classification_<ano>`). É uma variável categórica: no modelo, tratar como fator ou agrupar as classes.
- **Relevo:** organizado por escala, com a adição de `terreno_multiescala_v1` (TPI e SD em 1, 5 e 15 km) e das curvaturas mínima e máxima.

## Correções feitas na revisão da V024

| # | Problema | Correção |
|---|----------|----------|
| 1 | `prep()` devolvia uma imagem sem propriedades, porque a álgebra de imagens descarta os metadados. O `filterDate('1999-01-01','2003-05-31')` aplicado depois ao ETM+ eliminava todas as cenas do Landsat 7. | `copyProperties(image, ['system:time_start', ...])` |
| 2 | O fator de escala do HiHydroSoil v2 (× 0,0001) não era aplicado. | Fator aplicado (m³/m³). **Conferir** no catálogo. |
| 3 | Não havia conferência entre os anos do asset e `SAMPLE_YEARS`. | Bloco 01b: imprime os anos do asset que faltam na lista (a lista impressa deve sair vazia). |
| 4 | As imagens dinâmicas não tinham `system:time_start`. | Data definida em 1º de julho do ano, o que permite usar `filterDate` no script 02. |
| 5 | A máscara do Landsat não cobria fill, saturação nem reflectância fora de [0, 1]. | Bit 0 do `QA_PIXEL`, `QA_RADSAT` e faixa válida incluídos. |
| 6 | `bare_obs_count` ficava sem valor onde não havia observação de solo exposto. | `unmask(0)` |

## Pontos a acompanhar no script 02

- **Cobertura temporal:** o acervo TM do USGS sobre o Brasil é esparso em 1985–1988. Usar `n_obs_landsat` para descartar ou sinalizar amostras com poucas observações.
- **Cobertura dos índices minerais:** em floresta permanente eles ficam sem valor. Verificar a fração de amostras cobertas antes de usá-los como preditores.
- **Confusão ano × região × levantamento:** se cada ano de coleta vem de um único levantamento numa só região (ver script 00), o efeito da vegetação do ano se mistura ao do levantamento.
- **Vazamento:** MapBiomas Solo (granulometria, pedregosidade) e SoilGrids foram treinados em perfis que podem incluir os mesmos pontos do SoilData. Nesses pontos, as covariáveis de solo tendem a ser mais precisas que no restante do mapa, o que deixa a validação otimista.
