# 01 — Covariáveis ambientais: alterações V023 → V024

Script: `gee/01_environmental_covariates.js` (Google Earth Engine, JavaScript).
Saída: `projects/ee-babecsilva/assets/UNB-DOUTORADO/predictions/container_v024`.

A versão foi incrementada para não sobrescrever o asset `container_v023`.

## Erros que alteravam valores

| # | Seção | Problema na V023 | Correção na V024 |
|---|-------|------------------|------------------|
| 1 | 11, 12 | `ee.Terrain.slope/aspect` rodava na grade de exportação de 30 m sobre o MERIT DEM (90 m) reamostrado por vizinho mais próximo: declividade zero dentro de cada bloco de 90 m e degraus nas bordas. O TWI herdava o problema. | Derivadas calculadas na grade nativa (`dem.reproject(dem.projection())`), depois reamostradas bilinearmente para 30 m. |
| 2 | 14 | OGC: para cada ângulo eram exportados X e Y rotacionados, mas `Y_a = X_(a+90)` (ou o negativo). 6 das 12 bandas eram duplicatas exatas. | Apenas a coordenada x rotacionada por ângulo, como em Møller et al. (2020): `OGC_0 … OGC_150` (6 bandas). |
| 3 | 14 | Coordenadas obtidas por índice de pixel × 30 numa projeção `atScale`, sem garantia de alinhamento com a grade exportada. | `ee.Image.pixelCoordinates(EPSG:31982)` fornece metros diretamente. |
| 4 | 17 | Exportação sem `crs` (saía em EPSG:4326), inconsistente com a projeção usada nas OGCs. | `crs: 'EPSG:31982'` (SIRGAS 2000 / UTM 22S). |
| 5 | 09 | HiHydroSoil v2 é armazenado como inteiro × 10000; o fator de escala não era aplicado. | Fator 0,0001 aplicado (wcsat em m³/m³). **Conferir** no catálogo awesome-gee-community-catalog. |
| 6 | 12 | TWI usava largura de célula fixa de 92,77 m; a 27° S a largura E-O do pixel de 3″ é ~83 m. | Largura = √(área do pixel) na grade nativa do MERIT Hydro; TWI calculado inteiramente nessa grade. |
| 7 | 04 | `bare_obs_count` ficava mascarado (NA) onde não havia observação de solo exposto. | `unmask(0)`: 0 identifica pixels preenchidos com o composto geral. |

## Redundâncias removidas (variáveis idênticas ou transformações exatas)

| Removida | Motivo |
|----------|--------|
| `carbonate_proxy` | Fórmula idêntica a `clay_minerals` (SWIR1/SWIR2). O OLI não tem banda que resolva a feição de carbonato. |
| `hydroxyl_index` | Diferença normalizada das mesmas bandas: transformação monotônica de `clay_minerals`. |
| `slope` (%) | Transformação monotônica de `slope_deg`. |
| `aspect` (graus) | Variável circular (0 = 360) e já representada por `aspect_cos`, `aspect_sin`, `eastness`, `northness`. |
| `tmin`, `tmax` | `tmean = (tmin+tmax)/2` exatamente. Substituídas por `tmean` e `trange` (= tmax − tmin), mesma informação sem dependência linear. |
| `climatic_deficit` | No TerraClimate `def = pet − aet` por construção. Mantidos `pet` e `aet`. |
| `OGC_Y_*` | Ver erro 2. |

Remover dependências exatas não altera muito a acurácia de RF/XGBoost, mas altera a **importância das variáveis**, porque ela fica dividida entre as cópias. Isso pesa numa qualificação sobre relações solo–relevo.

## Circularidade com o alvo (decisão metodológica)

`soc` (SoilGrids), `ormc` (HiHydroSoil, derivado do SOC do SoilGrids) e `blacksoil` (FAO, solo preto definido por teor de COS) são predições ou definições do próprio COS. Como covariáveis, tendem a dominar a importância e a esconder o efeito do relevo e do material de origem.

Na V024 ficam **fora por padrão** (`includeSocDerivedProducts = false`). Para um experimento comparativo, com e sem elas, basta mudar o parâmetro para `true`.

## Outros ajustes

- Landsat: a máscara passou a incluir o bit de fill e `QA_RADSAT`. Reflectâncias fora de [0, 1] após a escala também são mascaradas. `filterMetadata`, que está obsoleto, foi trocado por `ee.Filter.lt`.
- Reamostragem bilinear para as covariáveis contínuas mais grossas que 30 m: TerraClimate, HiHydroSoil, Geomorpho90m, derivadas do MERIT e HAND. Mantêm vizinho mais próximo `lulc`, `blacksoil`, `drainage_area` e `twi` (linhas de drenagem).
- `precip_seasonality` em % (coeficiente de variação × 100, como o BIO15 do WorldClim).
- Comentários corrigidos: LULC é a Coleção 11 do MapBiomas, não a 10. Na granulometria, a média simples equivale à média ponderada porque as camadas têm a mesma espessura.
- Política de pirâmide `mode` também para `bare_obs_count` (e `blacksoil`, quando incluído).

## Pontos em aberto (não alterados)

- **Defasagem temporal**: o LULC é de 1997, e os índices espectrais cobrem 2020–2025. Convém que o ano do LULC case com o período de coleta das amostras de COS.
- **TWI × `cti`**: o `cti` do Geomorpho90m também é um TWI derivado do MERIT. As duas variáveis serão muito correlacionadas.
- **Proxies minerais**: nos pixels com `bare_obs_count = 0`, as razões descrevem a vegetação, não o solo. O limiar NDVI < 0,35 é permissivo. Uma alternativa mais restritiva é NDVI < 0,25 combinado com NBR2 < 0,075.
- **Unidades do SoilGrids gap-fill (MapBiomas)**: confirmar se os fatores de conversão (por exemplo, pH × 10, bdod em cg/cm³) já foram aplicados.
- Somente Landsat 8. O Landsat 9 (a partir de 2021-10) aumentaria o número de observações de solo exposto.
