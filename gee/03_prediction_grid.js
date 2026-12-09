/**
 * @name
 *   SOIL ORGANIC CARBON PREDICTION – 03 GRADE DE PREDIÇÃO (CSV PARA O NOTEBOOK)
 *   UNIVERSIDADE DE BRASÍLIA – UnB
 *
 * @author
 *   Bárbara Costa da Silva
 *
 * @description
 *   Exporta uma grade regular de pontos em Santa Catarina com as mesmas covariáveis da matriz
 *   de treinamento: mosaico estático (container_v024) + imagem dinâmica de MAP_YEAR.
 *   O notebook do Artigo 1 usa esta grade para:
 *     - kNNDM: distâncias entre a área de predição e as amostras;
 *     - mapas de predição dos seis modelos e da área de aplicabilidade (AOA).
 *   O espaçamento (GRID_SPACING) controla o tamanho do CSV: 1 km ≈ 95 mil pontos.
 *   Mapas finais a 90 m devem ser gerados com o modelo aplicado à imagem inteira, não por CSV.
 *
 * @version V024
 */

// ============================================================================
// 01. CONFIGURAÇÃO
// ============================================================================

var version = '024';
var MAP_YEAR = 2016;          // mesmo ano do mapa no script 01
var GRID_SPACING = 1000;      // m

var predPath = 'projects/ee-babecsilva/assets/UNB-DOUTORADO/predictions/';
var STATIC_ASSET = predPath + 'container_v' + version;
var DYNAMIC_ASSET = predPath + 'dinamico_v' + version;
var EXPORT_CRS = 'EPSG:31982';

var area = ee.FeatureCollection('projects/ee-babecsilva/assets/UNB-DOUTORADO/base/IBGE-2024-santa-catarina').geometry();
Map.centerObject(area, 7);

// ============================================================================
// 02. IMAGEM DO MAPA: ESTÁTICO + DINÂMICO DE MAP_YEAR
// ============================================================================

var dyn = ee.Image(ee.ImageCollection(DYNAMIC_ASSET).filter(ee.Filter.eq('year', MAP_YEAR)).first());
var image = ee.Image(STATIC_ASSET).addBands(dyn)
  .addBands(ee.Image.pixelLonLat().rename(['lon', 'lat']))
  .clip(area);

print('Bandas da grade', image.bandNames());

// ============================================================================
// 03. AMOSTRAGEM REGULAR E EXPORTAÇÃO
// ============================================================================

// sample() na escala GRID_SPACING toma um pixel a cada GRID_SPACING m. dropNulls: false mantém
// pontos com alguma covariável sem valor (o notebook imputa pela mediana do treino).
var grid = image.sample({
  region: area,
  projection: ee.Projection(EXPORT_CRS).atScale(GRID_SPACING),
  geometries: false,
  dropNulls: false,
  tileScale: 8
}).filter(ee.Filter.notNull(['lon', 'lat', 'elevation']));

print('Pontos da grade', grid.size());

Export.table.toDrive({
  collection: grid,
  description: 'grade_predicao_v' + version,
  folder: 'UNB_DOUTORADO',
  fileFormat: 'CSV'
});
