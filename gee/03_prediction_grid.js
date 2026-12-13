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
 *   Memória: nada é calculado no console (sem print de tamanho da coleção). O estado é
 *   recortado por uma máscara rasterizada (paint), e não por clip com o polígono detalhado,
 *   e a exportação é dividida em N_PARTS faixas de latitude, uma tarefa por faixa.
 *   O notebook lê e junta todos os arquivos grade_predicao_v024_parte*.csv.
 *
 * @version V025
 */

// ============================================================================
// 01. CONFIGURAÇÃO
// ============================================================================

var version = '025';               // container_v025: formas sem vazios e sem ±Infinity
var MAP_YEAR = 2016;          // mesmo ano do mapa no script 01
var GRID_SPACING = 1000;      // m
var N_PARTS = 4;              // faixas de latitude (tarefas). Aumente se ainda faltar memória.

var predPath = 'projects/ee-babecsilva/assets/UNB-DOUTORADO/predictions/';
var STATIC_ASSET = predPath + 'container_v' + version;
var DYNAMIC_ASSET = predPath + 'dinamico_v024';        // coleção dinâmica não mudou na V025
var EXPORT_CRS = 'EPSG:31982';

var state = ee.FeatureCollection('projects/ee-babecsilva/assets/UNB-DOUTORADO/base/IBGE-2024-santa-catarina');
Map.centerObject(state, 7);

// ============================================================================
// 02. IMAGEM DO MAPA: ESTÁTICO + DINÂMICO DE MAP_YEAR, MASCARADA PELO ESTADO
// ============================================================================

// Máscara do estado rasterizada: muito mais leve que clip() com o polígono detalhado.
var stateMask = ee.Image(0).byte().paint(state, 1);

var dyn = ee.Image(ee.ImageCollection(DYNAMIC_ASSET).filter(ee.Filter.eq('year', MAP_YEAR)).first());
var image = ee.Image(STATIC_ASSET).addBands(dyn)
  .addBands(ee.Image.pixelLonLat().rename(['lon', 'lat']))
  .updateMask(stateMask);

print('Bandas da grade', image.bandNames());   // só os nomes: não amostra nada

// ============================================================================
// 03. AMOSTRAGEM REGULAR E EXPORTAÇÃO EM FAIXAS
// ============================================================================

var proj = ee.Projection(EXPORT_CRS).atScale(GRID_SPACING);

// Faixas de latitude sobre o retângulo envolvente (lado do cliente, para criar uma tarefa por faixa).
var bounds = state.geometry().bounds(1000).coordinates().get(0).getInfo();
var lons = bounds.map(function (p) { return p[0]; });
var lats = bounds.map(function (p) { return p[1]; });
var west = Math.min.apply(null, lons), east = Math.max.apply(null, lons);
var south = Math.min.apply(null, lats), north = Math.max.apply(null, lats);
var step = (north - south) / N_PARTS;

for (var i = 0; i < N_PARTS; i++) {
  var stripe = ee.Geometry.Rectangle([west, south + i * step, east, south + (i + 1) * step], null, false);
  Map.addLayer(stripe, {color: '0000FF'}, 'Faixa ' + (i + 1), false);

  // sample() toma um pixel a cada GRID_SPACING m. dropNulls: false mantém pontos com alguma
  // covariável sem valor (o notebook imputa pela mediana do treino); o filtro em 'lon' remove
  // os pixels fora do estado (mascarados em todas as bandas).
  var part = image.sample({
    region: stripe,
    projection: proj,
    geometries: false,
    dropNulls: false,
    tileScale: 16
  }).filter(ee.Filter.notNull(['lon', 'lat']));

  Export.table.toDrive({
    collection: part,
    description: 'grade_predicao_v' + version + '_parte' + (i + 1),
    folder: 'UNB_DOUTORADO',
    fileNamePrefix: 'grade_predicao_v' + version + '_parte' + (i + 1),
    fileFormat: 'CSV'
  });
}
