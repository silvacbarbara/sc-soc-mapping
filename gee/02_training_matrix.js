/**
 * @name
 *   SOIL ORGANIC CARBON PREDICTION – 02 MATRIZ DE TREINAMENTO
 *   UNIVERSIDADE DE BRASÍLIA – UnB
 *
 * @author
 *   Bárbara Costa da Silva
 *
 * @description
 *   Extrai, em cada amostra de estoque de COS, as covariáveis do mosaico estático
 *   (container_v024) e da imagem dinâmica do SEU ano de coleta (dinamico_v024/veg_<ano>:
 *   índices de vegetação e LULC). A extração é feita por ano: as amostras de cada ano
 *   recebem a imagem daquele ano.
 *
 *   A matriz é exportada no nível de REGISTRO (uma linha por amostra/profundidade), com:
 *     coord_key  – local (coordenada a ~1 m, mesma chave do script 00);
 *     pixel_key  – pixel de 90 m: registros no mesmo pixel têm covariáveis idênticas;
 *     n_na       – nº de covariáveis sem valor no registro;
 *     veg_ok     – 1 se a imagem do ano teve pelo menos MIN_OBS_LANDSAT observações.
 *   Nada é descartado aqui: a agregação por local/perfil (ver script 00), o tratamento de
 *   valores ausentes e os filtros de qualidade ficam para o notebook. Use coord_key ou
 *   pixel_key como grupo na validação cruzada (GroupKFold), para que registros do mesmo
 *   local ou pixel não fiquem em treino e teste ao mesmo tempo.
 *
 * @version V026
 */

// ============================================================================
// 01. CONFIGURAÇÃO
// ============================================================================

var version = '026';               // container_v026: formas sem vazios e sem ±Infinity
print('Versão em processamento', version);

var predPath = 'projects/ee-babecsilva/assets/UNB-DOUTORADO/predictions/';
var STATIC_ASSET = predPath + 'container_v' + version;
var DYNAMIC_ASSET = predPath + 'dinamico_v024';        // ImageCollection veg_<ano>; não mudou na V026
var dirout = 'projects/ee-babecsilva/assets/UNB-DOUTORADO/trainings/';

// Mesmo asset e mesmos campos do script 00.
var SAMPLES_ASSET = 'projects/mapbiomas-brazil/assets/SOIL/POINTS/collection4/carbon/c04_2026_11_29_soildata_soc_modeling';
var F_STOCK = 'carbono_gm2';  // estoque de COS 0–30 cm (g m⁻²)
var F_YEAR = 'ano';           // ano de coleta
var F_DATASET = 'id';         // levantamento de origem
var F_DEPTH = 'profundidade'; // profundidade da amostra

// Mesma lista do script 01: uma imagem dinâmica por ano.
var SAMPLE_YEARS = [1985, 1986, 1987, 1988, 1995, 1997, 1999, 2004, 2005, 2006, 2008, 2016, 2023];

// Mesma grade da exportação do script 01.
var EXPORT_CRS = 'EPSG:31982';
var EXPORT_SCALE = 90;

// Mínimo de observações Landsat na composição do ano (ano ± 1) para confiar nos índices.
var MIN_OBS_LANDSAT = 3;

var area = ee.FeatureCollection('projects/ee-babecsilva/assets/UNB-DOUTORADO/base/IBGE-2024-santa-catarina').geometry();
Map.centerObject(area, 7);
Map.addLayer(area, {color: 'FF0000'}, 'Santa Catarina', false);

// ============================================================================
// 02. MOSAICOS
// ============================================================================

var staticMosaic = ee.Image(STATIC_ASSET);
var dynamic = ee.ImageCollection(DYNAMIC_ASSET);

print('Mosaico estático', staticMosaic);
print('Coleção dinâmica', dynamic);
print('Anos na coleção dinâmica', dynamic.aggregate_array('year').sort());

// Pixel de 90 m da grade de exportação: identifica registros que caem no mesmo pixel.
var pixelId = ee.Image.pixelCoordinates(ee.Projection(EXPORT_CRS).atScale(EXPORT_SCALE))
  .floor().rename(['px', 'py']);

// Imagem completa de um ano: estático + dinâmico do ano + identificador de pixel.
function yearImage(year) {
  var dyn = ee.Image(dynamic.filter(ee.Filter.eq('year', year)).first());
  return staticMosaic.addBands(dyn).addBands(pixelId);
}

// Nomes das covariáveis (estático + dinâmico), lidos de um ano qualquer.
var bands = yearImage(SAMPLE_YEARS[0]).bandNames().removeAll(['px', 'py']);
print('Covariáveis extraídas', bands.size(), bands);

// ============================================================================
// 03. AMOSTRAS
// ============================================================================

var samples = ee.FeatureCollection(SAMPLES_ASSET)
  .filterBounds(area)
  .filter(ee.Filter.notNull([F_STOCK, F_YEAR, F_DATASET, F_DEPTH]))
  .map(function (f) {
    var c = f.geometry().coordinates();
    var lon = ee.Number(c.get(0));
    var lat = ee.Number(c.get(1));
    return ee.Feature(f.geometry(), {
      estoque: f.get(F_STOCK),
      ano: ee.Number(f.get(F_YEAR)).round(),
      dataset_id: f.get(F_DATASET),
      profundidade: f.get(F_DEPTH),
      lon: lon,
      lat: lat,
      coord_key: lon.format('%.5f').cat('_').cat(lat.format('%.5f'))
    });
  });

print('Registros completos em SC', samples.size());
print('Registros por ano', samples.aggregate_histogram('ano'));

// Registros cujo ano não tem imagem dinâmica: ficam fora da matriz. Deve ser 0.
var semImagem = samples.filter(ee.Filter.inList('ano', SAMPLE_YEARS).not());
print('Registros sem imagem dinâmica do ano (excluídos)', semImagem.size());
print('Anos sem imagem dinâmica', semImagem.aggregate_array('ano').distinct());

Map.addLayer(samples, {color: '0000FF'}, 'Amostras');

// ============================================================================
// 04. EXTRAÇÃO POR ANO
// ============================================================================

// reduceRegions com first(): mantém todas as amostras; covariável mascarada no pixel fica
// sem valor (em vez de a amostra ser descartada, como no sampleRegions).
var training = ee.FeatureCollection(SAMPLE_YEARS.map(function (year) {
  return yearImage(year).reduceRegions({
    collection: samples.filter(ee.Filter.eq('ano', year)),
    reducer: ee.Reducer.first(),
    crs: EXPORT_CRS,
    scale: EXPORT_SCALE,
    tileScale: 8
  });
})).flatten();

// Chaves e indicadores de qualidade.
training = training.map(function (f) {
  var nNa = bands.map(function (b) {
    return ee.Algorithms.If(ee.Algorithms.IsEqual(f.get(b), null), 1, 0);
  }).reduce(ee.Reducer.sum());
  var nObs = f.get('n_obs_landsat');
  var vegOk = ee.Algorithms.If(ee.Algorithms.IsEqual(nObs, null), 0,
    ee.Number(nObs).gte(MIN_OBS_LANDSAT));
  return f.set({
    pixel_key: ee.Number(f.get('px')).format('%.0f').cat('_')
      .cat(ee.Number(f.get('py')).format('%.0f')),
    n_na: nNa,
    veg_ok: vegOk
  });
});

print('Primeiro registro da matriz', training.first());
print('Registros na matriz', training.size());

// ============================================================================
// 05. DIAGNÓSTICO
// ============================================================================

print('Registros completos (n_na = 0)', training.filter(ee.Filter.eq('n_na', 0)).size());
print('Registros por nº de covariáveis sem valor', training.aggregate_histogram('n_na'));

// Covariáveis sem valor: quantos registros perdem cada uma.
print('Registros sem valor, por covariável', ee.Dictionary.fromLists(bands, bands.map(function (b) {
  return training.filter(ee.Filter.notNull([b]).not()).size();
})));

// Qualidade da vegetação dinâmica por ano (anos 1985–1988 tendem a ter poucas cenas).
print('Registros com veg_ok = 0, por ano',
  training.filter(ee.Filter.eq('veg_ok', 0)).aggregate_histogram('ano'));
print('n_obs_landsat por ano (mediana e mínimo)', training.reduceColumns(
  ee.Reducer.median().combine(ee.Reducer.min(), null, true).group({groupField: 1, groupName: 'ano'}),
  ['n_obs_landsat', 'ano']));

// Registros que dividem o mesmo pixel de 90 m (covariáveis idênticas).
var nPix = training.aggregate_count_distinct('pixel_key');
print('Pixels de 90 m distintos', nPix);
print('Locais distintos (~1 m)', training.aggregate_count_distinct('coord_key'));
print('Registros a mais que pixels', training.size().subtract(nPix));

print('Estoque de COS (g m⁻²)', training.reduceColumns({
  reducer: ee.Reducer.count()
    .combine(ee.Reducer.mean(), null, true)
    .combine(ee.Reducer.median(), null, true)
    .combine(ee.Reducer.stdDev(), null, true)
    .combine(ee.Reducer.minMax(), null, true),
  selectors: ['estoque']
}));

print('LULC das amostras (classe MapBiomas, ano de coleta)', training.aggregate_histogram('lulc'));

// ============================================================================
// 06. EXPORTAÇÃO
// ============================================================================

// Asset (com geometria) para uso no Earth Engine.
Export.table.toAsset({
  collection: training,
  description: 'trainings_v' + version,
  assetId: dirout + 'trainings_v' + version
});

// CSV para o notebook (lon/lat já estão nas colunas).
Export.table.toDrive({
  collection: training.map(function (f) { return f.setGeometry(null); }),
  description: 'trainings_v' + version + '_csv',
  folder: 'UNB_DOUTORADO',
  fileFormat: 'CSV'
});
