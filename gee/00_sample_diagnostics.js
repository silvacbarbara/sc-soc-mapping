/**
 * @name
 *   SOIL ORGANIC CARBON PREDICTION – 00 DIAGNÓSTICO DAS AMOSTRAS
 *   UNIVERSIDADE DE BRASÍLIA – UnB
 *
 * @author
 *   Bárbara Costa da Silva
 *
 * @description
 *   Diagnóstico das amostras de estoque de COS (g m⁻², 0–30 cm) antes de montar a matriz de
 *   treinamento: estrutura do asset, valores ausentes, locais com mais de um registro
 *   (camadas de um mesmo perfil, duplicatas ou reamostragens), precisão das coordenadas,
 *   distribuição do estoque por ano de coleta e por levantamento (dataset), e cruzamento
 *   com UBR e formas de terreno. Exporta duas tabelas para o Drive (análise no notebook):
 *   uma por registro e outra por local.
 *
 *   Unidades de análise:
 *     registro – uma linha do asset (pode ser uma camada de um perfil);
 *     local    – coordenada única (chave a 5 casas decimais, ~1 m).
 *   Estatísticas por registro dão peso maior a locais com vários registros; por isso o
 *   resumo do estoque é mostrado nas duas unidades.
 *
 *   Rode por partes: descomente os blocos de print um a um se o console ficar lento.
 */

// ============================================================================
// 01. CONFIGURAÇÃO
// ============================================================================

var SAMPLES_ASSET = 'projects/mapbiomas-brazil/assets/SOIL/POINTS/collection4/carbon/c04_2026_11_29_soildata_soc_modeling';
var basePath = 'projects/ee-babecsilva/assets/UNB-DOUTORADO/base/';
var UBR_ASSET = 'projects/mapbiomas-brazil/assets/ANCILLARY/EMBRAPA/UBR_un-basica-relevo-brasil';
var LANDFORM_ASSET = basePath + 'SC_LandForms';

// Nomes dos campos no asset. CONFERIR no print do bloco 02 e ajustar se necessário.
var F_STOCK = 'estoque';      // estoque de COS 0–30 cm (g m⁻²)
var F_YEAR = 'year';          // ano de coleta
var F_DATASET = 'dataset_id'; // levantamento de origem

// Campos de profundidade (cm). Deixe null se o asset não tiver: nesse caso cada registro já
// representa 0–30 cm e registros no mesmo local são duplicatas ou reamostragens, não camadas.
var F_DEPTH_TOP = null;       // ex.: 'profundidade_inicial'
var F_DEPTH_BOTTOM = null;    // ex.: 'profundidade_final'

// Distância (m) além do limite estadual em que pontos fora do polígono são tratados como
// imprecisão de coordenada no litoral/divisa, e não como pontos de outro estado.
var EDGE_BUFFER = 2000;

// Escala (m) para amostrar UBR e formas de terreno nos pontos.
var CONTEXT_SCALE = 30;

var area = ee.FeatureCollection(basePath + 'IBGE-2024-santa-catarina').geometry();
Map.centerObject(area, 7);
Map.addLayer(area, {color: 'FF0000'}, 'Santa Catarina', false);

var all = ee.FeatureCollection(SAMPLES_ASSET);
var samples = all.filterBounds(area);

// ============================================================================
// 02. ESTRUTURA DO ASSET E VALORES AUSENTES
// ============================================================================

print('Primeiras amostras (conferir nomes dos campos)', samples.limit(5));
print('Campos', samples.first().propertyNames());
print('Registros dentro do polígono de SC', samples.size());

// Pontos fora do polígono, mas a até EDGE_BUFFER m dele: candidatos a coordenada imprecisa
// (ex.: pontos no mar). Ficam fora da análise; avaliar se devem ser reposicionados.
var nearEdge = all.filterBounds(area.buffer(EDGE_BUFFER, 100)).filter(ee.Filter.bounds(area).not());
print('Fora do polígono, a até ' + EDGE_BUFFER + ' m (imprecisão provável)', nearEdge.size());
Map.addLayer(nearEdge, {color: '000000'}, 'Fora do polígono (borda)', false);

var missing = function (field) {
  return samples.filter(ee.Filter.notNull([field]).not()).size();
};
print('Registros sem estoque', missing(F_STOCK));
print('Registros sem ano', missing(F_YEAR));
print('Registros sem levantamento', missing(F_DATASET));
print('Registros com estoque <= 0', samples.filter(ee.Filter.lte(F_STOCK, 0)).size());

var requiredFields = [F_STOCK, F_YEAR, F_DATASET];
if (F_DEPTH_TOP) requiredFields.push(F_DEPTH_TOP);
if (F_DEPTH_BOTTOM) requiredFields.push(F_DEPTH_BOTTOM);

// Registros completos: base de todos os blocos seguintes.
var valid = samples.filter(ee.Filter.notNull(requiredFields));
print('Registros completos (usados daqui em diante)', valid.size());

// ============================================================================
// 03. COORDENADAS: CHAVES DE LOCAL E PRECISÃO
// ============================================================================

// Número de casas decimais: menor k (0–6) tal que x·10^k é inteiro; 7 indica mais de 6.
// Zeros finais não são distinguíveis (-27.50 conta como 1 casa), então a precisão
// pode ser subestimada.
function decimals(x) {
  var k = ee.Number(ee.List.sequence(0, 6).iterate(function (k, acc) {
    acc = ee.Number(acc);
    var scaled = x.multiply(ee.Number(10).pow(k));
    var isInt = scaled.subtract(scaled.round()).abs().lt(1e-6);
    return ee.Algorithms.If(acc.lt(0).and(isInt), k, acc);
  }, -1));
  return ee.Number(ee.Algorithms.If(k.lt(0), 7, k));
}

function coordKey(lon, lat, nDec) {
  var fmt = '%.' + nDec + 'f';
  return lon.format(fmt).cat('_').cat(lat.format(fmt));
}

// Grupos de ano (picos do histograma de coleta).
function yearGroup(y) {
  y = ee.Number(y);
  return ee.String(ee.Algorithms.If(y.lte(1990), '<=1990',
    ee.Algorithms.If(y.lte(2000), '1991-2000',
      ee.Algorithms.If(y.lte(2010), '2001-2010',
        ee.Algorithms.If(y.lte(2019), '2011-2019', '2020+')))));
}

var samplesK = valid.map(function (f) {
  var c = f.geometry().coordinates();
  var lon = ee.Number(c.get(0));
  var lat = ee.Number(c.get(1));
  return f.set({
    lon: lon,
    lat: lat,
    coord_key: coordKey(lon, lat, 5),   // ~1 m: mesmo local
    coord_key4: coordKey(lon, lat, 4),  // ~11 m: quase coincidentes
    coord_key3: coordKey(lon, lat, 3),  // ~110 m: mesma célula de ~100 m
    coord_decimais: decimals(lon).min(decimals(lat)),
    grupo_ano: yearGroup(f.get(F_YEAR))
  });
});

var nLocal = samplesK.aggregate_count_distinct('coord_key');
print('Locais únicos (~1 m)', nLocal);
print('Locais únicos (~11 m)', samplesK.aggregate_count_distinct('coord_key4'));
print('Locais únicos (~110 m)', samplesK.aggregate_count_distinct('coord_key3'));
print('Registros a mais que locais únicos (~1 m)', samplesK.size().subtract(nLocal));
// Se o nº de locais cai muito de ~1 m para ~11 m, há pontos do mesmo perfil com
// coordenadas levemente diferentes (arredondamento distinto entre levantamentos).

print('Casas decimais das coordenadas (frequência)', samplesK.aggregate_histogram('coord_decimais'));
// Referência: 2 casas ≈ 1,1 km; 3 ≈ 110 m; 4 ≈ 11 m; 5 ≈ 1 m. Pontos com 2–3 casas
// não sustentam covariáveis de 30–90 m (relevo) no pixel exato.

// ============================================================================
// 04. LOCAIS COM MAIS DE UM REGISTRO: CAMADAS, DUPLICATAS OU REAMOSTRAGENS
// ============================================================================

// Um registro por local + lista de todos os registros do local.
var locJoin = ee.Join.saveAll({matchesKey: 'registros'}).apply({
  primary: samplesK.distinct('coord_key'),
  secondary: samplesK,
  condition: ee.Filter.equals({leftField: 'coord_key', rightField: 'coord_key'})
});

var locations = ee.FeatureCollection(locJoin).map(function (loc) {

  var recs = ee.FeatureCollection(ee.List(loc.get('registros')));
  var n = recs.size();
  var nAnos = recs.aggregate_count_distinct(F_YEAR);
  var nDatasets = recs.aggregate_count_distinct(F_DATASET);
  var nEstoques = recs.aggregate_count_distinct(F_STOCK);
  var nProf = F_DEPTH_TOP ? recs.aggregate_count_distinct(F_DEPTH_TOP) : ee.Number(1);

  // Classificação do local (na ordem de prioridade):
  //   unico                       – um registro;
  //   perfil_multicamada          – profundidades distintas: camadas de um perfil;
  //   duplicata_exata             – mesmo valor de estoque repetido;
  //   reamostragem_temporal       – anos distintos (mesmo ponto revisitado);
  //   mesmo_ano_levantamentos     – mesmo ano, levantamentos distintos (provável compilação);
  //   mesmo_ano_mesmo_levantamento – repetições/réplicas dentro do mesmo levantamento.
  var tipo = ee.Algorithms.If(n.eq(1), 'unico',
    ee.Algorithms.If(nProf.gt(1), 'perfil_multicamada',
      ee.Algorithms.If(nEstoques.eq(1), 'duplicata_exata',
        ee.Algorithms.If(nAnos.gt(1), 'reamostragem_temporal',
          ee.Algorithms.If(nDatasets.gt(1), 'mesmo_ano_levantamentos',
            'mesmo_ano_mesmo_levantamento')))));

  var props = {
    coord_key: loc.get('coord_key'),
    lon: loc.get('lon'),
    lat: loc.get('lat'),
    coord_decimais: loc.get('coord_decimais'),
    n_registros: n,
    n_anos: nAnos,
    n_datasets: nDatasets,
    n_profundidades: nProf,
    ano_min: recs.aggregate_min(F_YEAR),
    ano_max: recs.aggregate_max(F_YEAR),
    estoque_min: recs.aggregate_min(F_STOCK),
    estoque_max: recs.aggregate_max(F_STOCK),
    estoque_mediana: recs.reduceColumns(ee.Reducer.median(), [F_STOCK]).get('median'),
    tipo_local: tipo
  };

  if (F_DEPTH_TOP && F_DEPTH_BOTTOM) {
    // Cobertura do perfil: as camadas precisam cobrir 0–30 cm para somar o estoque.
    props.prof_min = recs.aggregate_min(F_DEPTH_TOP);
    props.prof_max = recs.aggregate_max(F_DEPTH_BOTTOM);
    props.cobre_0_30 = ee.Number(recs.aggregate_min(F_DEPTH_TOP)).lte(0)
      .and(ee.Number(recs.aggregate_max(F_DEPTH_BOTTOM)).gte(30));
  }

  return ee.Feature(loc.geometry(), props);
});

print('Locais por tipo', locations.aggregate_histogram('tipo_local'));
print('Locais por nº de registros', locations.aggregate_histogram('n_registros'));

// Divergência do estoque entre registros de um mesmo local (exceto camadas, que
// naturalmente diferem): amplitude relativa = (máx − mín) / mediana.
var repeated = locations
  .filter(ee.Filter.gt('n_registros', 1))
  .filter(ee.Filter.neq('tipo_local', 'perfil_multicamada'))
  .map(function (f) {
    var amp = ee.Number(f.get('estoque_max')).subtract(f.get('estoque_min'))
      .divide(ee.Number(f.get('estoque_mediana')).max(1e-6));
    return f.set('amplitude_relativa', amp);
  });
print('Locais repetidos (não multicamada): amplitude relativa do estoque',
  repeated.reduceColumns(
    ee.Reducer.median().combine(ee.Reducer.percentile([75, 95]), null, true)
      .combine(ee.Reducer.max(), null, true),
    ['amplitude_relativa']));

if (F_DEPTH_TOP && F_DEPTH_BOTTOM) {
  var intervals = samplesK.map(function (f) {
    return f.set('intervalo', ee.Number(f.get(F_DEPTH_TOP)).format('%.0f')
      .cat('-').cat(ee.Number(f.get(F_DEPTH_BOTTOM)).format('%.0f')));
  });
  print('Intervalos de profundidade (cm)', intervals.aggregate_histogram('intervalo'));
  print('Perfis multicamada que cobrem 0–30 cm',
    locations.filter(ee.Filter.eq('tipo_local', 'perfil_multicamada'))
      .aggregate_histogram('cobre_0_30'));
}

// ============================================================================
// 05. ESTOQUE: RESUMO GERAL, POR ANO E POR LEVANTAMENTO
// ============================================================================

var statsReducer = ee.Reducer.count()
  .combine(ee.Reducer.mean(), null, true)
  .combine(ee.Reducer.median(), null, true)
  .combine(ee.Reducer.stdDev(), null, true)
  .combine(ee.Reducer.minMax(), null, true)
  .combine(ee.Reducer.percentile([1, 5, 25, 75, 95, 99]), null, true);

print('Estoque (g m⁻²): resumo por registro', samplesK.reduceColumns(statsReducer, [F_STOCK]));
// Por local usa a mediana dos registros. Só é o estoque 0–30 cm do local quando os
// registros não são camadas (sem F_DEPTH_*); para perfis multicamada, somar as camadas.
print('Estoque (g m⁻²): resumo por local (mediana dos registros)',
  locations.reduceColumns(statsReducer, ['estoque_mediana']));

print('Registros por ano', samplesK.aggregate_histogram(F_YEAR));
print('Registros por grupo de ano', samplesK.aggregate_histogram('grupo_ano'));
print('Estoque por ano (mediana e n)', samplesK.reduceColumns(
  ee.Reducer.median().combine(ee.Reducer.count(), null, true).group({groupField: 1, groupName: 'ano'}),
  [F_STOCK, F_YEAR]));

print('Registros por levantamento (dataset)', samplesK.aggregate_histogram(F_DATASET));
print('Estoque por levantamento (mediana e n)', samplesK.reduceColumns(
  ee.Reducer.median().combine(ee.Reducer.count(), null, true).group({groupField: 1, groupName: 'dataset'}),
  [F_STOCK, F_DATASET]));

// Cada levantamento pertence a um só ano? (ano × levantamento)
var yearDataset = samplesK.map(function (f) {
  return f.set('ano_dataset', ee.Number(f.get(F_YEAR)).int().format('%d')
    .cat(' | ').cat(ee.String(f.get(F_DATASET))));
});
print('Combinações ano | levantamento', yearDataset.aggregate_histogram('ano_dataset'));

// ============================================================================
// 06. CRUZAMENTO COM UBR E FORMAS DE TERRENO
// ============================================================================

var ubr = ee.Image(UBR_ASSET).select(0).rename('ubr_cod');
var landform = ee.Image(LANDFORM_ASSET).select(0).rename('lf_comp');
var context = ee.Image.cat([ubr, landform]);

// Com duas bandas e ee.Reducer.first(), as propriedades de saída recebem os nomes das
// bandas (ubr_cod, lf_comp). Pixel mascarado = propriedade ausente.
function addContext(fc) {
  return context.reduceRegions({
    collection: fc, reducer: ee.Reducer.first(), scale: CONTEXT_SCALE, tileScale: 4
  });
}

var samplesC = addContext(samplesK);
var locationsC = addContext(locations);

print('Locais sem UBR', locationsC.filter(ee.Filter.notNull(['ubr_cod']).not()).size());
print('Locais sem forma de terreno', locationsC.filter(ee.Filter.notNull(['lf_comp']).not()).size());

// Contagens por local: evita que perfis com muitos registros inflem uma classe.
print('Locais por UBR', locationsC.aggregate_histogram('ubr_cod'));
print('Locais por forma de terreno', locationsC.aggregate_histogram('lf_comp'));

// Grupo de ano × UBR (por registro): se cada grupo de ano se concentra em poucas UBR,
// ano e região se confundem.
var cross = samplesC.filter(ee.Filter.notNull(['ubr_cod'])).map(function (f) {
  return f.set('ano_ubr', ee.String(f.get('grupo_ano')).cat(' | UBR ')
    .cat(ee.Number(f.get('ubr_cod')).int().format('%d')));
});
print('Grupo de ano × UBR', cross.aggregate_histogram('ano_ubr'));

// ============================================================================
// 07. MAPA
// ============================================================================

var palette = {'<=1990': 'e41a1c', '1991-2000': '377eb8', '2001-2010': '4daf4a',
               '2011-2019': 'ff7f00', '2020+': '984ea3'};
Object.keys(palette).forEach(function (g) {
  Map.addLayer(samplesK.filter(ee.Filter.eq('grupo_ano', g)), {color: palette[g]}, 'Registros ' + g);
});

Map.addLayer(locations.filter(ee.Filter.gt('n_registros', 1)), {color: 'ffff00'},
  'Locais com mais de um registro', false);
Map.addLayer(ubr.clip(area).randomVisualizer(), {}, 'UBR', false);

// ============================================================================
// 08. EXPORTAÇÃO PARA O DRIVE (análise no notebook)
// ============================================================================

// Por registro. coord_key identifica o local: use-o como grupo na validação cruzada
// (GroupKFold) para que registros do mesmo local não fiquem em treino e teste.
Export.table.toDrive({
  collection: samplesC.map(function (f) { return f.setGeometry(null); }),
  description: 'diagnostico_amostras_c04_registros',
  folder: 'UNB_DOUTORADO',
  fileFormat: 'CSV'
});

// Por local (um por coord_key), com tipo do local e contexto de relevo.
Export.table.toDrive({
  collection: locationsC.map(function (f) { return f.setGeometry(null); }),
  description: 'diagnostico_amostras_c04_locais',
  folder: 'UNB_DOUTORADO',
  fileFormat: 'CSV'
});
