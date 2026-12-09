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
 *   treinamento: estrutura do asset, valores ausentes, profundidade das amostras, locais com
 *   mais de um registro (camadas de um mesmo perfil, duplicatas ou reamostragens), precisão
 *   das coordenadas,
 *   distribuição do estoque por ano de coleta e por levantamento (dataset), e cruzamento
 *   com UBR e formas de terreno. Exporta duas tabelas para o Drive (análise no notebook):
 *   uma por registro e outra por local.
 *
 *   Unidades de análise:
 *     registro – uma linha do asset: uma amostra numa profundidade ('profundidade');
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

var F_DEPTH = 'profundidade'; // profundidade da amostra (número ou intervalo; ver bloco 03)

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
print('Registros sem profundidade', missing(F_DEPTH));
print('Registros com estoque <= 0', samples.filter(ee.Filter.lte(F_STOCK, 0)).size());

// Registros completos: base de todos os blocos seguintes.
var valid = samples.filter(ee.Filter.notNull([F_STOCK, F_YEAR, F_DATASET, F_DEPTH]));
print('Registros completos (usados daqui em diante)', valid.size());

// ============================================================================
// 03. PROFUNDIDADE
// ============================================================================

// Tipo do campo: Number (ex.: 10, 20, 30) ou String (ex.: '0-10'). Os demais blocos
// funcionam com os dois tipos.
print('Tipo do campo profundidade', ee.Algorithms.ObjectType(valid.first().get(F_DEPTH)));
print('Registros por profundidade', valid.aggregate_histogram(F_DEPTH));

// Se 'estoque' é o estoque 0–30 cm do perfil, ele não deveria mudar de forma sistemática
// com a profundidade. Se a mediana cai com a profundidade, cada registro é o estoque de
// uma camada, e o estoque 0–30 cm do local é a soma das camadas.
print('Estoque por profundidade (mediana, p25, p75 e n)', valid.reduceColumns(
  ee.Reducer.median()
    .combine(ee.Reducer.percentile([25, 75]), null, true)
    .combine(ee.Reducer.count(), null, true)
    .group({groupField: 1, groupName: 'profundidade'}),
  [F_STOCK, F_DEPTH]));

// Os levantamentos usam a mesma convenção de profundidade?
var depthLabel = function (f) { return ee.String.encodeJSON(f.get(F_DEPTH)); };
print('Profundidade | levantamento', valid.map(function (f) {
  return f.set('prof_dataset', depthLabel(f).cat(' | ').cat(ee.String(f.get(F_DATASET))));
}).aggregate_histogram('prof_dataset'));

// ============================================================================
// 04. COORDENADAS: CHAVES DE LOCAL E PRECISÃO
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
// 05. LOCAIS COM MAIS DE UM REGISTRO: CAMADAS (PROFUNDIDADE), DUPLICATAS OU REAMOSTRAGENS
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
  var nProf = recs.aggregate_count_distinct(F_DEPTH);

  // Maior nº de registros numa mesma profundidade do local: > 1 indica repetição
  // (duplicata, reamostragem ou réplica) além das camadas.
  var maxPorProf = ee.Number(ee.Dictionary(recs.aggregate_histogram(F_DEPTH))
    .values().reduce(ee.Reducer.max()));

  // Profundidades presentes no local, ordenadas (texto JSON, ex.: [10,20,30]).
  var profundidades = ee.String.encodeJSON(recs.aggregate_array(F_DEPTH).distinct().sort());

  // Classificação do local (na ordem de prioridade):
  //   unico                         – um registro;
  //   perfil_multicamada            – profundidades distintas, uma amostra por profundidade;
  //   multicamada_com_repeticao     – profundidades distintas e alguma profundidade repetida;
  //   duplicata_exata               – mesma profundidade, mesmo valor de estoque;
  //   reamostragem_temporal         – mesma profundidade, anos distintos;
  //   mesmo_ano_levantamentos       – mesma profundidade e ano, levantamentos distintos;
  //   mesmo_ano_mesmo_levantamento  – mesma profundidade, ano e levantamento (réplicas).
  var tipo = ee.Algorithms.If(n.eq(1), 'unico',
    ee.Algorithms.If(nProf.gt(1),
      ee.Algorithms.If(maxPorProf.gt(1), 'multicamada_com_repeticao', 'perfil_multicamada'),
      ee.Algorithms.If(nEstoques.eq(1), 'duplicata_exata',
        ee.Algorithms.If(nAnos.gt(1), 'reamostragem_temporal',
          ee.Algorithms.If(nDatasets.gt(1), 'mesmo_ano_levantamentos',
            'mesmo_ano_mesmo_levantamento')))));

  return ee.Feature(loc.geometry(), {
    coord_key: loc.get('coord_key'),
    lon: loc.get('lon'),
    lat: loc.get('lat'),
    coord_decimais: loc.get('coord_decimais'),
    n_registros: n,
    n_anos: nAnos,
    n_datasets: nDatasets,
    n_profundidades: nProf,
    max_registros_por_prof: maxPorProf,
    profundidades: profundidades,
    ano_min: recs.aggregate_min(F_YEAR),
    ano_max: recs.aggregate_max(F_YEAR),
    estoque_min: recs.aggregate_min(F_STOCK),
    estoque_max: recs.aggregate_max(F_STOCK),
    estoque_mediana: recs.reduceColumns(ee.Reducer.median(), [F_STOCK]).get('median'),
    tipo_local: tipo
  });
});

print('Locais por tipo', locations.aggregate_histogram('tipo_local'));
print('Locais por nº de registros', locations.aggregate_histogram('n_registros'));
print('Locais por nº de profundidades', locations.aggregate_histogram('n_profundidades'));
// Combinações de profundidade por local: mostra quais conjuntos de camadas existem
// (ex.: [0-10,10-20,20-30] completo vs. perfis com camadas faltando).
print('Combinações de profundidade por local', locations.aggregate_histogram('profundidades'));

// Locais de profundidade única: o estoque varia entre registros repetidos?
// Amplitude relativa = (máx − mín) / mediana.
var repeated = locations
  .filter(ee.Filter.gt('n_registros', 1))
  .filter(ee.Filter.eq('n_profundidades', 1))
  .map(function (f) {
    var amp = ee.Number(f.get('estoque_max')).subtract(f.get('estoque_min'))
      .divide(ee.Number(f.get('estoque_mediana')).max(1e-6));
    return f.set('amplitude_relativa', amp);
  });
print('Repetições numa só profundidade: amplitude relativa do estoque',
  repeated.reduceColumns(
    ee.Reducer.median().combine(ee.Reducer.percentile([75, 95]), null, true)
      .combine(ee.Reducer.max(), null, true),
    ['amplitude_relativa']));

// ============================================================================
// 06. ESTOQUE: RESUMO GERAL, POR ANO E POR LEVANTAMENTO
// ============================================================================

var statsReducer = ee.Reducer.count()
  .combine(ee.Reducer.mean(), null, true)
  .combine(ee.Reducer.median(), null, true)
  .combine(ee.Reducer.stdDev(), null, true)
  .combine(ee.Reducer.minMax(), null, true)
  .combine(ee.Reducer.percentile([1, 5, 25, 75, 95, 99]), null, true);

print('Estoque (g m⁻²): resumo por registro', samplesK.reduceColumns(statsReducer, [F_STOCK]));
// Por local: só locais com uma profundidade, onde a mediana dos registros representa o
// local. Em locais multicamada a mediana mistura camadas e não tem significado; o valor
// do local depende de como 'estoque' se relaciona com a profundidade (bloco 03).
print('Estoque (g m⁻²): resumo por local de profundidade única (mediana dos registros)',
  locations.filter(ee.Filter.eq('n_profundidades', 1))
    .reduceColumns(statsReducer, ['estoque_mediana']));

print('Registros por ano', samplesK.aggregate_histogram(F_YEAR));
print('Registros por grupo de ano', samplesK.aggregate_histogram('grupo_ano'));
// A convenção de profundidade mudou ao longo do tempo?
print('Grupo de ano | profundidade', samplesK.map(function (f) {
  return f.set('ano_prof', ee.String(f.get('grupo_ano')).cat(' | ').cat(depthLabel(f)));
}).aggregate_histogram('ano_prof'));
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
// 07. CRUZAMENTO COM UBR E FORMAS DE TERRENO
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
// 08. MAPA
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
// 09. EXPORTAÇÃO PARA O DRIVE (análise no notebook)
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
