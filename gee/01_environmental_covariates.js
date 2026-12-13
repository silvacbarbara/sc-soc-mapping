/**
 * @name
 *   SOIL ORGANIC CARBON PREDICTION – 01 CONTAINER (MOSAICO DE COVARIÁVEIS)
 *   UNIVERSIDADE DE BRASÍLIA – UnB
 *
 * @author
 *   Bárbara Costa da Silva
 *
 * @description
 *   Covariáveis ambientais contínuas para a predição do estoque de COS (0–30 cm) em Santa Catarina,
 *   organizadas segundo o modelo SCORPAN e, no relevo, segundo a escala (local, vertente, regional).
 *   Exportação a 90 m (EPSG:31982, SIRGAS 2000 / UTM 22S). Recorte: retângulo envolvente do estado.
 *
 *   V025 (dez/2026), em relação à V024/V025:
 *     1. Formas de relevo (lf_comp) sem pixels vazios. O asset SC_LandForms não tem classe em terreno plano,
 *        onde as curvaturas são nulas ou indefinidas (planícies costeiras). Regra: pixel sem classe com
 *        declividade < SLOPE_FLAT_PCT recebe Pl (6), critério de relevo plano (0 a 3 %) do Manual de
 *        Descrição e Coleta de Solo no Campo; os pixels sem classe restantes recebem a moda da vizinhança 3 x 3.
 *     2. Valores não finitos (±Infinity, NaN). As curvaturas de Brasil_Cur_15x15_SC têm ±Infinity em terreno
 *        plano (divisão por zero), que o CSV exporta como texto (" -Infinity"). Curvaturas não finitas
 *        recebem 0 (superfície plana); nas demais bandas, valores não finitos viram ausentes (máscara).
 *     3. A coleção dinâmica (vegetação e LULC por ano) não mudou: os scripts 02 e 03 continuam lendo
 *        dinamico_v024. Só o mosaico estático é reexportado (container_v025).
 *
 *   Na Etapa 1 da tese o relevo entra em três níveis: atributos locais (Geomorpho90m, 3 x 3), formas de relevo
 *   (lf_comp, 15 x 15) e contexto regional (elevation, dev_magnitude, dev_scale, rough_magnitude, rough_scale).
 *   As demais bandas de relevo continuam exportadas, mas não entram no modelo.
 *   Sem reprojeção explícita. As camadas de 30 m (Landsat, SoilGrids gap-fill, MapBiomas Solo e
 *   LULC) passam antes por uma análise de vizinhança 3 x 3 na resolução nativa (média; moda no
 *   LULC), de modo que o pixel tomado na exportação a 90 m representa ~90 x 90 m, e não um
 *   único pixel de 30 m. Camadas de 90 m ou mais grossas são exportadas como estão.
 *
 *   SAÍDAS
 *     predictions/container_v025 .................. covariáveis estáticas (uma imagem)
 *     predictions/dinamico_v024/veg_<ano> ......... índices de vegetação e LULC por ano de coleta (inalterada)
 *   Treinamento (script 02): estático + imagem do ano de coleta de cada amostra.
 *   Mapa: estático + imagem de MAP_YEAR.
 *
 * @version V025
 *
 * BANDAS, GRUPO E JUSTIFICATIVA (usar no notebook B)
 *   Solo (s) ........... bdod, cec, cfvo, phh2o, clay_fraction, sand_fraction, silt_fraction,
 *                        stoniness_50, stoniness_90, wcsat
 *                        -> propriedades da matriz do solo; SEM covariáveis derivadas de COS.
 *   Clima (c) .......... tmean, temp_range, precipitation, precip_seasonality (WorldClim V1, 1 km)
 *                        -> controle regional de entrada e decomposição; contraparte do relevo regional.
 *   Organismos (o) ..... ndvi, evi, ndmi, gcvi, gli, nbr, brightness, cosri  [COLEÇÃO DINÂMICA:
 *                        uma imagem por ano de coleta, Landsat ano ± 1, TM/ETM+ harmonizado ao OLI]
 *                        -> cobertura vegetal próxima ao período de amostragem.
 *   Uso e cobertura .... lulc  [COLEÇÃO DINÂMICA: MapBiomas Coleção 11, classification_<ano>]
 *                        -> CATEGÓRICA: tratar como fator no modelo (ou agrupar classes).
 *   Material de origem (p) iron_oxide, ferrous_iron, clay_minerals, ndvi_min
 *                        (Landsat 8/9, 2013–2024, observação de menor NDVI em cada pixel)
 *                        -> proxies espectrais da mineralogia; tratados como estáticos.
 *   Relevo local ....... slope, aspect_sin, aspect_cos, eastness, northness, convergence,
 *                        roughness, vrm, tpi, pcurv, tcurv                    (janela 3 x 3)
 *   Relevo vertente .... curv_long, curv_cross, curv_min, curv_max (15 x 15), cti, spi,
 *                        midSlope, valleydepth, hand, tpi_1000m, sd_1000m
 *   Relevo regional .... elevation, dev_magnitude, dev_scale, rough_magnitude, rough_scale,
 *                        tpi_5000m, sd_5000m, tpi_15000m, sd_15000m, log_drainage_area
 *   Posição (n) ........ OGC_0, OGC_30, OGC_60, OGC_90, OGC_120, OGC_150
 *   Contexto ........... lf_comp, ubr_cod  (NÃO são preditoras: usadas na validação por unidade
 *                        de relevo e na análise dos resíduos)
 *   Controle ........... n_obs_landsat (dinâmica; NÃO é preditora)
 */

// ============================================================================
// 01. CONFIGURAÇÃO
// ============================================================================

var version = '025';

// Anos de coleta das amostras (histograma do asset c04_2026_11_29_soildata_soc_modeling em SC).
// O bloco 01b confere se todos os anos do asset estão nesta lista.
var SAMPLE_YEARS = [1985, 1986, 1987, 1988, 1995, 1997, 1999, 2004, 2005, 2006, 2008, 2016, 2023];
var WINDOW = 1;               // composição Landsat em ano ± WINDOW
var MAP_YEAR = 2016;          // ano da cobertura vegetal usado no mapa final (declarar no texto)
var EXPORT_STATIC = true;     // mosaico estático (uma tarefa)
var EXPORT_DYNAMIC = false;    // V025: a coleção dinâmica não mudou; os scripts 02 e 03 leem dinamico_v024
var MINERAL_START = 2013;     // índices minerais: Landsat 8/9 (estáticos)
var MINERAL_END = 2024;

var SAMPLES_ASSET = 'projects/mapbiomas-brazil/assets/SOIL/POINTS/collection4/carbon/c04_2026_11_29_soildata_soc_modeling';
var F_YEAR = 'ano';           // mesmo nome usado no script 00

// MapBiomas Coleção 11 (1985–2024): uma banda classification_<ano> por ano.
var LULC_ASSET = 'projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_coverage_v3';

var basePath = 'projects/ee-babecsilva/assets/UNB-DOUTORADO/base/';
var polygon = ee.FeatureCollection(basePath + 'IBGE-2024-santa-catarina').geometry();
var region = polygon.bounds(1);   // retângulo envolvente: sem recorte pela linha de costa

var CURV_ASSET = basePath + 'Brasil_Cur_15x15_SC';
// As formas de terreno usam as curvaturas mínima e máxima (informado: b3 = mínima, b4 = máxima).
var CURV_BANDS = ['b1', 'b2', 'b3', 'b4'];
var CURV_NAMES = ['curv_long', 'curv_cross', 'curv_min', 'curv_max'];
var CURV_SCALE = 100000;

var TERRAIN_MS_ASSET = basePath + 'terreno_multiescala_v1';
var LANDFORM_ASSET = basePath + 'SC_LandForms';
// Relevo plano: declividade de 0 a 3 % (Santos et al., Manual de Descrição e Coleta de Solo no Campo).
// A declividade abaixo está em %, calculada do MERIT DEM.
var SLOPE_FLAT_PCT = 3;
var UBR_ASSET = 'projects/mapbiomas-brazil/assets/ANCILLARY/EMBRAPA/UBR_un-basica-relevo-brasil';

// Grade de saída: 90 m em SIRGAS 2000 / UTM 22S (pixels quadrados em metros, mesma projeção das OGC).
var EXPORT_CRS = 'EPSG:31982';
var EXPORT_SCALE = 90;

// Projeção dos compostos Landsat (median/qualityMosaic não têm projeção própria e, sem ela,
// seriam calculados direto na grade de 90 m da exportação): UTM 22 (o WRS-2 usa a zona norte
// também no hemisfério sul), 30 m.
var LANDSAT_PROJ = ee.Projection('EPSG:32622').atScale(30);

// Análise de vizinhança 3 x 3 (raio de 1 pixel = 90 x 90 m a 30 m), feita na projeção nativa
// da imagem. Contínuas: média; categóricas: moda. Mantém os nomes das bandas.
function neighborhood90(image) {
  return image.focalMean({radius: 1, kernelType: 'square', units: 'pixels'});
}
function neighborhood90Mode(image) {
  return image.focalMode({radius: 1, kernelType: 'square', units: 'pixels'});
}

Map.centerObject(polygon, 7);

var dem = ee.Image('MERIT/DEM/v1_0_3').select('dem').rename('elevation');

// ============================================================================
// 01b. CONFERÊNCIA DOS ANOS DE COLETA
// ============================================================================

var assetYears = ee.FeatureCollection(SAMPLES_ASSET).filterBounds(polygon)
  .aggregate_array(F_YEAR).map(function (y) { return ee.Number(y).round(); }).distinct().sort();
print('Anos de coleta no asset (SC)', assetYears);
// Deve ser vazia: anos sem imagem dinâmica deixam as amostras sem índices de vegetação.
print('Anos do asset ausentes em SAMPLE_YEARS', assetYears.removeAll(SAMPLE_YEARS));

// ============================================================================
// 02. SOLO – SOILGRIDS, MAPBIOMAS SOLO C4, HIHYDROSOIL (sem derivadas de COS)
// ============================================================================

// Média ponderada pela espessura para 0–30 cm: 0–5 (1/6), 5–15 (2/6), 15–30 cm (3/6).
// CONFERIR: bandas 0, 1 e 2 correspondem a 0–5, 5–15 e 15–30 cm.
var soilGridPath = 'projects/mapbiomas-workspace/SOLOS/COVARIAVEIS/ISRIC_SOILGRIDS_30M_GAPFILL/';
function sg030(name) {
  var im = ee.Image(soilGridPath + name + '_30m');
  return im.select(0).multiply(1 / 6).add(im.select(1).multiply(2 / 6)).add(im.select(2).multiply(3 / 6))
    .rename(name);
}

var soilPath = 'projects/mapbiomas-public/assets/brazil/soil/collection4/';
function gran(name) {   // camadas 0–10, 10–20, 20–30 cm: mesma espessura, média simples
  var folder = soilPath + 'mapbiomas_brazil_collection4_soil_psd_' + name + '_v1/' + name;
  return ee.Image(folder + '_000_010_v1').select(0)
    .add(ee.Image(folder + '_010_020_v1').select(0))
    .add(ee.Image(folder + '_020_030_v1').select(0))
    .divide(3).rename(name);
}
var stonPath = soilPath + 'mapbiomas_brazil_collection4_soil_psd_stoniness_v1/';

// Camadas de 30 m: vizinhança 3 x 3 aplicada a cada uma (cada fonte tem a sua projeção).
var soil30 = ee.Image.cat([
  sg030('bdod'), sg030('cec'), sg030('cfvo'), sg030('phh2o'),
  gran('clay_fraction'), gran('sand_fraction'), gran('silt_fraction'),
  ee.Image(stonPath + 'soil_depth_stoniness_50_v1').select(0).rename('stoniness_50'),
  ee.Image(stonPath + 'soil_depth_stoniness_90_v1').select(0).rename('stoniness_90')
].map(function (im) { return neighborhood90(im); }));

// HiHydroSoil v2 (250 m) é armazenado como inteiro × 10000: fator 0,0001 -> m³/m³.
// CONFERIR no catálogo awesome-gee-community-catalog. Não muda o ajuste de modelos de
// árvore (transformação linear), mas muda as unidades em gráficos e tabelas.
var hhs = 'projects/sat-io/open-datasets/HiHydroSoilv2_0/wcsat/WCsat_';
var wcsat = ee.Image(hhs + '0-5cm_M_250m').multiply(1 / 6)
  .add(ee.Image(hhs + '5-15cm_M_250m').multiply(2 / 6))
  .add(ee.Image(hhs + '15-30cm_M_250m').multiply(3 / 6))
  .multiply(0.0001)
  .rename('wcsat');

var soil = soil30.addBands(wcsat);

// ============================================================================
// 03. CLIMA – WORLDCLIM V1 (1960–1990, 30")
// ============================================================================

var wc = ee.Image('WORLDCLIM/V1/BIO');
var climate = ee.Image.cat([
  wc.select('bio01').multiply(0.1).rename('tmean'),        // °C
  wc.select('bio07').multiply(0.1).rename('temp_range'),   // °C
  wc.select('bio12').rename('precipitation'),               // mm/ano
  wc.select('bio15').rename('precip_seasonality')           // CV, %
]);

// ============================================================================
// 04. LANDSAT C2 L2 HARMONIZADO (Landsat 5, 7, 8 e 9)
// ============================================================================

var COMMON = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
var TM_BANDS = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'];
var OLI_BANDS = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];

// Harmonização ETM+ -> OLI (Roy et al., 2016, regressão OLS), aplicada também ao TM (aproximação
// usual: os coeficientes foram ajustados para o ETM+). As amostras vão de 1985 a 2023, então os
// índices de anos diferentes precisam estar na mesma escala radiométrica.
var ROY_SLOPE = ee.Image.constant([0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071]).rename(COMMON);
var ROY_ITCP = ee.Image.constant([0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172]).rename(COMMON);

function prep(bands, toOli) {
  return function (image) {
    var qa = image.select('QA_PIXEL');
    var clear = qa.bitwiseAnd(1 << 0).eq(0)                                        // fill
      .and(qa.bitwiseAnd(1 << 1).eq(0)).and(qa.bitwiseAnd(1 << 2).eq(0))         // nuvem dilatada, cirrus
      .and(qa.bitwiseAnd(1 << 3).eq(0)).and(qa.bitwiseAnd(1 << 4).eq(0))         // nuvem, sombra
      .and(qa.bitwiseAnd(1 << 5).eq(0))                                          // neve
      .and(image.select('QA_RADSAT').eq(0));                                     // saturação
    var sr = image.select(bands).multiply(0.0000275).add(-0.2).rename(COMMON);
    if (toOli) sr = sr.multiply(ROY_SLOPE).add(ROY_ITCP);
    // Reflectância fisicamente inválida (< 0 ou > 1) em qualquer banda.
    var valid = sr.reduce(ee.Reducer.min()).gt(0).and(sr.reduce(ee.Reducer.max()).lte(1));
    // A álgebra de imagens descarta as propriedades: sem copyProperties, filterDate
    // posterior (ex.: janela do ETM+) eliminaria todas as imagens.
    return ee.Image(sr.updateMask(clear.and(valid))
      .copyProperties(image, ['system:time_start', 'SPACECRAFT_ID']));
  };
}

function landsat(id, bands, toOli, start, end) {
  return ee.ImageCollection(id).filterBounds(region).filterDate(start, end)
    .filter(ee.Filter.lt('CLOUD_COVER', 80)).map(prep(bands, toOli));
}

// Todas as imagens de um intervalo de anos (o sensor é escolhido pela data de cada coleção).
function landsatYears(y0, y1) {
  var start = y0 + '-01-01', end = (y1 + 1) + '-01-01';
  return landsat('LANDSAT/LT05/C02/T1_L2', TM_BANDS, true, start, end)
    .merge(landsat('LANDSAT/LE07/C02/T1_L2', TM_BANDS, true, start, end)
      .filterDate('1999-01-01', '2003-05-31'))                       // ETM+ antes da falha do SLC
    .merge(landsat('LANDSAT/LC08/C02/T1_L2', OLI_BANDS, false, start, end))
    .merge(landsat('LANDSAT/LC09/C02/T1_L2', OLI_BANDS, false, start, end));
}

// ============================================================================
// 05. ORGANISMOS – ÍNDICES DE VEGETAÇÃO POR ANO DE COLETA (COLEÇÃO DINÂMICA)
// ============================================================================

// Uma imagem por ano de coleta, composta pela mediana de YEAR ± WINDOW. O script 02 extrai, em cada
// amostra, os índices do seu ano; o mapa usa a imagem de MAP_YEAR. A mesma imagem leva o
// LULC do MapBiomas do ano de coleta (banda categórica 'lulc'). Índices calculados a 30 m e
// suavizados pela vizinhança 3 x 3; LULC pela moda 3 x 3 (classe dominante em ~90 m).
function vegetationYear(year) {
  var col = landsatYears(year - WINDOW, year + WINDOW);
  var s = col.median().setDefaultProjection(LANDSAT_PROJ);
  var b = s.select('blue'), g = s.select('green'), r = s.select('red');
  var n = s.select('nir'), s1 = s.select('swir1'), s2 = s.select('swir2');
  var lulc = neighborhood90Mode(
    ee.Image(LULC_ASSET).select('classification_' + year).rename('lulc'));
  var indices = neighborhood90(ee.Image.cat([
    n.subtract(r).divide(n.add(r)).rename('ndvi'),
    s.expression('2.5 * ((n - r) / (n + 6 * r - 7.5 * b + 1))', {n: n, r: r, b: b}).rename('evi'),
    n.subtract(s1).divide(n.add(s1)).rename('ndmi'),
    n.divide(g.max(0.001)).subtract(1).rename('gcvi'),
    g.multiply(2).subtract(r).subtract(b).divide(g.multiply(2).add(r).add(b)).rename('gli'),
    n.subtract(s2).divide(n.add(s2)).rename('nbr'),
    r.pow(2).add(n.pow(2)).sqrt().rename('brightness'),
    s.expression('((b + g) / (r + n)) * ((n - r) / (n + r))', {b: b, g: g, r: r, n: n}).rename('cosri'),
    col.select('red').count().rename('n_obs_landsat')       // controle de qualidade (não é preditora)
  ]).setDefaultProjection(LANDSAT_PROJ));
  return indices.addBands(lulc).toFloat().set({
    year: year,
    'system:time_start': ee.Date.fromYMD(year, 7, 1).millis()
  });
}

// ============================================================================
// 06. MATERIAL DE ORIGEM – ÍNDICES MINERAIS DE SOLO EXPOSTO (Landsat 8/9)
// ============================================================================

// A mineralogia é estável no tempo: usa-se o período OLI (2013–2024). Em cada pixel, toma-se a
// observação com MENOR NDVI (a mais próxima de solo exposto naquele local), sem limiar nem máscara,
// para que os índices existam em todo o estado. Observações com NDVI < 0 (água) são descartadas.
// 'ndvi_min' registra o NDVI da observação usada: indica quão exposto estava o solo na composição.
// Onde ndvi_min é alto (floresta permanente), as razões descrevem o dossel e não o solo; áreas
// urbanas e afloramentos também têm NDVI baixo sem serem solo. Avaliar com ndvi_min e lulc.
var mStart = MINERAL_START + '-01-01';
var mEnd = (MINERAL_END + 1) + '-01-01';
var oli = landsat('LANDSAT/LC08/C02/T1_L2', OLI_BANDS, false, mStart, mEnd)
  .merge(landsat('LANDSAT/LC09/C02/T1_L2', OLI_BANDS, false, mStart, mEnd))
  .map(function (im) {
    var ndvi = im.normalizedDifference(['nir', 'red']).rename('ndvi_min');
    return im.addBands(ndvi).addBands(ndvi.multiply(-1).rename('neg_ndvi')).updateMask(ndvi.gte(0));
  });
var bm = oli.qualityMosaic('neg_ndvi');   // máximo de -NDVI = menor NDVI

// Razões a 30 m, depois vizinhança 3 x 3.
var minerals = neighborhood90(ee.Image.cat([
  bm.select('red').divide(bm.select('blue').max(0.001)).rename('iron_oxide'),       // óxidos de Fe3+
  bm.select('swir1').divide(bm.select('nir').max(0.001)).rename('ferrous_iron'),    // Fe2+
  bm.select('swir1').divide(bm.select('swir2').max(0.001)).rename('clay_minerals'), // argilominerais (OH)
  bm.select('ndvi_min')
]).setDefaultProjection(LANDSAT_PROJ));

// ============================================================================
// 07. RELEVO – LOCAL (3 x 3), VERTENTE E REGIONAL
// ============================================================================

function geomorpho(name, outputName) {
  return ee.ImageCollection('projects/sat-io/open-datasets/Geomorpho90m/' + name)
    .filterBounds(region).mosaic().select('b1').rename(outputName);
}

var meritHydro = ee.Image('MERIT/Hydro/v1_0_1');
var terrainMS = ee.Image(TERRAIN_MS_ASSET);

// Declividade em %, do MERIT DEM (mesmo MDE do Geomorpho90m). Usada também na regra do relevo plano.
var slopePct = ee.Terrain.slope(dem).multiply(Math.PI / 180).tan().multiply(100).rename('slope');

// Valores não finitos: abs(x) < 1e30 é falso para ±Infinity e para NaN.
function isFinite(image) {
  return image.abs().lt(1e30);
}

var reliefLocal = ee.Image.cat([
  slopePct,
  geomorpho('aspect-sine', 'aspect_sin'), geomorpho('aspect-cosine', 'aspect_cos'),
  geomorpho('eastness', 'eastness'), geomorpho('northness', 'northness'),
  geomorpho('convergence', 'convergence'), geomorpho('roughness', 'roughness'),
  geomorpho('vrm', 'vrm'), geomorpho('tpi', 'tpi'),
  geomorpho('pcurv', 'pcurv'), geomorpho('tcurv', 'tcurv')
]);

// Curvaturas 15 x 15: ±Infinity em terreno plano (divisão por zero) -> 0, superfície plana.
var curvRaw = ee.Image(CURV_ASSET).select(CURV_BANDS, CURV_NAMES).multiply(CURV_SCALE);
var curv = curvRaw.where(isFinite(curvRaw).not(), 0);

var reliefHillslope = ee.Image.cat([
  curv,
  geomorpho('cti', 'cti'), geomorpho('spi', 'spi'),
  ee.Image(basePath + 'SC_MERIT-MIDSLOPE-POSITION').select('b1').rename('midSlope'),
  ee.Image(basePath + 'SC_MERIT-VALLEY-DEPTH').select('b1').rename('valleydepth'),
  meritHydro.select('hnd').rename('hand'),
  terrainMS.select(['tpi_1000m', 'sd_1000m'])
]);

var reliefRegional = ee.Image.cat([
  dem,
  geomorpho('dev-magnitude', 'dev_magnitude'), geomorpho('dev-scale', 'dev_scale'),
  geomorpho('rough-magnitude', 'rough_magnitude'), geomorpho('rough-scale', 'rough_scale'),
  terrainMS.select(['tpi_5000m', 'sd_5000m', 'tpi_15000m', 'sd_15000m']),
  meritHydro.select('upa').max(1e-4).log10().rename('log_drainage_area')   // km², log10
]);

// ============================================================================
// 08. POSIÇÃO ESPACIAL – COORDENADAS GEOGRÁFICAS OBLÍQUAS (Møller et al., 2020)
// ============================================================================

// Uma banda por ângulo: OGC_θ = x·cos θ + y·sen θ, x e y em metros (EPSG:31982),
// centrados no centroide do estado. Ângulos 0–150°.
var utm = ee.Projection('EPSG:31982');
var xy = ee.Image.pixelCoordinates(utm);
var c0 = polygon.centroid(1000).transform(utm, 1).coordinates();
var xc = xy.select('x').subtract(ee.Number(c0.get(0)));
var yc = xy.select('y').subtract(ee.Number(c0.get(1)));
var ogcs = ee.Image.cat([0, 30, 60, 90, 120, 150].map(function (a) {
  var rad = a * Math.PI / 180;
  return xc.multiply(Math.cos(rad)).add(yc.multiply(Math.sin(rad))).rename('OGC_' + a);
}));

// ============================================================================
// 09. CONTEXTO (não preditoras): FORMAS DE TERRENO E UBR
// ============================================================================

// Formas de relevo sem pixels vazios (V025):
//   1) pixel sem classe e declividade < SLOPE_FLAT_PCT -> Pl (6), relevo plano;
//   2) pixel ainda sem classe -> moda da vizinhança 3 x 3 (classes válidas vizinhas);
//   3) restrito à área com MDE (o mar continua sem dado).
var lfRaw = ee.Image(LANDFORM_ASSET).select(0).rename('lf_comp');
var lfFlat = lfRaw.unmask(ee.Image.constant(6).updateMask(slopePct.lt(SLOPE_FLAT_PCT)).rename('lf_comp'));
var lfFilled = lfFlat.unmask(lfFlat.focalMode({radius: 1, kernelType: 'square', units: 'pixels'}))
  .updateMask(dem.mask())
  .rename('lf_comp');

var context = ee.Image.cat([
  lfFilled,
  ee.Image(UBR_ASSET).select(0).rename('ubr_cod')
]);

// Conferência: pixels de terra sem forma antes e depois do preenchimento (grade de 900 m, só para checar).
var land = dem.mask().clip(polygon);
function semForma(lf) {
  return land.and(lf.mask().not()).rename('n').reduceRegion({
    reducer: ee.Reducer.sum(), geometry: polygon, scale: 900, maxPixels: 1e10, tileScale: 4
  }).get('n');
}
print('Pixels de terra sem forma (900 m): antes', semForma(lfRaw), 'depois', semForma(lfFilled));
Map.addLayer(lfRaw.mask().not().selfMask().clip(polygon), {palette: ['red']}, 'Sem forma no asset original', false);
Map.addLayer(lfFilled.clip(polygon), {min: 1, max: 6, palette: ['8c510a', 'd8b365', 'f6e8c3', 'c7eae5', '5ab4ac', '01665e']},
  'Formas de relevo preenchidas', false);

// ============================================================================
// 10. EXPORTAÇÃO: MOSAICO ESTÁTICO + COLEÇÃO DINÂMICA (UM ANO POR IMAGEM)
// ============================================================================

var predPath = 'projects/ee-babecsilva/assets/UNB-DOUTORADO/predictions/';
// CRIAR antes (Assets > New > Image collection): predictions/dinamico_v024
var dynPath = predPath + 'dinamico_v' + version + '/';

var staticMosaic = ee.Image.cat([
  soil, climate, minerals, reliefLocal, reliefHillslope, reliefRegional, ogcs, context
]).toFloat();
// Nenhum valor não finito sai na exportação: o que restar vira ausente, banda a banda.
staticMosaic = staticMosaic.updateMask(isFinite(staticMosaic));

var mapVeg = vegetationYear(MAP_YEAR);

print('Bandas do mosaico estático', staticMosaic.bandNames());
print('Bandas dinâmicas (por ano)', mapVeg.bandNames());

Map.addLayer(staticMosaic.select('tmean'), {min: 10, max: 22, palette: ['2c7bb6', 'ffffbf', 'd7191c']}, 'tmean', false);
Map.addLayer(staticMosaic.select('iron_oxide'), {min: 0.8, max: 2.5, palette: ['blue', 'white', 'red']}, 'Óxidos de ferro', false);
Map.addLayer(mapVeg.select('ndvi'), {min: -0.2, max: 0.9, palette: ['brown', 'yellow', 'green']}, 'NDVI ' + MAP_YEAR, false);
Map.addLayer(vegetationYear(1986).select('ndvi'), {min: -0.2, max: 0.9, palette: ['brown', 'yellow', 'green']}, 'NDVI 1986', false);
// Anos 1985–1988: o acervo TM do USGS sobre o Brasil é esparso nesse período. Conferir
// n_obs_landsat; pixels com 0–2 observações dão índices pouco confiáveis.
Map.addLayer(vegetationYear(1986).select('n_obs_landsat'), {min: 0, max: 20, palette: ['red', 'yellow', 'green']}, 'Nº de observações 1986', false);

if (EXPORT_STATIC) {
  Export.image.toAsset({
    image: staticMosaic,
    description: 'container_estatico_v' + version,
    assetId: predPath + 'container_v' + version,          // nome lido pelos scripts 02 e 03
    crs: EXPORT_CRS,
    scale: EXPORT_SCALE,
    region: region,
    maxPixels: 1e13,
    pyramidingPolicy: {'.default': 'mean', 'lf_comp': 'mode', 'ubr_cod': 'mode'}
  });
}

if (EXPORT_DYNAMIC) {
  SAMPLE_YEARS.concat(SAMPLE_YEARS.indexOf(MAP_YEAR) < 0 ? [MAP_YEAR] : []).forEach(function (y) {
    Export.image.toAsset({
      image: vegetationYear(y),
      description: 'dinamico_v' + version + '_' + y,
      assetId: dynPath + 'veg_' + y,
      crs: EXPORT_CRS,
      scale: EXPORT_SCALE,
      region: region,
      maxPixels: 1e13,
      pyramidingPolicy: {'.default': 'mean', 'lulc': 'mode'}
    });
  });
}
