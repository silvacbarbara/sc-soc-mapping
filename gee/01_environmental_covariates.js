/**
 * @name
 *   SOIL ORGANIC CARBON PREDICTION
 *   UNIVERSIDADE DE BRASILIA - UnB
 *
 * @author
 *   Barbara Costa da Silva
 *
 * @description
 *   Environmental covariates for SOC stock prediction in Santa Catarina.
 *   Variables are organized according to the SCORPAN framework.
 *
 *   Changes from V023 are documented in docs/01_environmental_covariates_changelog.md.
 *
 * @version V024
 */

// ============================================================================
// 01. CONFIGURATION
// ============================================================================

var version = '024';
var curvature = '15x15';

var startDate = '2020-07-01';
var endDate = '2025-08-01';

var climateStartYear = 1991;
var climateEndYear = 2020;

// Output grid: SIRGAS 2000 / UTM zone 22S, 30 m.
var exportCrs = 'EPSG:31982';
var exportScale = 30;

// NDVI threshold used to screen relatively bare-soil Landsat observations.
var bareSoilNdviThreshold = 0.35;

// Products that are themselves SOC predictions or are defined from SOC
// (SoilGrids SOC, HiHydroSoil ORMC, FAO Black Soil). Including them as
// predictors makes the model partly circular and masks soil-relief
// relationships in variable-importance analyses. Set to true only for
// a comparison run.
var includeSocDerivedProducts = false;

var polygon = ee.FeatureCollection(
  'projects/ee-babecsilva/assets/UNB-DOUTORADO/base/IBGE-2024-santa-catarina'
).geometry();

var exportRegion = polygon.bounds(1);

Map.addLayer(polygon, {}, 'Santa Catarina', false);

// Covariates coarser than the 30 m output grid are resampled bilinearly
// (continuous variables only) to avoid blocky artefacts at 30 m.
function bilinear(image) {
  return image.resample('bilinear');
}

// ============================================================================
// 02. LANDSAT 8 COLLECTION 2 - LEVEL 2
// ============================================================================

// Landsat 8 spectral bands.
var landsatBands = [
  'SR_B2', // Blue
  'SR_B3', // Green
  'SR_B4', // Red
  'SR_B5', // NIR
  'SR_B6', // SWIR1
  'SR_B7'  // SWIR2
];

// Mask fill, dilated cloud, cirrus, cloud, cloud shadow and snow
// (QA_PIXEL bits 0-5), plus radiometrically saturated pixels.
function maskLandsat(image) {

  var qa = image.select('QA_PIXEL');

  var mask = qa.bitwiseAnd(parseInt('111111', 2)).eq(0)
    .and(image.select('QA_RADSAT').eq(0));

  return image.updateMask(mask);
}

// Apply Landsat Collection 2 scale factors and mask physically invalid
// reflectance values (outside 0-1).
function applyScaleFactors(image) {

  var optical = image.select('SR_B.*')
    .multiply(0.0000275)
    .add(-0.2);

  var validReflectance = optical.select(landsatBands)
    .reduce(ee.Reducer.min()).gt(0)
    .and(optical.select(landsatBands).reduce(ee.Reducer.max()).lte(1));

  return image.addBands(optical, null, true)
    .updateMask(validReflectance);
}

var landsatCollection = ee.ImageCollection(
  'LANDSAT/LC08/C02/T1_L2'
)
  .filterDate(startDate, endDate)
  .filterBounds(polygon)
  .filter(ee.Filter.lt('CLOUD_COVER', 80))
  .map(maskLandsat)
  .map(applyScaleFactors)
  .select(landsatBands);

// General spectral composite.
var landsat = landsatCollection.median();

// ============================================================================
// 03. SPECTRAL INDICES
// ============================================================================

var blue = landsat.select('SR_B2');
var green = landsat.select('SR_B3');
var red = landsat.select('SR_B4');
var nir = landsat.select('SR_B5');
var swir1 = landsat.select('SR_B6');
var swir2 = landsat.select('SR_B7');

// Normalized Difference Vegetation Index.
var ndvi = nir.subtract(red)
  .divide(nir.add(red))
  .rename('ndvi');

// Enhanced Vegetation Index.
var evi = landsat.expression(
  '2.5 * ((nir - red) / (nir + 6 * red - 7.5 * blue + 1))',
  {
    nir: nir,
    red: red,
    blue: blue
  }
).rename('evi');

// Normalized Difference Water Index (Green-NIR, McFeeters).
var ndwi = green.subtract(nir)
  .divide(green.add(nir))
  .rename('ndwi');

// Normalized Difference Moisture Index.
var ndmi = nir.subtract(swir1)
  .divide(nir.add(swir1))
  .rename('ndmi');

// Green Chlorophyll Vegetation Index.
var gcvi = nir.divide(green.max(0.001))
  .subtract(1)
  .rename('gcvi');

// Brightness Index (Red-NIR).
var brightness = red.pow(2)
  .add(nir.pow(2))
  .sqrt()
  .rename('brightness');

// Green Leaf Index.
var gli = green.multiply(2)
  .subtract(red)
  .subtract(blue)
  .divide(
    green.multiply(2).add(red).add(blue)
  )
  .rename('gli');

// Normalized Burn Ratio.
var nbr = nir.subtract(swir2)
  .divide(nir.add(swir2))
  .rename('nbr');

// Combined Spectral Response Index.
var cosri = landsat.expression(
  '((blue + green) / (red + nir)) * ((nir - red) / (nir + red))',
  {
    blue: blue,
    green: green,
    red: red,
    nir: nir
  }
).rename('cosri');

var spectralMosaic = ee.Image.cat([
  ndvi,
  evi,
  ndwi,
  ndmi,
  gcvi,
  brightness,
  gli,
  nbr,
  cosri
]);

print('Vegetation spectral indices', spectralMosaic);

// ============================================================================
// 04. SPECTRAL MINERALOGICAL PROXIES
// ============================================================================

// Identify relatively bare-soil observations.
// This is a spectral screening procedure, not a direct mineralogical map.

var bareSoilCollection = landsatCollection.map(function(image) {

  var imageNdvi = image.normalizedDifference([
    'SR_B5',
    'SR_B4'
  ]);

  return image.updateMask(imageNdvi.lt(bareSoilNdviThreshold));

});

// Median composite of relatively bare-soil observations.
var bareSoilMedian = bareSoilCollection.median();

// Fill pixels without bare-soil observations with the general composite.
// In those pixels the ratios describe the vegetated surface, not the soil:
// bare_obs_count (0 = filled pixel) must be used to qualify the proxies.
var mineralComposite = bareSoilMedian.unmask(landsat);

var bareObservationCount = bareSoilCollection
  .select('SR_B4')
  .count()
  .unmask(0)
  .rename('bare_obs_count');

var mineralBlue = mineralComposite.select('SR_B2');
var mineralRed = mineralComposite.select('SR_B4');
var mineralNir = mineralComposite.select('SR_B5');
var mineralSwir1 = mineralComposite.select('SR_B6');
var mineralSwir2 = mineralComposite.select('SR_B7');

// Ferric iron oxide spectral ratio (Red / Blue).
var ironOxide = mineralRed
  .divide(mineralBlue.max(0.001))
  .rename('iron_oxide');

// Ferrous iron spectral ratio (SWIR1 / NIR).
var ferrousIron = mineralSwir1
  .divide(mineralNir.max(0.001))
  .rename('ferrous_iron');

// Clay / hydroxyl-bearing mineral spectral ratio (SWIR1 / SWIR2).
// V023 also exported 'carbonate_proxy' (identical SWIR1 / SWIR2 ratio) and
// 'hydroxyl_index' (normalized difference of the same two bands, a
// monotonic transform of this ratio). Both were removed as redundant;
// Landsat OLI has no band able to separate carbonate absorption features.
var clayMinerals = mineralSwir1
  .divide(mineralSwir2.max(0.001))
  .rename('clay_minerals');

var mineralIndices = ee.Image.cat([
  ironOxide,
  ferrousIron,
  clayMinerals,
  bareObservationCount
]);

print('Mineralogical spectral proxies', mineralIndices);

Map.addLayer(
  ironOxide.clip(polygon),
  {min: 0.5, max: 2.5, palette: ['blue', 'white', 'red']},
  'Iron oxide proxy',
  false
);

// ============================================================================
// 05. SOIL PROPERTIES - SOILGRIDS
// ============================================================================

// SoilGrids depth-weighted aggregation for 0-30 cm.
// Bands 0, 1 and 2 are assumed to be the 0-5, 5-15 and 15-30 cm intervals.
// Weights are the interval thickness divided by 30 cm (5/30, 10/30, 15/30).

var soilGridPath =
  'projects/mapbiomas-workspace/SOLOS/COVARIAVEIS/ISRIC_SOILGRIDS_30M_GAPFILL/';

var soilProperties = [
  'bdod',
  'cec',
  'cfvo',
  'phh2o'
];

if (includeSocDerivedProducts) {
  soilProperties.push('soc');
}

var soilGridImages = soilProperties.map(function(name) {

  var image = ee.Image(soilGridPath + name + '_30m');

  return image.select(0).multiply(1 / 6)
    .add(image.select(1).multiply(2 / 6))
    .add(image.select(2).multiply(3 / 6))
    .rename(name)
    .toFloat();

});

var soilGrid = ee.Image.cat(soilGridImages);

// ============================================================================
// 06. MAPBIOMAS SOIL COLLECTION 4 - GRANULOMETRY
// ============================================================================

var soilPath =
  'projects/mapbiomas-public/assets/brazil/soil/collection4/';

// Three intervals of equal thickness (10 cm): the arithmetic mean is
// the thickness-weighted mean for 0-30 cm.
var depths = [
  '000_010',
  '010_020',
  '020_030'
];

function loadGranulometry(folder, prefix, outputName) {

  var images = depths.map(function(depth) {

    return ee.Image(
      soilPath + folder + '/' +
      prefix + '_' + depth + '_v1'
    ).select(0);

  });

  return ee.ImageCollection.fromImages(images)
    .mean()
    .setDefaultProjection(images[0].projection())
    .rename(outputName)
    .toFloat();

}

var clay = loadGranulometry(
  'mapbiomas_brazil_collection4_soil_psd_clay_fraction_v1',
  'clay_fraction',
  'clay_fraction'
);

var sand = loadGranulometry(
  'mapbiomas_brazil_collection4_soil_psd_sand_fraction_v1',
  'sand_fraction',
  'sand_fraction'
);

var silt = loadGranulometry(
  'mapbiomas_brazil_collection4_soil_psd_silt_fraction_v1',
  'silt_fraction',
  'silt_fraction'
);

// ============================================================================
// 07. MAPBIOMAS SOIL COLLECTION 4 - STONINESS
// ============================================================================

// Depth to dominant stoniness (50% coarse fragments by volume).
var stoniness50 = ee.Image(
  soilPath +
  'mapbiomas_brazil_collection4_soil_psd_stoniness_v1/soil_depth_stoniness_50_v1'
).select(0).rename('stoniness_50');

// Depth to extreme stoniness (90% coarse fragments by volume).
var stoniness90 = ee.Image(
  soilPath +
  'mapbiomas_brazil_collection4_soil_psd_stoniness_v1/soil_depth_stoniness_90_v1'
).select(0).rename('stoniness_90');

var stoniness = ee.Image.cat([
  stoniness50,
  stoniness90
]).toFloat();

Map.addLayer(
  stoniness50.clip(polygon),
  {min: 0, max: 100, palette: ['red', 'yellow', 'green']},
  'Stoniness 50%',
  false
);

// ============================================================================
// 08. BLACK SOIL (SOC-derived, see includeSocDerivedProducts)
// ============================================================================

// FAO Global Black Soil map: black soils are defined from SOC content,
// so this layer is SOC-derived. Kept at nearest-neighbour resampling.
var blackSoil = ee.Image(
  'projects/mapbiomas-workspace/SOLOS/COVARIAVEIS/FAO_2022_BLACKSOIL_1KM'
).select(0).rename('blacksoil');

// ============================================================================
// 09. HIHYDROSOIL V2 - HYDROLOGICAL SOIL PROPERTIES
// ============================================================================

// HiHydroSoil v2 stores values as integers multiplied by 10000:
// a 0.0001 scale factor is applied to recover physical units.
// Weighted mean for 0-30 cm using the 0-5, 5-15 and 15-30 cm intervals.

var hiHydroPath = 'projects/sat-io/open-datasets/HiHydroSoilv2_0/';
var hiHydroScale = 0.0001;

function loadHiHydroSoil(folder, prefix, outputName) {

  var layer = function(depth) {
    return bilinear(
      ee.Image(hiHydroPath + folder + '/' + prefix + '_' + depth + '_M_250m')
        .select(0)
    );
  };

  return layer('0-5cm').multiply(1 / 6)
    .add(layer('5-15cm').multiply(2 / 6))
    .add(layer('15-30cm').multiply(3 / 6))
    .multiply(hiHydroScale)
    .rename(outputName)
    .toFloat();

}

// Saturated water content (m3/m3).
var wcSat = loadHiHydroSoil('wcsat', 'WCsat', 'wcsat');

// Organic matter content (SOC-derived, see includeSocDerivedProducts).
var ormc = loadHiHydroSoil('ormc', 'ORMC', 'ormc');

var soilLayers = [
  soilGrid,
  clay,
  sand,
  silt,
  stoniness,
  wcSat
];

if (includeSocDerivedProducts) {
  soilLayers.push(blackSoil);
  soilLayers.push(ormc);
}

var soilCovariates = ee.Image.cat(soilLayers);

print('Soil covariates', soilCovariates);

// ============================================================================
// 10. CLIMATE - TERRACLIMATE
// ============================================================================

// Long-term climate normals: 1991-2020.
// TerraClimate native spatial resolution is approximately 4.6 km.

// Apply scale factors and bilinear resampling.
function scaleClimate(image) {

  var temperature = image.select(['tmmn', 'tmmx'])
    .multiply(0.1);

  var waterBalance = image.select([
    'aet', 'def', 'pet', 'soil'
  ]).multiply(0.1);

  var vaporPressureDeficit = image.select('vpd')
    .multiply(0.01);

  var pdsi = image.select('pdsi')
    .multiply(0.01);

  return bilinear(
    image
      .addBands(temperature, null, true)
      .addBands(waterBalance, null, true)
      .addBands(vaporPressureDeficit, null, true)
      .addBands(pdsi, null, true)
  );

}

var climateCollection = ee.ImageCollection(
  'IDAHO_EPSCOR/TERRACLIMATE'
)
  .filterDate(
    climateStartYear + '-01-01',
    (climateEndYear + 1) + '-01-01'
  )
  .map(scaleClimate);

// Annual climate statistics.
// Exact linear dependencies of V023 were removed:
//   tmean = (tmin + tmax) / 2  -> exported as tmean and trange (tmax - tmin);
//   def   = pet - aet          -> climatic_deficit removed (pet and aet kept).
var climateYears = ee.List.sequence(
  climateStartYear,
  climateEndYear
);

var annualClimate = ee.ImageCollection.fromImages(
  climateYears.map(function(year) {

    year = ee.Number(year);

    var annual = climateCollection.filterDate(
      ee.Date.fromYMD(year, 1, 1),
      ee.Date.fromYMD(year.add(1), 1, 1)
    );

    var precipitation = annual.select('pr')
      .sum()
      .rename('precipitation');

    var pet = annual.select('pet')
      .sum()
      .rename('pet');

    var aet = annual.select('aet')
      .sum()
      .rename('aet');

    var tmin = annual.select('tmmn').mean();
    var tmax = annual.select('tmmx').mean();

    var tmean = tmin.add(tmax)
      .divide(2)
      .rename('tmean');

    var trange = tmax.subtract(tmin)
      .rename('trange');

    var soilMoisture = annual.select('soil')
      .mean()
      .rename('soil_moisture');

    var vpd = annual.select('vpd')
      .mean()
      .rename('vpd');

    var pdsi = annual.select('pdsi')
      .mean()
      .rename('pdsi');

    return ee.Image.cat([
      precipitation,
      tmean,
      trange,
      pet,
      aet,
      soilMoisture,
      vpd,
      pdsi
    ]).set('year', year);

  })
);

// Mean annual values across the climatological period.
var climate = annualClimate.mean().toFloat();

// Monthly precipitation climatology.
var climateMonths = ee.List.sequence(1, 12);

var monthlyPrecipitation = ee.ImageCollection.fromImages(
  climateMonths.map(function(month) {

    return climateCollection
      .filter(ee.Filter.calendarRange(month, month, 'month'))
      .select('pr')
      .mean()
      .rename('monthly_precip');

  })
);

// Precipitation seasonality (coefficient of variation, %; WorldClim BIO15).
var precipitationSeasonality = monthlyPrecipitation
  .reduce(ee.Reducer.stdDev())
  .divide(
    monthlyPrecipitation.mean()
  )
  .multiply(100)
  .rename('precip_seasonality')
  .toFloat();

climate = climate.addBands(precipitationSeasonality);

print('Climate covariates', climate);

// ============================================================================
// 11. GEOMORPHOMETRIC VARIABLES
// ============================================================================

// MERIT DEM (3 arc-second, ~90 m).
var dem = ee.Image('MERIT/DEM/v1_0_3')
  .select('dem')
  .rename('elevation');

// Terrain derivatives are computed on the native DEM grid. Without the
// reprojection, ee.Terrain would run on the 30 m export grid over a
// nearest-neighbour upsampled 90 m DEM, producing zero slope inside each
// 90 m block and spurious steps at block edges.
var demNative = dem.reproject(dem.projection());

// Slope in degrees (native grid). The percent version exported in V023
// was a monotonic transform of the same variable and was removed.
var slopeDegreesNative = ee.Terrain.slope(demNative)
  .rename('slope_deg');

// Raw aspect (0-360 degrees, circular) was removed: it is represented by
// aspect_cos / aspect_sin and eastness / northness from Geomorpho90m.

// Curvature.
var curvatureImage = ee.Image(
  'projects/ee-babecsilva/assets/UNB-DOUTORADO/base/Brasil_Cur_' + curvature + '_SC'
);

var curvatureA = curvatureImage.select('b1')
  .multiply(100000)
  .rename('long_convexity');

var curvatureB = curvatureImage.select('b2')
  .multiply(100000)
  .rename('cross_sectional');

// Existing topographic position variables.
var midSlope = ee.Image(
  'projects/ee-babecsilva/assets/UNB-DOUTORADO/base/SC_MERIT-MIDSLOPE-POSITION'
).select('b1').rename('midSlope');

var valleyDepth = ee.Image(
  'projects/ee-babecsilva/assets/UNB-DOUTORADO/base/SC_MERIT-VALLEY-DEPTH'
).select('b1').rename('valleydepth');

// Geomorpho90m layers (derived from MERIT DEM).
// The mosaic receives the projection of the source tiles so that
// bilinear resampling is performed from the native 90 m grid.
function getGeomorpho(name, outputName) {

  var collection = ee.ImageCollection(
    'projects/sat-io/open-datasets/Geomorpho90m/' + name
  );

  return collection.mosaic()
    .setDefaultProjection(collection.first().projection())
    .select('b1')
    .rename(outputName);

}

var geomorphometric = ee.Image.cat([

  dem,
  slopeDegreesNative,
  curvatureA,
  curvatureB,
  midSlope,
  valleyDepth,

  getGeomorpho('aspect-cosine', 'aspect_cos'),
  getGeomorpho('aspect-sine', 'aspect_sin'),
  getGeomorpho('eastness', 'eastness'),
  getGeomorpho('northness', 'northness'),
  getGeomorpho('convergence', 'convergence'),

  getGeomorpho('spi', 'spi'),
  getGeomorpho('cti', 'cti'),

  getGeomorpho('dx', 'dx'),
  getGeomorpho('dy', 'dy'),
  getGeomorpho('dxx', 'dxx'),
  getGeomorpho('dxy', 'dxy'),
  getGeomorpho('dyy', 'dyy'),

  getGeomorpho('pcurv', 'pcurv'),
  getGeomorpho('tcurv', 'tcurv'),

  getGeomorpho('elev-stdev', 'elev_stdev'),
  getGeomorpho('vrm', 'vrm'),
  getGeomorpho('roughness', 'roughness'),
  getGeomorpho('tri', 'tri'),
  getGeomorpho('tpi', 'tpi'),

  getGeomorpho('dev-magnitude', 'dev_magnitude'),
  getGeomorpho('dev-scale', 'dev_scale'),
  getGeomorpho('rough-magnitude', 'rough_magnitude'),
  getGeomorpho('rough-scale', 'rough_scale')

]).resample('bilinear').toFloat();

print('Geomorphometric covariates', geomorphometric);

// ============================================================================
// 12. HYDROLOGICAL VARIABLES - MERIT HYDRO
// ============================================================================

// MERIT Hydro native resolution: 3 arc-second (~90 m), same grid as MERIT DEM.
var meritHydro = ee.Image('MERIT/Hydro/v1_0_1');
var hydroProjection = meritHydro.select('upa').projection();

// Height Above Nearest Drainage.
var hand = meritHydro.select('hnd')
  .rename('hand')
  .resample('bilinear')
  .toFloat();

// Upstream drainage area in km2.
var drainageArea = meritHydro.select('upa')
  .rename('drainage_area')
  .toFloat();

// Topographic Wetness Index, computed entirely on the native MERIT grid.
// TWI = ln(specific catchment area / tan(slope)).
// Specific catchment area = upstream area / flow width, with the flow width
// taken as the true cell size at each latitude (sqrt of the pixel area)
// instead of the constant 92.77 m used in V023 (~83 m E-W at 27 S).
var cellWidth = ee.Image.pixelArea()
  .reproject(hydroProjection)
  .sqrt();

var specificCatchmentArea = drainageArea
  .multiply(1e6)
  .divide(cellWidth);

var slopeTangent = slopeDegreesNative
  .multiply(Math.PI / 180)
  .tan()
  .max(0.001);

var twi = specificCatchmentArea
  .divide(slopeTangent)
  .log()
  .reproject(hydroProjection)
  .rename('twi')
  .toFloat();

var hydrology = ee.Image.cat([
  hand,
  drainageArea,
  twi
]);

print('Hydrological covariates', hydrology);

Map.addLayer(
  hand.clip(polygon),
  {min: 0, max: 100, palette: ['blue', 'cyan', 'yellow', 'red']},
  'HAND',
  false
);

Map.addLayer(
  twi.clip(polygon),
  {min: 2, max: 20, palette: ['yellow', 'orange', 'blue']},
  'TWI',
  false
);

// ============================================================================
// 13. LAND USE AND LAND COVER
// ============================================================================

// MapBiomas Collection 11 - reference year 1997 (categorical, nearest).
var landUse = ee.Image(
  'projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_coverage_v3'
)
  .select('classification_1997')
  .rename('lulc');

// ============================================================================
// 14. SPATIAL POSITION VARIABLES - OBLIQUE GEOGRAPHIC COORDINATES (OGC)
// ============================================================================

// OGCs (Moller et al., 2020): the projected coordinate is rotated over
// a set of angles in [0, 180). Only the rotated x coordinate is kept for
// each angle: in V023 the rotated y coordinate duplicated another band
// (OGC_Y_a = OGC_X_(a+90), or its negative), yielding 6 redundant bands.

var projection = ee.Projection(exportCrs);

// Projected coordinates in metres.
var coordinates = ee.Image.pixelCoordinates(projection);

// Center coordinates on the study area centroid.
var centroidCoordinates = polygon.centroid(1, projection).coordinates();

var x0 = ee.Number(centroidCoordinates.get(0));
var y0 = ee.Number(centroidCoordinates.get(1));

var x = coordinates.select('x').subtract(x0);
var y = coordinates.select('y').subtract(y0);

// Rotation angles (degrees).
var angles = [0, 30, 60, 90, 120, 150];

var ogcImages = angles.map(function(angle) {

  var radians = angle * Math.PI / 180;

  return x.multiply(Math.cos(radians))
    .add(y.multiply(Math.sin(radians)))
    .rename('OGC_' + angle);

});

var ogcs = ee.Image.cat(ogcImages).toFloat();

print('Spatial position variables', ogcs);

// ============================================================================
// 15. FINAL COVARIATE STACK
// ============================================================================

var container = ee.Image.cat([
  spectralMosaic,
  mineralIndices,
  soilCovariates,
  climate,
  geomorphometric,
  hydrology,
  landUse,
  ogcs
])
  .toFloat()
  .clip(polygon);

print('FINAL CONTAINER V' + version, container);
print('Number of covariates', container.bandNames().size());
print('Covariate names', container.bandNames());

// ============================================================================
// 16. VISUALIZATION
// ============================================================================

Map.addLayer(
  container.select('ndvi'),
  {min: -0.2, max: 0.9, palette: ['brown', 'yellow', 'green']},
  'NDVI',
  false
);

Map.addLayer(
  container.select('clay_fraction'),
  {min: 0, max: 80, palette: ['white', 'orange', 'brown']},
  'Clay fraction 0-30 cm',
  false
);

Map.addLayer(
  container.select('precipitation'),
  {min: 1000, max: 2500, palette: ['yellow', 'cyan', 'blue']},
  'Mean annual precipitation',
  false
);

Map.addLayer(
  container.select('slope_deg'),
  {min: 0, max: 40, palette: ['white', 'orange', 'brown']},
  'Slope (degrees)',
  false
);

Map.addLayer(
  container.select('twi'),
  {min: 2, max: 20, palette: ['yellow', 'orange', 'blue']},
  'TWI final',
  false
);

// ============================================================================
// 17. EXPORT TO ASSET
// ============================================================================

var outputPath =
  'projects/ee-babecsilva/assets/UNB-DOUTORADO/predictions/';

var pyramidingPolicy = {
  '.default': 'mean',
  'lulc': 'mode',
  'bare_obs_count': 'mode'
};

if (includeSocDerivedProducts) {
  pyramidingPolicy.blacksoil = 'mode';
}

Export.image.toAsset({
  image: container,
  description: 'container_v' + version,
  assetId: outputPath + 'container_v' + version,
  pyramidingPolicy: pyramidingPolicy,
  region: exportRegion,
  crs: exportCrs,
  scale: exportScale,
  maxPixels: 1e13
});
