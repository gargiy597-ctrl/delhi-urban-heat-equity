// ============================================================
// Delhi Urban Heat & Climate Justice — GEE Export Script
// Composites: Pre-monsoon summers (March–June), 2022–2026
// Exports 5 GeoTIFFs to Google Drive folder: delhi_heat_raw
// ============================================================

// 1. Delhi NCT boundary (GAUL Level 1)
var delhi = ee.FeatureCollection('FAO/GAUL/2015/level1')
  .filter(ee.Filter.eq('ADM0_NAME', 'India'))
  .filter(ee.Filter.eq('ADM1_NAME', 'Delhi'))
  .geometry();

Map.centerObject(delhi, 10);
Map.addLayer(delhi, {color: 'red'}, 'Delhi NCT Boundary', false);

// Helper: cloud mask + scale factors for Landsat 8/9 Collection 2 Level 2
function prepLandsat(image) {
  var qa = image.select('QA_PIXEL');
  // Mask out dilated cloud (1), cirrus (2), cloud (3), cloud shadow (4)
  var mask = qa.bitwiseAnd(1 << 1).eq(0)
    .and(qa.bitwiseAnd(1 << 2).eq(0))
    .and(qa.bitwiseAnd(1 << 3).eq(0))
    .and(qa.bitwiseAnd(1 << 4).eq(0));

  // Scale thermal band ST_B10 to Celsius
  var lstC = image.select('ST_B10')
    .multiply(0.00341802)
    .add(149.0)
    .subtract(273.15)
    .rename('LST_Day_C');

  // Scale optical bands and compute NDVI
  var nir = image.select('SR_B5').multiply(0.0000275).add(-0.2);
  var red = image.select('SR_B4').multiply(0.0000275).add(-0.2);
  var ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI');

  return lstC.addBands(ndvi).updateMask(mask);
}

// 2. Landsat 8 & 9 (30 m): Summer Day LST & NDVI (2022–2026, Mar–Jun)
var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2');
var l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2');

var landsatCol = l8.merge(l9)
  .filterBounds(delhi)
  .filterDate('2022-03-01', '2026-06-30')
  .filter(ee.Filter.calendarRange(3, 6, 'month'))
  .filter(ee.Filter.lt('CLOUD_COVER', 20))
  .map(prepLandsat);

var landsatComposite = landsatCol.median().clip(delhi);
var landsatLST = landsatComposite.select('LST_Day_C').toFloat();
var landsatNDVI = landsatComposite.select('NDVI').toFloat();

Map.addLayer(landsatLST, {min: 30, max: 50, palette: ['blue', 'yellow', 'orange', 'red']}, 'Landsat Day LST (C)');
Map.addLayer(landsatNDVI, {min: 0, max: 0.6, palette: ['white', 'lightgreen', 'darkgreen']}, 'Landsat NDVI', false);

// 3. MODIS MOD11A2 (1 km): Summer Day & Night LST (2022–2026, Mar–Jun)
var modisCol = ee.ImageCollection('MODIS/061/MOD11A2')
  .filterBounds(delhi)
  .filterDate('2022-03-01', '2026-06-30')
  .filter(ee.Filter.calendarRange(3, 6, 'month'));

var modisDay = modisCol.select('LST_Day_1km')
  .map(function(img) {
    return img.multiply(0.02).subtract(273.15);
  })
  .median()
  .clip(delhi)
  .rename('MODIS_Day_C')
  .toFloat();

var modisNight = modisCol.select('LST_Night_1km')
  .map(function(img) {
    return img.multiply(0.02).subtract(273.15);
  })
  .median()
  .clip(delhi)
  .rename('MODIS_Night_C')
  .toFloat();

Map.addLayer(modisNight, {min: 20, max: 35, palette: ['navy', 'purple', 'orange', 'yellow']}, 'MODIS Night LST (C)', false);

// 4. ESA WorldCover 2021 (10 m): Land cover classes
var worldcover = ee.ImageCollection('ESA/WorldCover/v200')
  .first()
  .clip(delhi)
  .toByte();

Map.addLayer(worldcover, {}, 'ESA WorldCover 2021', false);

// ============================================================
// 5. Export Tasks to Google Drive (folder: delhi_heat_raw)
// ============================================================
var exportFolder = 'delhi_heat_raw';
var commonOpts = {
  folder: exportFolder,
  region: delhi,
  crs: 'EPSG:4326',
  maxPixels: 1e10
};

Export.image.toDrive(Object.assign({
  image: landsatLST,
  description: 'delhi_landsat_lst_day_2022_2026',
  fileNamePrefix: 'delhi_landsat_lst_day_2022_2026',
  scale: 30
}, commonOpts));

Export.image.toDrive(Object.assign({
  image: landsatNDVI,
  description: 'delhi_landsat_ndvi_2022_2026',
  fileNamePrefix: 'delhi_landsat_ndvi_2022_2026',
  scale: 30
}, commonOpts));

Export.image.toDrive(Object.assign({
  image: modisDay,
  description: 'delhi_modis_lst_day_2022_2026',
  fileNamePrefix: 'delhi_modis_lst_day_2022_2026',
  scale: 1000
}, commonOpts));

Export.image.toDrive(Object.assign({
  image: modisNight,
  description: 'delhi_modis_lst_night_2022_2026',
  fileNamePrefix: 'delhi_modis_lst_night_2022_2026',
  scale: 1000
}, commonOpts));

Export.image.toDrive(Object.assign({
  image: worldcover,
  description: 'delhi_worldcover_2021',
  fileNamePrefix: 'delhi_worldcover_2021',
  scale: 10
}, commonOpts));

print('Done! Check the Tasks tab (top right) and click RUN on all 5 exports.');
