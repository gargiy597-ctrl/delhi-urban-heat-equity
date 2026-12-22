from pathlib import Path
import duckdb
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.geometry import Polygon

RAW = Path("data/raw")
INTERIM = Path("data/interim")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

H3_RES = 8

# -------------------------------------------------------------------
# 1. Load MCD Wards & build Delhi NCT H3 Resolution-8 Hex Grid
# -------------------------------------------------------------------
print("=== 1. Building H3 Resolution-8 Grid ===")
wards = gpd.read_file(RAW / "wards_delhi.geojson").to_crs("EPSG:4326")
wards["geometry"] = wards["geometry"].buffer(0)
delhi_geom = wards.geometry.union_all()

# Generate H3 cells covering Delhi NCT (supports h3 v4 and v3)
def poly_to_h3_cells(geom, res):
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    cells = set()
    for p in polys:
        outer = [(lat, lon) for lon, lat in p.exterior.coords]
        holes = [[(lat, lon) for lon, lat in ring.coords] for ring in p.interiors]
        if hasattr(h3, "LatLngPoly"):  # h3 v4
            h3_poly = h3.LatLngPoly(outer, *holes)
            cells.update(h3.polygon_to_cells(h3_poly, res))
        else:  # h3 v3
            geojson = {"type": "Polygon", "coordinates": [list(p.exterior.coords)]}
            cells.update(h3.polyfill_geojson(geojson, res))
    return sorted(cells)

def cell_to_polygon(cell):
    if hasattr(h3, "cell_to_boundary"):  # h3 v4
        boundary = h3.cell_to_boundary(cell)
        return Polygon([(lon, lat) for lat, lon in boundary])
    else:  # h3 v3
        boundary = h3.h3_to_geo_boundary(cell, geo_json=True)
        return Polygon(boundary)

hex_ids = poly_to_h3_cells(delhi_geom, H3_RES)
hex_gdf = gpd.GeoDataFrame(
    {"h3_index": hex_ids},
    geometry=[cell_to_polygon(c) for c in hex_ids],
    crs="EPSG:4326",
)
# Keep hexes that intersect Delhi NCT
hex_gdf = hex_gdf[hex_gdf.intersects(delhi_geom)].reset_index(drop=True)
centroids = hex_gdf.geometry.centroid
hex_gdf["lat"] = centroids.y
hex_gdf["lon"] = centroids.x
print(f"H3 res-{H3_RES} hexagons across Delhi NCT: {len(hex_gdf)}")

# -------------------------------------------------------------------
# 2. Helper: Zonal Stats for Continuous & Categorical Rasters
# -------------------------------------------------------------------
def zonal_mean_or_sum(hex_df, raster_path, agg="mean", valid_min=None, valid_max=None):
    values = []
    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        for geom in hex_df.geometry:
            try:
                out_img, _ = mask(src, [geom], crop=True, filled=True, nodata=np.nan)
                arr = out_img[0].astype("float64")
                if nodata is not None and np.isfinite(nodata):
                    arr[arr == nodata] = np.nan
                if valid_min is not None:
                    arr[arr < valid_min] = np.nan
                if valid_max is not None:
                    arr[arr > valid_max] = np.nan
                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    values.append(np.nan)
                elif agg == "mean":
                    values.append(float(np.mean(finite)))
                else:
                    values.append(float(np.sum(finite)))
            except ValueError:
                values.append(np.nan)
    return np.array(values, dtype="float64")

def zonal_worldcover_pct(hex_df, raster_path):
    tree_pct, built_pct = [], []
    with rasterio.open(raster_path) as src:
        for geom in hex_df.geometry:
            try:
                out_img, _ = mask(src, [geom], crop=True, filled=True, nodata=0)
                arr = out_img[0]
                valid = arr[arr > 0]
                if valid.size == 0:
                    tree_pct.append(np.nan)
                    built_pct.append(np.nan)
                else:
                    # ESA WorldCover: 10 = Tree cover, 50 = Built-up
                    tree_pct.append(float(np.sum(valid == 10) / valid.size * 100.0))
                    built_pct.append(float(np.sum(valid == 50) / valid.size * 100.0))
            except ValueError:
                tree_pct.append(np.nan)
                built_pct.append(np.nan)
    return np.array(tree_pct), np.array(built_pct)

print("\n=== 2. Extracting Raster Zonal Statistics ===")
hex_gdf["lst_day_c"] = zonal_mean_or_sum(hex_gdf, RAW / "delhi_landsat_lst_day_2022_2026.tif", "mean", -10, 80)
hex_gdf["ndvi_mean"] = zonal_mean_or_sum(hex_gdf, RAW / "delhi_landsat_ndvi_2022_2026.tif", "mean", -1, 1)
hex_gdf["modis_day_c"] = zonal_mean_or_sum(hex_gdf, RAW / "delhi_modis_lst_day_2022_2026.tif", "mean", -10, 80)
hex_gdf["modis_night_c"] = zonal_mean_or_sum(hex_gdf, RAW / "delhi_modis_lst_night_2022_2026.tif", "mean", -10, 80)
hex_gdf["tree_pct"], hex_gdf["built_pct"] = zonal_worldcover_pct(hex_gdf, RAW / "delhi_worldcover_2021.tif")
hex_gdf["pop_u5"] = np.nan_to_num(zonal_mean_or_sum(hex_gdf, INTERIM / "worldpop_u5_delhi.tif", "sum", 0, None), nan=0.0)
hex_gdf["pop_65p"] = np.nan_to_num(zonal_mean_or_sum(hex_gdf, INTERIM / "worldpop_65p_delhi.tif", "sum", 0, None), nan=0.0)
print("Raster stats complete.")

# -------------------------------------------------------------------
# 3. Join Meta RWI, DUSIB JJ Bastis & Primary MCD Ward
# -------------------------------------------------------------------
print("\n=== 3. Joining RWI, DUSIB Bastis & MCD Wards ===")
# Meta RWI (nearest point in metric CRS so every hex gets a continuous wealth estimate)
rwi = gpd.read_file(INTERIM / "delhi_rwi_clean.geojson").to_crs("EPSG:32643")
hex_utm = hex_gdf[["h3_index", "geometry"]].copy().to_crs("EPSG:32643")
hex_utm["geometry"] = hex_utm.geometry.centroid

rwi_nearest = gpd.sjoin_nearest(hex_utm, rwi[["rwi", "geometry"]], how="left", distance_col="rwi_dist_m")
rwi_map = rwi_nearest.groupby("h3_index")["rwi"].mean()
hex_gdf["rwi_mean"] = hex_gdf["h3_index"].map(rwi_map)

# DUSIB JJ Bastis count per hex
dusib = gpd.read_file(INTERIM / "dusib_bastis_clean.geojson").to_crs("EPSG:4326")
dusib_join = gpd.sjoin(dusib[["geometry"]], hex_gdf[["h3_index", "geometry"]], how="inner", predicate="within")
basti_counts = dusib_join.groupby("h3_index").size()
hex_gdf["basti_count"] = hex_gdf["h3_index"].map(basti_counts).fillna(0).astype(int)

# Primary MCD Ward (pick first readable ward name column)
ward_name_col = "WardName"
ward_pts = gpd.GeoDataFrame(
    hex_gdf[["h3_index"]].copy(),
    geometry=centroids,
    crs="EPSG:4326",
)
ward_join = gpd.sjoin(ward_pts, wards[[ward_name_col, "geometry"]], how="left", predicate="within")
ward_map = ward_join.groupby("h3_index")[ward_name_col].first()
hex_gdf["ward_name"] = hex_gdf["h3_index"].map(ward_map).fillna("Unknown").astype(str)
print(f"Joined RWI, {int(hex_gdf['basti_count'].sum())} bastis, and ward column '{ward_name_col}'.")

# -------------------------------------------------------------------
# 4. Assemble, Fill Edge NaNs & Export via DuckDB
# -------------------------------------------------------------------
print("\n=== 4. Saving data/processed/delhi_h3.parquet via DuckDB ===")
df = pd.DataFrame(hex_gdf.drop(columns=["geometry"]))

# Fill any tiny edge-hex NaNs with column median so core fields have zero NaNs
core_num_cols = [
    "lst_day_c", "ndvi_mean", "modis_day_c", "modis_night_c",
    "tree_pct", "built_pct", "pop_u5", "pop_65p", "rwi_mean",
]
for col in core_num_cols:
    n_miss = int(df[col].isna().sum())
    if n_miss > 0:
        med = float(df[col].median())
        df[col] = df[col].fillna(med)
        print(f"  Filled {n_miss} missing values in {col} with median ({med:.3f})")

con = duckdb.connect()
con.register("delhi_h3_raw", df)
out_parquet = str(PROCESSED / "delhi_h3.parquet")
con.execute(f"""
    COPY (
        SELECT
            h3_index,
            lat,
            lon,
            ward_name,
            ROUND(lst_day_c, 3) AS lst_day_c,
            ROUND(ndvi_mean, 4) AS ndvi_mean,
            ROUND(modis_day_c, 3) AS modis_day_c,
            ROUND(modis_night_c, 3) AS modis_night_c,
            ROUND(tree_pct, 2) AS tree_pct,
            ROUND(built_pct, 2) AS built_pct,
            ROUND(pop_u5, 1) AS pop_u5,
            ROUND(pop_65p, 1) AS pop_65p,
            ROUND(pop_u5 + pop_65p, 1) AS pop_vuln,
            ROUND(rwi_mean, 4) AS rwi_mean,
            basti_count
        FROM delhi_h3_raw
    ) TO '{out_parquet}' (FORMAT PARQUET);
""")

summary = con.execute(f"SELECT COUNT(*) AS rows, SUM(basti_count) AS bastis, ROUND(AVG(lst_day_c), 2) AS avg_lst_day, ROUND(AVG(modis_night_c), 2) AS avg_modis_night, ROUND(SUM(pop_vuln), 0) AS total_vuln FROM '{out_parquet}'").df()
print("\n=== Final Parquet Summary ===")
print(summary.to_string(index=False))
print(f"\nSaved: {out_parquet}")
