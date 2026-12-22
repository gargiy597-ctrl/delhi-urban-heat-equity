import re
from pathlib import Path
import geopandas as gpd
import pandas as pd
import pdfplumber
import rasterio
from rasterio.mask import mask
from shapely.geometry import Point

RAW = Path("data/raw")
INTERIM = Path("data/interim")
INTERIM.mkdir(parents=True, exist_ok=True)

# 1. Load MCD Wards & dissolve to a single Delhi NCT boundary
print("=== 1. Loading MCD Wards ===")
wards = gpd.read_file(RAW / "wards_delhi.geojson")
if wards.crs is None:
    wards = wards.set_crs("EPSG:4326")
else:
    wards = wards.to_crs("EPSG:4326")

wards["geometry"] = wards["geometry"].buffer(0)
delhi_geom = wards.geometry.union_all()
delhi_gdf = gpd.GeoDataFrame(geometry=[delhi_geom], crs="EPSG:4326")
print(f"Wards loaded: {len(wards)} features | CRS: {wards.crs}")
print(f"Delhi bounds (minx, miny, maxx, maxy): {tuple(round(x, 4) for x in delhi_gdf.total_bounds)}")

# 2. Parse DUSIB 675 JJ Bastis PDF
print("\n=== 2. Parsing DUSIB 675 JJ Bastis PDF ===")
coord_pattern = re.compile(r"\b(28\.\d{3,})\b.*?\b(7[67]\.\d{3,})\b")
records = []

with pdfplumber.open(RAW / "dusib_675_bastis.pdf") as pdf:
    print(f"Total PDF pages: {len(pdf.pages)}")
    for page_num, page in enumerate(pdf.pages, start=1):
        tables = page.extract_tables() or []
        found_in_tables = False
        for table in tables:
            for row in table:
                if not row:
                    continue
                row_text = " | ".join(str(c).replace("\n", " ").strip() for c in row if c)
                m = coord_pattern.search(row_text)
                if m:
                    lat, lon = float(m.group(1)), float(m.group(2))
                    records.append({
                        "page": page_num,
                        "lat": lat,
                        "lon": lon,
                        "raw_text": row_text[:200],
                    })
                    found_in_tables = True
        if not found_in_tables:
            text = page.extract_text() or ""
            for line in text.splitlines():
                m = coord_pattern.search(line)
                if m:
                    lat, lon = float(m.group(1)), float(m.group(2))
                    records.append({
                        "page": page_num,
                        "lat": lat,
                        "lon": lon,
                        "raw_text": line.strip()[:200],
                    })

dusib_df = pd.DataFrame(records)
print(f"Raw coordinate matches extracted: {len(dusib_df)}")

if not dusib_df.empty:
    dusib_gdf = gpd.GeoDataFrame(
        dusib_df,
        geometry=gpd.points_from_xy(dusib_df["lon"], dusib_df["lat"]),
        crs="EPSG:4326",
    )
    dusib_clean = gpd.clip(dusib_gdf, delhi_gdf).reset_index(drop=True)
    dropped = len(dusib_gdf) - len(dusib_clean)
    dusib_clean.to_file(INTERIM / "dusib_bastis_clean.geojson", driver="GeoJSON")
    print(f"Saved dusib_bastis_clean.geojson: {len(dusib_clean)} points inside Delhi ({dropped} stray dropped)")
else:
    print("WARNING: No coordinate pairs matched regex! We may need to inspect PDF text formatting.")

# 3. Filter Meta Relative Wealth Index (RWI) to Delhi NCT
print("\n=== 3. Clipping Meta RWI CSV ===")
rwi = pd.read_csv(RAW / "ind_rwi.csv")
print(f"Total rows in ind_rwi.csv: {len(rwi)} | Columns: {list(rwi.columns)}")

# Handle minor bounding-box pre-filter for speed
minx, miny, maxx, maxy = delhi_gdf.total_bounds
rwi_box = rwi[
    (rwi["longitude"].between(minx - 0.05, maxx + 0.05))
    & (rwi["latitude"].between(miny - 0.05, maxy + 0.05))
].copy()

rwi_gdf = gpd.GeoDataFrame(
    rwi_box,
    geometry=gpd.points_from_xy(rwi_box["longitude"], rwi_box["latitude"]),
    crs="EPSG:4326",
)
rwi_clean = gpd.clip(rwi_gdf, delhi_gdf).reset_index(drop=True)
rwi_clean.to_file(INTERIM / "delhi_rwi_clean.geojson", driver="GeoJSON")
print(f"Saved delhi_rwi_clean.geojson: {len(rwi_clean)} points inside Delhi")
if len(rwi_clean) > 0 and "rwi" in rwi_clean.columns:
    print(f"RWI range in Delhi: min={rwi_clean['rwi'].min():.3f}, median={rwi_clean['rwi'].median():.3f}, max={rwi_clean['rwi'].max():.3f}")

# 4. Clip WorldPop Under-5 and 65+ rasters to exact MCD boundary
print("\n=== 4. Clipping WorldPop Rasters ===")
for src_name, out_name in [
    ("delhi_worldpop_u5_2020.tif", "worldpop_u5_delhi.tif"),
    ("delhi_worldpop_65p_2020.tif", "worldpop_65p_delhi.tif"),
]:
    src_path = RAW / "worldpop" / src_name
    out_path = INTERIM / out_name
    with rasterio.open(src_path) as src:
        out_image, out_transform = mask(src, [delhi_geom], crop=True, nodata=0)
        out_meta = src.meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform,
            "nodata": 0,
        })
        with rasterio.open(out_path, "w", **out_meta) as dest:
            dest.write(out_image)
        valid = out_image[out_image > 0]
        print(f"Saved {out_name}: shape={out_image.shape}, approx pop sum={valid.sum():,.0f}")

print("\nDone! Interim files saved in data/interim/")
