import json
from pathlib import Path
import geopandas as gpd
import h3
import libpysal
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from shapely.geometry import Polygon
from spreg import ML_Error, ML_Lag, OLS

PROCESSED = Path("data/processed")
RAW = Path("data/raw")
WEB_DATA = Path("web/data")
WEB_DATA.mkdir(parents=True, exist_ok=True)

# 1. Load H3 Parquet & reconstruct hexagon polygons
print("=== 1. Loading data/processed/delhi_h3.parquet ===")
df = pd.read_parquet(PROCESSED / "delhi_h3.parquet")

def cell_to_polygon(cell):
    if hasattr(h3, "cell_to_boundary"):
        return Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(cell)])
    return Polygon(h3.h3_to_geo_boundary(cell, geo_json=True))

gdf = gpd.GeoDataFrame(
    df,
    geometry=[cell_to_polygon(c) for c in df["h3_index"]],
    crs="EPSG:4326",
)
print(f"Loaded {len(gdf)} H3 hexagons | Columns: {list(df.columns)}")

# 2. Spatial Weights Matrix (Queen contiguity, row-standardized)
print("\n=== 2. Building Spatial Weights Matrix ===")
w = libpysal.weights.Queen.from_dataframe(gdf, use_index=False)
w.transform = "r"
print(f"Weights built: n={w.n}, mean neighbors={w.mean_neighbors:.2f}, islands={len(w.islands)}")

# 3. Global & Local Moran's I (LISA)
print("\n=== 3. Computing Global & Local Moran's I ===")
moran_day = Moran(gdf["lst_day_c"].values, w)
moran_night = Moran(gdf["modis_night_c"].values, w)
moran_rwi = Moran(gdf["rwi_mean"].values, w)

print(f"  Daytime LST (Landsat) Moran's I:   {moran_day.I:.4f} (p={moran_day.p_sim:.4f})")
print(f"  Nighttime LST (MODIS) Moran's I:   {moran_night.I:.4f} (p={moran_night.p_sim:.4f})")
print(f"  Relative Wealth (RWI) Moran's I:   {moran_rwi.I:.4f} (p={moran_rwi.p_sim:.4f})")

def assign_lisa_labels(values, weights, alpha=0.05):
    lm = Moran_Local(values, weights)
    q_map = {1: "HH (Hotspot)", 2: "LH (Cool Outlier)", 3: "LL (Coldspot)", 4: "HL (Heat Outlier)"}
    return [q_map[q] if p < alpha else "Not Significant" for q, p in zip(lm.q, lm.p_sim)]

gdf["lisa_day"] = assign_lisa_labels(gdf["lst_day_c"].values, w)
gdf["lisa_night"] = assign_lisa_labels(gdf["modis_night_c"].values, w)
print("  Daytime LISA counts:", gdf["lisa_day"].value_counts().to_dict())

# 4. Econometric Models (OLS -> ML_Lag / ML_Error)
print("\n=== 4. Running Spatial Econometric Regressions ===")
x_cols = ["ndvi_mean", "tree_pct", "built_pct", "rwi_mean", "basti_count"]
X = gdf[x_cols].values.astype("float64")
y_day = gdf["lst_day_c"].values.reshape(-1, 1).astype("float64")
y_night = gdf["modis_night_c"].values.reshape(-1, 1).astype("float64")

ols_day = OLS(y_day, X, w=w, spat_diag=True, name_y="lst_day_c", name_x=x_cols)
lag_day = ML_Lag(y_day, X, w=w, name_y="lst_day_c", name_x=x_cols)
err_day = ML_Error(y_day, X, w=w, name_y="lst_day_c", name_x=x_cols)

ols_night = OLS(y_night, X, w=w, spat_diag=True, name_y="modis_night_c", name_x=x_cols)
lag_night = ML_Lag(y_night, X, w=w, name_y="modis_night_c", name_x=x_cols)

print(f"  Daytime LST  | OLS R2={ols_day.r2:.3f} | ML_Lag pseudo-R2={lag_day.pr2:.3f}, rho={lag_day.rho:.3f}")
print(f"  Nighttime LST| OLS R2={ols_night.r2:.3f} | ML_Lag pseudo-R2={lag_night.pr2:.3f}, rho={lag_night.rho:.3f}")

def pack_model(m, names):
    betas = [float(b[0]) for b in m.betas]
    pvals = [float(p[1]) for p in m.z_stat] if hasattr(m, "z_stat") else [float(p[1]) for p in m.t_stat]
    return {
        "vars": ["const"] + names,
        "betas": dict(zip(["const"] + names, [round(v, 4) for v in betas])),
        "p_values": dict(zip(["const"] + names, [round(v, 4) for v in pvals])),
    }

# 5. Lorenz Curve (Vulnerable population exposure to excess heat)
print("\n=== 5. Computing Heat Exposure Inequality (Lorenz Curve) ===")
tmp = gdf[["rwi_mean", "lst_day_c", "pop_vuln", "basti_count"]].copy().sort_values("rwi_mean")
tmp["excess_heat"] = np.clip(tmp["lst_day_c"] - tmp["lst_day_c"].min(), 0, None) * tmp["pop_vuln"]
cum_pop = np.cumsum(tmp["pop_vuln"].values) / max(tmp["pop_vuln"].sum(), 1)
cum_heat = np.cumsum(tmp["excess_heat"].values) / max(tmp["excess_heat"].sum(), 1)
idx = np.linspace(0, len(cum_pop) - 1, 21).astype(int)
lorenz_pts = [{"cum_pop": round(float(cum_pop[i]), 3), "cum_heat": round(float(cum_heat[i]), 3)} for i in idx]

# 6. Aggregate H3 Metrics by MCD Ward (252 Wards)
print("\n=== 6. Aggregating to 252 MCD Wards ===")
wards = gpd.read_file(RAW / "wards_delhi.geojson").to_crs("EPSG:4326")
ward_stats = (
    gdf.groupby("ward_name", as_index=False)
    .agg(
        hex_count=("h3_index", "count"),
        lst_day_c=("lst_day_c", "mean"),
        modis_night_c=("modis_night_c", "mean"),
        ndvi_mean=("ndvi_mean", "mean"),
        tree_pct=("tree_pct", "mean"),
        built_pct=("built_pct", "mean"),
        rwi_mean=("rwi_mean", "mean"),
        pop_vuln=("pop_vuln", "sum"),
        basti_count=("basti_count", "sum"),
    )
)
wards_out = wards.merge(ward_stats, left_on="WardName", right_on="ward_name", how="left")
for c in ["lst_day_c", "modis_night_c", "ndvi_mean", "tree_pct", "built_pct", "rwi_mean"]:
    wards_out[c] = wards_out[c].round(3)
wards_out["pop_vuln"] = wards_out["pop_vuln"].fillna(0).round(0)
wards_out["basti_count"] = wards_out["basti_count"].fillna(0).astype(int)

# 7. Export Web-Ready GeoJSONs & summary.json
print("\n=== 7. Exporting web/data/ Assets ===")
gdf.to_file(WEB_DATA / "delhi_h3.geojson", driver="GeoJSON")
wards_out.to_file(WEB_DATA / "wards_summary.geojson", driver="GeoJSON")

top_hot = ward_stats.sort_values("lst_day_c", ascending=False).head(10)[
    ["ward_name", "lst_day_c", "modis_night_c", "rwi_mean", "basti_count", "pop_vuln"]
].round(2).to_dict(orient="records")
top_cool = ward_stats.sort_values("lst_day_c", ascending=True).head(10)[
    ["ward_name", "lst_day_c", "modis_night_c", "rwi_mean", "basti_count", "pop_vuln"]
].round(2).to_dict(orient="records")

summary = {
    "n_hex": int(len(gdf)),
    "n_wards": int(len(wards_out)),
    "total_bastis": int(gdf["basti_count"].sum()),
    "total_vuln_pop": int(round(gdf["pop_vuln"].sum())),
    "avg_lst_day_c": round(float(gdf["lst_day_c"].mean()), 2),
    "avg_modis_night_c": round(float(gdf["modis_night_c"].mean()), 2),
    "morans_i": {
        "lst_day_c": {"I": round(float(moran_day.I), 4), "p_sim": round(float(moran_day.p_sim), 4)},
        "modis_night_c": {"I": round(float(moran_night.I), 4), "p_sim": round(float(moran_night.p_sim), 4)},
        "rwi_mean": {"I": round(float(moran_rwi.I), 4), "p_sim": round(float(moran_rwi.p_sim), 4)},
    },
    "lisa_day_counts": gdf["lisa_day"].value_counts().to_dict(),
    "models": {
        "ols_day": {**pack_model(ols_day, x_cols), "r2": round(float(ols_day.r2), 4)},
        "ml_lag_day": {**pack_model(lag_day, x_cols), "pr2": round(float(lag_day.pr2), 4), "rho": round(float(lag_day.rho), 4)},
        "ols_night": {**pack_model(ols_night, x_cols), "r2": round(float(ols_night.r2), 4)},
        "ml_lag_night": {**pack_model(lag_night, x_cols), "pr2": round(float(lag_night.pr2), 4), "rho": round(float(lag_night.rho), 4)},
    },
    "lorenz_curve": lorenz_pts,
    "top_10_hottest_wards": top_hot,
    "top_10_coolest_wards": top_cool,
}
(WEB_DATA / "summary.json").write_text(json.dumps(summary, indent=2))
print("Saved web/data/delhi_h3.geojson, web/data/wards_summary.geojson, and web/data/summary.json!")
