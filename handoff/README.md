# Apollo 1 - Part 10 Downstream Hand-Off Package (Role 2 & Role 3)

This directory packages and indexes all verified outputs from **Parts 1-9** across both Areas of Interest (`primary_aoi` and `secondary_aoi`, years `2019-2026`). Every artifact path, byte size, and SHA-256 checksum is recorded in [`handoff/MANIFEST.json`](MANIFEST.json) (`246` files, `1879.13 MB` total).

---

## 1. Hand-Off Inventory Summary

| Deliverable Group | Path Pattern | File Count | Total Size | Git Status |
| :--- | :--- | ---: | ---: | :--- |
| **Role 2:** Cached Multi-Sensor GeoTIFFs (Parts 1-4) | `data/processed/{primary_aoi,secondary_aoi}/{2019..2026}/*.tif` | 160 | 1,452.55 MB | **GITIGNORED** (external transfer) |
| **Role 2:** Annual Bankline Vectors (Part 5) | `data/processed/{primary_aoi,secondary_aoi}/{2019..2026}/bankline.geojson` | 16 | 6.74 MB | **IN GIT** |
| **Role 2:** Transect Geometries & Retreat Rates (Part 6) | `data/processed/{primary_aoi,secondary_aoi}/{transects.geojson, transect_results.csv, transect_trends.csv}` | 6 | 1.33 MB | **IN GIT** |
| **Role 2:** ONNX MC-Dropout Output Rasters (Part 9, all 14 pairs) | `outputs/part9_onnx_mc/{aoi}_{t1}_{t2}_mc_{prob_mean,uncertainty_var,change_mask}.tif` | 42 | 294.75 MB | **GITIGNORED** (external transfer) |
| **Role 2:** ONNX MC-Dropout Inference Reports (Part 9, all 14 pairs) | `outputs/part9_onnx_mc/{aoi}_{t1}_{t2}_inference_report.json` | 14 | 11.20 KB | **IN GIT** |
| **Role 2:** Trained Weights & Inference Script (Parts 8-9) | `models/siamese_unet_best.{onnx,pt}` + `src/onnx_mc_dropout_infer.py` | 5 | 123.53 MB | `.py`/`.json`/`.png` **IN GIT**; `.onnx`/`.pt` **GITIGNORED** |
| **Role 3:** Per-Transect Sensor Attribution CSVs (Part 10) | `data/processed/{primary_aoi,secondary_aoi}/transect_sensor_attribution.csv` | 2 (+ `.py`) | 212.64 KB | **IN GIT** |

---

## 2. For Role 2 (Hydrology, Risk & Cascade Modeling)

### 2.1 Cached Annual GeoTIFFs (`160` files, `1,452.55 MB` - **GITIGNORED**)

- **Path pattern:** `data/processed/{primary_aoi,secondary_aoi}/{2019..2026}/<band>.tif` (`10` rasters per AOI per year, 10 m spatial resolution, UTM projected CRS).
- **Git & Transfer Note:** All `.tif` rasters under `data/processed/` are **GITIGNORED** (`data/processed/**/*.tif`) and are **not** in the Git repository. Because the 160 GeoTIFFs total `1.45 GB` (`1,452.55 MB`), transfer them separately via a store-only zip (`zip -0`, since GeoTIFFs are already LZW-compressed) uploaded to shared Google Drive (`My Drive/apollo_ml/`) or direct local/LAN copy, then verify file integrity against `handoff/MANIFEST.json`.

| Band Filename | Sensor / Source | Units & Valid Range | Physical Meaning & Role 2 Usage |
| :--- | :--- | :--- | :--- |
| `mndwi.tif` | Sentinel-2 L2A (Harmonized) | Unitless index `[-1.0, 1.0]` (`NaN` where cloud-masked) | Modified Normalized Difference Water Index `(B03 - B11) / (B03 + B11)`; positive values indicate open surface water |
| `ndvi.tif` | Sentinel-2 L2A (Harmonized) | Unitless index `[-1.0, 1.0]` (`NaN` where cloud-masked) | Normalized Difference Vegetation Index `(B08 - B04) / (B08 + B04)`; separates vegetated floodplain/bars from bare sediment and water |
| `s1_vv_clean.tif` | Sentinel-1 GRD (IW) | Backscatter in decibels `dB` (typically `-30` to `0 dB`) | Speckle-filtered co-polarized VV radar backscatter; low values (`< -15 dB`) indicate smooth open water regardless of cloud cover |
| `s1_vh_clean.tif` | Sentinel-1 GRD (IW) | Backscatter in decibels `dB` (typically `-35` to `-5 dB`) | Speckle-filtered cross-polarized VH radar backscatter; sensitive to flooded vegetation and rough bank edges |
| `s2_B03_clean.tif` | Sentinel-2 Band 3 (Green) | Surface reflectance `[0.0, 1.0]` (`NaN` if clouded) | 10 m Green band (`560 nm`) used in MNDWI and true-color/false-color diagnostics |
| `s2_B04_clean.tif` | Sentinel-2 Band 4 (Red) | Surface reflectance `[0.0, 1.0]` (`NaN` if clouded) | 10 m Red band (`665 nm`) used in NDVI and sediment turbidity contrast |
| `s2_B08_clean.tif` | Sentinel-2 Band 8 (NIR) | Surface reflectance `[0.0, 1.0]` (`NaN` if clouded) | 10 m Near-Infrared band (`842 nm`) used in NDVI and land-water boundary sharpening |
| `s2_B11_clean.tif` | Sentinel-2 Band 11 (SWIR-1) | Surface reflectance `[0.0, 1.0]` (`NaN` if clouded) | 20 m -> 10 m Short-Wave Infrared band (`1610 nm`) used in MNDWI water absorption |
| `sar_water_prob.tif` | Sentinel-1 Derived | Probability `[0.0, 1.0]` | Calibrated SAR-only open-water probability derived from `s1_vv_clean.tif` |
| `fused_water_confidence.tif` | Optical + SAR Fusion | Probability `[0.0, 1.0]` | Final fused water confidence (`0.7 * optical + 0.3 * SAR` when optical is clear; `1.0 * SAR` fallback when optical is `NaN`) |

---

### 2.2 Annual Bankline GeoJSONs (`16` files - **IN GIT**)

- **Confirmed paths:**
  - `data/processed/primary_aoi/{2019,2020,2021,2022,2023,2024,2025,2026}/bankline.geojson`
  - `data/processed/secondary_aoi/{2019,2020,2021,2022,2023,2024,2025,2026}/bankline.geojson`
- **Format:** Vector `LineString` / `MultiLineString` geometries extracted from the `0.5` contour of `fused_water_confidence.tif` after morphological cleaning. Ready for direct spatial overlay with Role 2's 500 m river segments and infrastructure assets.

---

### 2.3 Transect Geometries, Annual Intersections & Retreat Trends (`6` files - **IN GIT**)

- **Confirmed paths (per AOI: `primary_aoi` has `888` transects; `secondary_aoi` has `405` transects):**
  - `data/processed/{primary_aoi,secondary_aoi}/transects.geojson` - Shore-normal cross-section geometries (`LineString`) cast across the active river channel.
  - `data/processed/{primary_aoi,secondary_aoi}/transect_results.csv` - Per-transect, per-year bankline intersection measurements (`2019-2026`).
  - `data/processed/{primary_aoi,secondary_aoi}/transect_trends.csv` - Per-transect multi-year retreat velocity and statistical significance summary (`2019-2026`).

#### Schema: `transect_results.csv`

| Column Name | Unit / Type | Sample Value | Meaning |
| :--- | :--- | :--- | :--- |
| `transect_id` | integer / ID | `0` | Unique transect index ordered upstream-to-downstream along river centerline |
| `baseline_frag_id` | integer / ID | `0` | Connected river-reach fragment ID of the 2023 reference centerline |
| `year` | year (YYYY) | `2019` | Observation year (2019-2026) |
| `bank_distance_m` | meters (m) | `-2.56` | Signed bank position along transect relative to the 2023 reference bankline (positive = landward retreat/erosion, negative = riverward accretion) |
| `abs_distance_m` | meters (m) | `2.56` | Unsigned distance `abs(bank_distance_m)` from the 2023 reference bankline |
| `fragment_id` | integer / ID | `0` | Polygon/line fragment ID of the annual bankline hit |
| `selected_nearest` | boolean | `True` | `True` if this intersection was selected as the primary bank hit nearest the 2023 baseline when multiple hits occurred |

#### Schema: `transect_trends.csv`

| Column Name | Unit / Type | Sample Value | Meaning |
| :--- | :--- | :--- | :--- |
| `transect_id` | integer / ID | `0` | Unique transect index ordered upstream-to-downstream along river centerline |
| `baseline_frag_id` | integer / ID | `0` | Connected river-reach fragment ID of the 2023 reference centerline |
| `baseline_x` | meters (UTM) | `590266.03` | Projected Easting coordinate (UTM Zone 45N / EPSG:32645) of the transect baseline anchor |
| `baseline_y` | meters (UTM) | `2779360.72` | Projected Northing coordinate (UTM Zone 45N / EPSG:32645) of the transect baseline anchor |
| `trend` | category | `no_sig_trend (no trend)` | Mann-Kendall trend classification (`increasing` / eroding, `decreasing` / accreting, or `no_sig_trend (no trend)` at `alpha = 0.05`) |
| `sens_slope_m_per_yr` | meters/year (`m/yr`) | `-1.102` | Non-parametric Sen's slope retreat velocity (`2019–2026`); positive = net bank retreat/erosion (`m/yr`), negative = net accretion (`m/yr`) |
| `p_value` | probability [0, 1] | `0.53619` | Two-sided Mann-Kendall / Seasonal Mann-Kendall trend significance p-value (p < 0.05 = statistically significant trend) |
| `n_valid_years` | count (`0–8`) | `8` | Number of years (`2019–2026`) with a valid bankline-transect intersection |
| `n_multi_hit_years` | count (`0–8`) | `1` | Number of years where the transect crossed braided/island banklines more than once |
| `selection_rule` | string | `nearest_to_2023_baseline` | Disambiguation rule applied for multi-hit crossings (`nearest_to_2023_baseline`) |
| `flag` | string | `high_p_value` | Quality/significance flag (`ok`, `high_p_value` when `p >= 0.05`, or `insufficient_years`) |

---

### 2.4 ONNX MC-Dropout Change & Uncertainty Outputs (`14` year-pairs across both AOIs)

- **Coverage:** All `7` consecutive year-pairs (`2019->2020`, `2020->2021`, `2021->2022`, `2022->2023`, `2023->2024`, `2024->2025`, `2025->2026`) for both `primary_aoi` and `secondary_aoi` (`14` pairs total).
- **Git Status:**
  - **IN GIT (`14` files):** `outputs/part9_onnx_mc/{aoi}_{t1}_{t2}_inference_report.json` (summary metrics, tile counts, runtime, predicted erosion pixel/area counts, mean & p95 uncertainty).
  - **GITIGNORED (`42` GeoTIFFs, `294.75 MB`):** Transfer alongside `data/processed/` via zip/Drive and verify against `handoff/MANIFEST.json`.

| Output Artifact Pattern | Dtype / NoData | Units / Range | Interpretation Guide for Role 2 |
| :--- | :--- | :--- | :--- |
| `outputs/part9_onnx_mc/{aoi}_{t1}_{t2}_mc_prob_mean.tif` | `float32` (`NaN`) | Probability `[0.0, 1.0]` | Mean pixel-wise erosion probability across `N=10` stochastic MC-Dropout forward passes (`128x128` Hann-blended tiles, `stride=64`) |
| `outputs/part9_onnx_mc/{aoi}_{t1}_{t2}_mc_uncertainty_var.tif` | `float32` (`NaN`) | Variance `[0.0, 0.25]` | Epistemic prediction variance across the `10` MC-Dropout passes. **Threshold rule:** values **above `~0.001`** mark the ambiguous/low-confidence transition zone (cloud-edge/mixed pixels, ~4.3% of AOI); values **below `0.001`** are high-confidence predictions |
| `outputs/part9_onnx_mc/{aoi}_{t1}_{t2}_mc_change_mask.tif` | `uint8` (`255`) | Binary `{0, 1}` (`255` = invalid) | Binary erosion mask thresholded at `mc_prob_mean >= 0.5` (`1` = predicted erosion, `0` = no erosion; each pixel = `10 m x 10 m = 100 m2`) |
| `outputs/part9_onnx_mc/{aoi}_{t1}_{t2}_inference_report.json` | JSON (UTF-8) | Metadata & KPIs | Machine-readable run summary (`erosion_pixels_pred`, `mean_uncertainty_var`, `p95_uncertainty_var`, `cpu_wall_clock_sec`, output paths) |

#### Regenerating or Extending Inference to New Year-Pairs

- **Required files:**
  - `src/onnx_mc_dropout_infer.py` (**IN GIT**)
  - `models/siamese_unet_best.onnx` (`61.68 MB`, **GITIGNORED** - transfer via Drive/storage)
  - `models/siamese_unet_best.pt` (`61.68 MB`, **GITIGNORED** - PyTorch checkpoint archive)
- **Exact CLI usage (CPU, ~4.2 min per AOI pair):**
```bash
python src/onnx_mc_dropout_infer.py --aoi primary_aoi --t1 2020 --t2 2021
```
Optional flags: `--stride 64` (default `64`), `--mc-passes 10` (default `10`), `--batch-size 16` (default `16`), `--out-dir outputs/part9_onnx_mc`.

---

## 3. For Role 3 (Explainability API & Frontend)

### 3.1 Per-Transect Sensor Attribution (`2` CSV files - **IN GIT**)

- **Confirmed paths:**
  - `data/processed/primary_aoi/transect_sensor_attribution.csv` (`7,104` rows = `888` transects x `8` years)
  - `data/processed/secondary_aoi/transect_sensor_attribution.csv` (`3,240` rows = `405` transects x `8` years)
  - Generator script: `src/sensor_attribution.py` (**IN GIT**)

| Column Name | Unit / Type | Sample Value | Meaning & Physical Interpretation |
| :--- | :--- | :--- | :--- |
| `transect_id` | integer / ID | `41` | Transect identifier matching `transects.geojson`, `transect_results.csv`, and `transect_trends.csv` |
| `year` | year (YYYY) | `2019` | Observation year (`2019-2026`) |
| `pct_optical_weighted` | percentage `[0.0, 100.0]` | `99.01` | Percentage of valid pixels along the transect where Sentinel-2 optical indices were cloud-free and fused at `0.7 * optical + 0.3 * SAR` |
| `pct_sar_fallback` | percentage `[0.0, 100.0]` | `0.99` | Percentage of valid pixels along the transect where Sentinel-2 optical data was cloud-masked (`NaN`) and **Sentinel-1 SAR carried the water determination alone (`1.0 * SAR`)**. Strictly satisfies `pct_optical_weighted + pct_sar_fallback == 100.0` |

- **API Explainability Guidance (`pct_sar_fallback > 0`):** Whenever `pct_sar_fallback > 0` (occurring in `10.1%` of `primary_aoi` transect-years and `32.7%` of `secondary_aoi` transect-years), persistent monsoon/cloud cover obscured optical imagery over part or all of that bank segment in that year, so the bankline position relied on all-weather C-band Sentinel-1 SAR backscatter rather than optical MNDWI.
