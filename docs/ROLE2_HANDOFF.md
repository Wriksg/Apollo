# Project Apollo — Role 2 Handoff (Regional Risk, Hydrology & Validation)

## Coordinate Reference System
All spatial layers and distance/area calculations use **EPSG:32645** (WGS 84 / UTM zone 45N, linear units in meters).

## Key Deliverables for Role 3 Backend
| Stage | Output File | Purpose |
| :--- | :--- | :--- |
| Part 4 | `data/cache/flood_shadow/flood_shadow_zones.geojson` | Low-HAND flood-shadow polygons |
| Part 5 | `data/cache/osm/rural_assets_2km.geojson` | Cached OSM roads, buildings, schools, and health facilities within 2 km |
| Part 6 | `data/cache/segments_500m/segments_500m.geojson` | 371 ~500 m bankline units with `d_min_m` to nearest asset |
| Part 7 | `data/cache/risk_ttb/segment_ttb_risk.geojson` & `.csv` | `ttb_years`, `composite_risk_score`, `alert_level`, and `priority_rank` |
| Part 8 | `data/cache/cascade_graph/cascade_node_scores.csv` & `cascade_edges.csv` | Directed risk-cascade graph scores (3 iterations, alpha = 0.65) |
| Part 9 | `data/cache/backtest/backtest_validation_report.json` | 2019-2023 to 2024-2025 blind forecast vs 2025-2026 validation metrics |

## Known Limitations
- Current bankline inputs come from `SYNTHETIC_TEST_FIXTURE` and should be swapped for live Role 1 erosion outputs when ready.
- Part 9 backtest metrics reflect the current fixture velocity baseline until full historical satellite banklines are connected.
