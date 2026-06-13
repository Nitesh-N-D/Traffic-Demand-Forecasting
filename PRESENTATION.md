# Gridlock 2.0 Presentation

1. Problem: predict normalized demand for geospatial traffic grid cells.
2. Data: 77,299 train rows, 41,778 test rows, 1,249 geohashes, 96 time slots.
3. Features: cyclical time, peak indicators, geohash frequency, road/weather interactions.
4. Models: CatBoost-compatible, LightGBM-compatible, XGBoost-compatible, RandomForest, HistGBM.
5. Ensemble: weighted average to reduce variance.
6. Impact: fleet planning, route optimization, infrastructure prioritization.
