# Geodistance scorer

This July 2024 experiment uses proximity to Tübingen as a ranking signal by averaging the geodesic distances of German places mentioned in each indexed page. It runs separately from the search pipeline. The script imports NumPy, pandas, geopy and helpers from `src.gazetteer`, and expects the GeoNames gazetteer and code tables under `data/geonames/`. It reads URLs and page contents from the SQLite database `index.db` and writes scores to the `documents.avg_distance_to_tuebingen` column.
