"""Write the made-up example inputs in this folder (Example_inputs/).

Everything here is simulated: the landscape, the 30 points, the three species
(Avis prima, Avis secunda, Avis tertia), the recordings, the classifier scores,
the reviews and the eBird checklists. Nothing is real data. The files follow the
input formats in API.md, so `run.py all --example` runs the whole pipeline on them.

The files are already in git; run this only to change or rebuild them:
    .venv/bin/python Example_inputs/make_example_inputs.py

How the data are simulated (one known truth, so the fits can be checked):
- Landscape: three covariate surfaces over 1 x 1 degree (0.01 degree cells).
- Abundance at a point: N ~ Poisson(lambda), log(lambda) = b0 + b * z(covariates).
- Acoustics: 6 recordings of 4 minutes per point, cut into 5 s windows. A window
  contains a call with probability 1 - (1 - 0.01)^N. Classifier scores are drawn
  higher for windows with a call.
- Chorus export: windows scoring 0.25 or more, plus a random 6 windows per point and
  species (as if reviewers checked a random sample). Some are reviewed: confirmed
  if the window has a call, rejected if not.
- Unlabelled scores: every window, in the same columns as the Chorus export.
- eBird: 2,500 complete checklists; a species is reported with probability
  1 - exp(-0.03 * lambda * duration^0.5).
- Encounter rate: 1 - exp(-0.05 * lambda) on a coarser regional grid.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

OUT = Path(__file__).resolve().parent
CHORUS_DIR = OUT / "1_Input_from_chorus"
OTHER_DIR = OUT / "2_Other_inputs"
SEED = 20261209

# Landscape and points
WEST, NORTH, CELL, CELLS = -76.0, 5.0, 0.01, 100           # 1 x 1 degree
POINTS = 30
RECORDINGS, WINDOWS, WINDOW_SECONDS = 6, 48, 5              # 6 x 4 min per point
FIRST_DAY = pd.Timestamp("2025-10-01 06:00:00")
R_CALL = 0.01                                                # P(one bird calls in a window)

# True species parameters on the standardised covariates (elevation, precipitation, forest)
SPECIES = {
    "Avis prima":   {"common": "First Bird",  "b0": np.log(8.0), "b": [0.8, 0.0, 0.5],  "ccs": 9,  "group": 1},
    "Avis secunda": {"common": "Second Bird", "b0": np.log(3.0), "b": [-0.7, 0.4, 0.0], "ccs": 12, "group": 2},
    "Avis tertia":  {"common": "Third Bird",  "b0": np.log(1.0), "b": [0.0, -0.5, 1.0], "ccs": 16, "group": 1},
}
COVARIATES = ["elevation_m", "annual_precip_mm", "forest_cover"]


def covariate_surfaces(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Made-up smooth covariates at (lon, lat): elevation (m), precipitation (mm), forest cover (0-1)."""
    elevation = 1500 + 900 * np.sin((lon + 75.5) * 3) * np.cos((lat - 4.5) * 2.5) + 400 * (lat - 4.0)
    precipitation = 2500 - 800 * (lon + 75.5) + 300 * np.cos((lat - 4.5) * 4)
    forest = np.clip(0.5 + 0.35 * np.sin((lon + 75.2) * 5) * np.sin((lat - 4.3) * 4), 0, 1)
    return np.stack([elevation, precipitation, forest], axis=-1)


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def write_raster(path: Path, bands: dict, west: float, north: float, cell: float) -> None:
    first = next(iter(bands.values()))
    profile = dict(driver="GTiff", height=first.shape[0], width=first.shape[1], count=len(bands),
                   dtype="float32", crs="EPSG:4326", transform=from_origin(west, north, cell, cell),
                   nodata=-9999, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as destination:
        for index, (name, values) in enumerate(bands.items(), start=1):
            destination.write(values.astype("float32"), index)
            destination.set_band_description(index, name)


def main() -> None:
    rng = np.random.default_rng(SEED)
    for folder in [CHORUS_DIR, OTHER_DIR]:
        shutil.rmtree(folder, ignore_errors=True)

    # Covariate rasters; standardisation uses the raster's own mean and SD
    centres = WEST + CELL * (np.arange(CELLS) + 0.5)
    lon_grid, lat_grid = np.meshgrid(centres, NORTH - CELL * (np.arange(CELLS) + 0.5))
    surfaces = covariate_surfaces(lon_grid, lat_grid)
    mean, sd = surfaces.reshape(-1, 3).mean(axis=0), surfaces.reshape(-1, 3).std(axis=0)
    for index, name in enumerate(COVARIATES):
        write_raster(OTHER_DIR / "Raster_covariates" / f"{name}.tif", {name: surfaces[..., index]}, WEST, NORTH, CELL)

    def lam(name: str, lon, lat) -> np.ndarray:
        z = (covariate_surfaces(np.asarray(lon), np.asarray(lat)) - mean) / sd
        return np.exp(SPECIES[name]["b0"] + z @ np.array(SPECIES[name]["b"]))

    # Points: random, at least 5 km apart, away from the raster edge
    points = []
    while len(points) < POINTS:
        candidate = rng.uniform([-75.85, 4.15], [-75.15, 4.85])
        if all(np.hypot(*(candidate - other)) * 111 >= 5 for other in points):
            points.append(candidate)
    points = pd.DataFrame(points, columns=["longitude", "latitude"]).round(5)
    points["location_name"] = [f"Point_{index}" for index in range(1, POINTS + 1)]
    points["recorder"] = [f"SM{10000 + 37 * index}" for index in range(POINTS)]

    # Recordings and windows (the same for every species)
    windows = []
    for point in points.itertuples():
        for day in range(RECORDINGS):
            start = FIRST_DAY + pd.Timedelta(days=day)
            filename = f"{point.recorder}_{start:%Y%m%d_%H%M%S}.flac"
            for window in range(WINDOWS):
                windows.append((point.location_name, point.latitude, point.longitude, filename,
                                start.strftime("%Y-%m-%dT%H:%M:%S"), window * WINDOW_SECONDS))
    windows = pd.DataFrame(windows, columns=["location_name", "latitude", "longitude", "filename",
                                             "recording_datetime", "detection_start_seconds"])
    windows["detection_end_seconds"] = windows["detection_start_seconds"] + WINDOW_SECONDS

    chorus_rows = []
    score_dir = CHORUS_DIR / "Unlabelled_scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    for name, truth in SPECIES.items():
        abundance = rng.poisson(lam(name, points["longitude"], points["latitude"]))
        n = windows["location_name"].map(dict(zip(points["location_name"], abundance)))
        call = rng.random(len(windows)) < 1 - (1 - R_CALL) ** n
        logit_score = np.where(call, rng.normal(1.0, 1.5, len(windows)), rng.normal(-3.0, 1.2, len(windows)))
        species_windows = windows.assign(
            scientific_name=name, common_name=truth["common"], model_class=name,
            detection_method="classifier", model_name="example_classifier", model_version="1.0",
            score=np.round(1 / (1 + np.exp(-logit_score)), 6), review_status="unreviewed", reviewer="", license="",
        )
        # Every window's score, in the Chorus columns (API.md: Unlabelled scores)
        species_windows.to_csv(score_dir / f"{slug(name)}.csv", index=False, columns=[
            "scientific_name", "location_name", "filename", "recording_datetime",
            "detection_start_seconds", "detection_end_seconds", "score"])

        # Chorus export: detections (score >= 0.25) plus a random validation sample per point
        exported = species_windows["score"] >= 0.25
        for _, members in species_windows.groupby("location_name"):
            exported.loc[rng.choice(members.index, 6, replace=False)] = True
        export = species_windows[exported].copy()
        reviewed = pd.Series(False, index=export.index)
        for _, members in export.groupby("location_name"):
            top = members.sort_values("score", ascending=False).index[:8]
            reviewed.loc[top] = True
            reviewed.loc[rng.choice(members.index, min(4, len(members)), replace=False)] = True
        status = np.where(call[export.index], "confirmed", "rejected")
        status[rng.random(len(export)) < 0.02] = "uncertain"
        export.loc[reviewed, "review_status"] = status[reviewed.to_numpy()]
        export.loc[reviewed, "reviewer"] = "Example Reviewer"
        chorus_rows.append(export)

    chorus_columns = ["scientific_name", "common_name", "model_class", "location_name", "latitude", "longitude",
                      "filename", "recording_datetime", "detection_start_seconds", "detection_end_seconds",
                      "detection_method", "model_name", "model_version", "score", "review_status", "reviewer",
                      "license"]
    pd.concat(chorus_rows).to_csv(CHORUS_DIR / "Chorus_detection_history.csv", index=False, columns=chorus_columns)

    # BFI inputs
    pd.DataFrame({"scientific_name_avilist": list(SPECIES),
                  "actual_or_imputed_ccs_max": [s["ccs"] for s in SPECIES.values()],
                  "func_spec_id": [s["group"] for s in SPECIES.values()]}).to_csv(OTHER_DIR / "species.csv", index=False)
    points.assign(area=np.where(points["latitude"] >= 4.5, "North", "South"))[["location_name", "area"]] \
        .rename(columns={"location_name": "point"}).to_csv(OTHER_DIR / "areas.csv", index=False)

    # Regional encounter rate (stage 1 of Integrated/Two_stage), 0.05 degree cells over 3 x 3 degrees
    west, north, cell, cells = -77.0, 6.0, 0.05, 60
    centres = west + cell * (np.arange(cells) + 0.5)
    lon_er, lat_er = np.meshgrid(centres, north - cell * (np.arange(cells) + 0.5))
    for name in SPECIES:
        write_raster(OTHER_DIR / "Encounter_rate" / f"{slug(name)}_encounter_rate.tif",
                     {"er_max": 1 - np.exp(-0.05 * lam(name, lon_er, lat_er))}, west, north, cell)

    # eBird checklists (complete checklists; observations = species reported)
    count = 2500
    checklists = pd.DataFrame({
        "checklist_id": [f"S{100000 + index}" for index in range(count)],
        "latitude": rng.uniform(4.02, 4.98, count).round(5),
        "longitude": rng.uniform(-75.98, -75.02, count).round(5),
        "year": rng.integers(2015, 2025, count),
        "day_of_year": rng.integers(200, 340, count),
        "hours_of_day": rng.uniform(5, 18, count).round(2),
        "duration_hrs": rng.gamma(2.0, 0.6, count).clip(0.1, 6).round(2),
        "effort_distance_km": np.where(rng.random(count) < 0.3, 0.0, rng.exponential(1.5, count)).round(2),
        "number_observers": rng.integers(1, 5, count),
    })
    observations = []
    for name in SPECIES:
        p = 1 - np.exp(-0.03 * lam(name, checklists["longitude"], checklists["latitude"])
                       * np.sqrt(checklists["duration_hrs"]))
        observations.append(pd.DataFrame({"checklist_id": checklists["checklist_id"][rng.random(count) < p],
                                          "target": name}))
    (OTHER_DIR / "eBird").mkdir(parents=True, exist_ok=True)
    checklists.to_parquet(OTHER_DIR / "eBird" / "checklists.parquet", index=False)
    pd.concat(observations).to_parquet(OTHER_DIR / "eBird" / "observations.parquet", index=False)

    print("Example inputs written to", OUT)


if __name__ == "__main__":
    main()
