# API: what the analyses read and write

This is the contract between the analyses and whatever runs them (Chorus, Canopy, or a person). Each analysis checks its inputs against it and stops with a message naming the problem when they don't match. The outputs listed under **Main outputs** keep these names, columns and layouts; changing them is a breaking change and must be recorded in this file. Files listed as diagnostics may gain columns.

`Example_inputs/` holds a complete made-up input set in this format; `run.py all --example` runs the whole pipeline on it.

## Conventions

| Thing | Rule |
|---|---|
| Point | One recorder location, identified by `location_name` from the Chorus export (any text, e.g. `Point_1`). Outputs call it `point`. Each point must have one `latitude`/`longitude`. |
| Species | Scientific name exactly as in the Chorus export (`scientific_name`). Outputs call it `species`. |
| `species_slug` | Species name for file names: lower case, every run of characters other than `a-z` and `0-9` replaced by `_` (e.g. `Ortalis columbiana` → `ortalis_columbiana`). |
| Coordinates | `latitude`, `longitude` in decimal degrees, WGS84 (EPSG:4326). |
| Posterior summaries | A quantity `x` is reported as `x_mean`, `x_sd`, `x_lower_95`, `x_upper_95` (95% equal-tailed credible interval). Some tables leave out `x_sd`. |
| CSV | UTF-8, comma separated, one header row. Missing values are empty cells. |
| GeoTIFF outputs | One file per species and quantity, float32, nodata NaN, 4 bands named `mean`, `sd`, `lower_95`, `upper_95` (the band descriptions carry the names). CRS and grid are those of the first covariate raster (alphabetically). |
| Where things go | Inputs are read from `Inputs/` (or the folder given by `run.py --inputs`). Each analysis writes to its own `<Analysis>/4_Expected_output/` (or under the folder given by `run.py --results`, keeping the same sub-paths). |

## Inputs

```
Inputs/
  1_Input_from_chorus/
    Chorus_detection_history.csv          standard Chorus export
    Unlabelled_scores/*.csv               score of every window (NOT exported by Chorus yet)
  2_Other_inputs/
    Raster_covariates/*.tif               environmental covariates
    species.csv                           conservation score and functional group per species
    areas.csv                             optional: point -> area
    Encounter_rate/<species_slug>_encounter_rate.tif   regional eBird encounter rate
    eBird/checklists.parquet, observations.parquet     eBird checklists
```

| Input | Needed by |
|---|---|
| `Chorus_detection_history.csv` | Call_density, Occurrence, Integrated/Two_stage, Integrated/Joint |
| `Unlabelled_scores/*.csv` | Call_density |
| `Raster_covariates/*.tif` | Occurrence, Integrated/Joint, Integrated/Two_stage (optional) |
| `species.csv`, `areas.csv` | BFI |
| `Encounter_rate/*.tif` | Integrated/Two_stage |
| `eBird/*.parquet` | Integrated/Joint |

### `1_Input_from_chorus/Chorus_detection_history.csv`: standard Chorus export

One row per classifier detection window, reviewed or not. I used the current format. Feel free to change it (for example there is already a feature request from Jorge I believe to have the labeling strategy clearly included). Please do not consider this a restriction, so long as the same information is still available in any new format; the columns below marked as read by an analysis are what the scripts need.

```csv
scientific_name,common_name,model_class,location_name,latitude,longitude,filename,recording_datetime,detection_start_seconds,detection_end_seconds,detection_method,model_name,model_version,score,review_status,reviewer,license
Galbula ruficauda,Rufous-tailed Jacamar,Galbula ruficauda,Point_1,9.93399,-75.11408,2MM19459_20251002_083000.flac,2025-10-02T08:30:00,10,15,classifier,perch,2.0,0.20009843674186814,unreviewed,,
Leptotila verreauxi,White-tipped Dove,Leptotila verreauxi,Point_2,9.9339,-75.13302,2MM20513_20251002_075000.flac,2025-10-02T07:50:00,15,20,classifier,perch,2.0,0.1123861078592384,confirmed,Reviewer Name,
```

| Column | Content | Read by |
|---|---|---|
| `scientific_name` | species | Call_density, Occurrence |
| `common_name`, `model_class` | species common name, classifier class | none |
| `location_name` | point name as set in Chorus | all |
| `latitude`, `longitude` | point coordinates (WGS84), the same on every row of a point | all |
| `filename` | recording file name | Call_density, Occurrence |
| `recording_datetime` | recording start, `YYYY-MM-DDTHH:MM:SS` | Occurrence, Integrated/Joint (sets the eBird season) |
| `detection_start_seconds`, `detection_end_seconds` | window within the recording | Call_density (start), Occurrence |
| `detection_method`, `model_name`, `model_version` | e.g. `classifier`, `perch`, `2.0` | none |
| `score` | classifier score, 0 to 1 (`CHORUS_SCORE_SCALE` in `Call_density/01_SDM.py` can switch to logit scores) | Call_density |
| `review_status` | `confirmed`, `rejected`, `uncertain` or `unreviewed` (empty = unreviewed) | Call_density, Occurrence |
| `reviewer`, `license` | may be empty | none |

How the review labels are used:
- Call_density: `confirmed` = 1 and `rejected` = 0 fit the score calibration; `uncertain` and `unreviewed` windows are calibrated from their score.
- Occurrence: a point is a detection for a species if any of its windows is `confirmed`; `rejected` and `uncertain` count as non-detections; `unreviewed` is missing. A point with no reviewed window for a species is not used for that species.

### `1_Input_from_chorus/Unlabelled_scores/*.csv`: NOT exported by Chorus (assumed format)

Call density (technical scope, Section 3.2) needs the classifier score of **every** window, not only the windows of the labeled clips. **Chorus doesn't export these yet.** I've just assumed a format below for them: the Chorus export's own columns, so an "export all windows" option in Chorus would produce it directly.

- One CSV per species (any file name ending in `.csv`; the example uses `<species_slug>.csv`)
- One row for every window of every recording, with none left out, including the windows that are also in `Chorus_detection_history.csv`. The number of windows at a point is the number of rows for that point.
- The same window grid as the Chorus export: windows are matched on `filename` and `detection_start_seconds`, so the start times must be equal exactly and the window length must be the same.

| Column | Content |
|---|---|
| `scientific_name` | species, one per file; matches the Chorus export |
| `location_name` | point; matches the Chorus export |
| `filename` | recording file name |
| `detection_start_seconds` | window start in the recording |
| `score` | classifier score, on the same scale as the Chorus export (0 to 1) |

Other columns (e.g. `review_status`, `recording_datetime`) are ignored.

### `2_Other_inputs/Raster_covariates/*.tif`

- Single-band GeoTIFF, one per covariate, any CRS
- File name without `.tif` = covariate name (starts with a letter; letters, digits, `.` and `_` only)
- All rasters are aligned to the grid of the first file (alphabetically), which is also the grid of every output map. nodata = -9999 (or the file's own nodata value).
- Every point must fall on a cell that has a value in every covariate.
- `Inputs/` holds the Calima and San Carlos covariates (`bio01_ann_temp`, `bio12_ann_precip`, `ndvi_2020`; EPSG:4326, longitude -76.80 to -74.61, latitude 3.70 to 6.45). Points outside that box need their own rasters.

### `2_Other_inputs/species.csv`

One row per species. Species in the call density output but not here are dropped from the BFI and listed in `species_not_scored.csv`.

| Column | Content |
|---|---|
| `scientific_name_avilist` | species; matches `scientific_name` in the Chorus export |
| `actual_or_imputed_ccs_max` | Partners in Flight conservation score, 0 to 20 |
| `func_spec_id` | functional group (any label) |

### `2_Other_inputs/areas.csv` (optional)

| Column | Content |
|---|---|
| `point` | `location_name` from the Chorus export; one row per point, and every point must be listed |
| `area` | area name |

Without this file, all points are one area called `all`.

### `2_Other_inputs/Encounter_rate/<species_slug>_encounter_rate.tif`

Regional eBird encounter rate per species, produced outside this repository (stage 1 of `Integrated/Two_stage/`). Any CRS. A band named `er_max` (set the band description), or weekly bands such as `er_week_43` chosen with `--er-band`. Values 0 to 1.

### `2_Other_inputs/eBird/checklists.parquet`, `observations.parquet`

Complete, effort-filtered eBird checklists, already on the machine (eBird data cannot be redistributed, so each user requests their own).

| File | One row per | Columns |
|---|---|---|
| `checklists.parquet` | checklist | `checklist_id`, `latitude`, `longitude`, `year`, `day_of_year`, `hours_of_day`, `duration_hrs`, `effort_distance_km`, `number_observers` |
| `observations.parquet` | checklist x species reported | `checklist_id`, `target` (scientific name, matching the Chorus export) |

A checklist with no row for a species counts as a non-detection.

## Outputs

Paths are relative to each analysis's `4_Expected_output/`.

### Call_density

Main outputs:

| File | One row per | Columns |
|---|---|---|
| `CSV/call_density_by_point.csv` | species x point | `species`, `point`, `latitude`, `longitude`, `recording_files`, `total_windows`, `labelled_windows`, `labelled_confirmed`, `unreviewed_windows`, `expected_calls_*`, `call_density_*` (posterior summaries; call density = expected calls / total windows) |

Diagnostics: `CSV/platt_status.csv`, `CSV/platt_parameters.csv`, `CSV/calibration_curves.csv`, `NETCDF/<species_slug>_platt_posterior.nc`.

### Occurrence

Main outputs:

| File | Content |
|---|---|
| `Logistic/GEOTIFF/<species_slug>_p.tif` | probability of occurrence (naive occupancy) per cell |
| `Logistic/GEOTIFF/species_richness.tif` | expected number of species per cell: the sum of the species maps, per posterior draw. The species included are listed in `Logistic/CSV/species_richness_species.csv`. |
| `Logistic/CSV/site_predictions.csv` | one row per species x point: `species`, `point`, `latitude`, `longitude`, `observed_visits`, `positive_detections`, `detected_at_site`, `naive_occupancy`, `naive_occupancy_probability_*` |
| `Logistic/CSV/parameter_estimates.csv` | one row per species x term: `species`, `submodel`, `term`, `mean`, `sd`, `lower_95`, `upper_95`, `prob_positive`, `rhat`, `ess_bulk`, `ess_tail`, and prior-posterior diagnostics |
| `Logistic/CSV/model_status.csv` | one row per species: `species`, `status` (`converged`, `not_converged`, `failed: ...`), counts and convergence diagnostics |

Also: `Logistic/JSON/<species_slug>_p.json` (everything about one species), `Logistic/NETCDF/<species_slug>_posterior.nc` (posterior draws), `Covariates/` (the covariate rasters as used).

### BFI

Main outputs:

| File | One row per | Columns |
|---|---|---|
| `CSV/bfi_by_site.csv` | deployment x point | `deployment`, `point`, `species_scored`, `functional_groups`, `area`, `latitude`, `longitude`, `functional_diversity_*`, `conservation_sum_*`, `bfi_*` (no `_sd`) |
| `CSV/bfi_by_area.csv` | deployment x area | `deployment`, `area`, `sites`, `bfi_mean`, `bfi_lower_95`, `bfi_upper_95` |

Also: `CSV/species_not_scored.csv`, `CSV/bfi_settings.csv`. `deployment` is `all` unless the call density file has a `deployment` column.

### Integrated/Two_stage

Main outputs:

| File | Content |
|---|---|
| `GEOTIFF/<species_slug>_psi.tif` | probability of occurrence, psi = 1 - exp(-lambda) |
| `GEOTIFF/<species_slug>_lambda.tif` | expected abundance lambda |
| `CSV/site_predictions.csv` | one row per species x point: `species`, `point`, `latitude`, `longitude`, `K`, `k`, `call_density`, `lambda_mean`, `lambda_lower_95`, `lambda_upper_95`, `psi_model_mean`, `psi_realised_mean`, `N_realised_mean`, `N_realised_lower_95`, `N_realised_upper_95`, `encounter_rate` |
| `CSV/parameter_estimates.csv` | one row per species x term: `species`, `term`, `mean`, `sd`, `lower_95`, `upper_95`, `prob_positive`, `rhat`, `ess_bulk`, `ess_tail` |
| `CSV/model_status.csv` | one row per species: `species`, `status`, site counts and convergence diagnostics |

Also: `CSV/covariate_scaling.csv`.

### Integrated/Joint

As Two_stage, with a `fit` column (`joint`, `ebird_only`, `acoustic_only`) in every table, no `encounter_rate` column, and maps named `GEOTIFF/<species_slug>_<fit>_psi.tif` and `<species_slug>_<fit>_lambda.tif`. The `ebird_only` fit has no `psi` map, because its `lambda` is relative.

Also: `CSV/covariate_scaling.csv`, `CSV/effort_scaling.csv`.

## Changes

- 2026-12-09: first version. Points are identified by `location_name` alone (no project prefix); unlabelled scores use the Chorus export's columns; point coordinates added to the call density, BFI and site prediction tables; species file names use `species_slug`; Occurrence writes `species_richness.tif`.
