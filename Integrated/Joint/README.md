# Integrated / Joint: eBird checklists and acoustic call density in one model

`01_SDM.py` fits `../integrated_rn.stan` per species with both data streams (the model is described in `../README.md`). By default each species is fitted three times: `joint`, `ebird_only` and `acoustic_only`, to show what each stream adds. Choose with `--fits`.

**The eBird checklists must already be on the machine.** The script does not download or filter eBird data. It stops with an error if these files are missing from `Inputs/2_Other_inputs/eBird/`:

| File | One row per | Columns used |
|---|---|---|
| `checklists.parquet` | complete, effort-filtered checklist | `checklist_id`, `latitude`, `longitude`, `year`, `day_of_year`, `hours_of_day`, `duration_hrs`, `effort_distance_km`, `number_observers` |
| `observations.parquet` | checklist x species detection | `checklist_id`, `target` (scientific name, matching `species` in the call density file) |

This is the format `CONSERVA_AVES_INTEGRATED/processing_scripts/01_prepare_data.py` writes (`checklists_raw.parquet` there; other columns are ignored). A checklist with no row for a species counts as a non-detection, so the checklists must be complete ones.

What the script does with them:
- Keeps checklists within `BUFFER_KM` (25 km) of any ARU site, and within the deployment's season: from the first to the last Chorus `recording_datetime`, plus or minus `SEASON_PAD_DAYS` (30), by day of year. `YEAR_MIN` optionally drops old years.
- Effort covariates `w`: log duration, log(distance + 0.1 km), log observers, hour of day, and (hour - 12)^2. Standardised over the checklists used.
- Habitat covariates `x` (required): every `.tif` in the shared `Inputs/2_Other_inputs/Raster_covariates/`, sampled at checklists and sites and standardised over both together. The first one (alphabetically) sets the map grid.
- A species with no row in `observations.parquet` is reported as `not_in_ebird_observations` and not fitted.

Run from the repository root: `.venv/bin/python run.py Integrated/Joint` (or `.venv/bin/python Integrated/Joint/01_SDM.py`). Paths can be overridden with `--call-density`, `--chorus`, `--ebird-dir`, `--local-covariate-dir`, `--output`, `--fits` and `--species`.

## Outputs (`4_Expected_output/`)
- `CSV/model_status.csv`: per species and fit: status, checklists, eBird detections, sites, `eps`, `N_max`, divergences, R-hat and ESS
- `CSV/parameter_estimates.csv`: per species and fit: `beta0`, habitat `beta`, `phi`, and the eBird intercept and effort terms (`ebird_*`)
- `CSV/covariate_scaling.csv`, `CSV/effort_scaling.csv`: centring and scaling
- `CSV/site_predictions.csv`: per site and fit: call density, modelled `lambda` and `psi`, realised `N` and `psi`
- `GEOTIFF/<slug>_<fit>_lambda.tif` and `<slug>_<fit>_psi.tif`: mean, SD and 95% interval per cell. The `ebird_only` fit has no `psi` map, because its `lambda` is relative (`beta0` = 0).

## Tested
On 52,863 real eBird checklists around the 37 Calima and San Carlos sites (1,257 left after the 25 km and season filters) and the Occurrence covariate rasters:
- **Simulated detections and call counts** from one known surface: all three fits converged. The joint fit recovered every true value inside its 95% interval (e.g. intercept 0.83 vs 0.8, eBird intercept -2.45 vs -2.5). Acoustics alone gave intervals about ±1.7 on the habitat effects; eBird alone and the joint fit about ±0.2. With 37 sites, the habitat effects come almost entirely from eBird, and acoustics sets the scale (`beta0`).
- **Real eBird detections** of *Ortalis columbiana* (317 of 1,257 checklists) with simulated call counts: joint and eBird-only fits converged, and the missing-file error was checked.

## Inputs

| Input | Source | Prep |
|---|---|---|
| Site coordinates and recording dates | `Inputs/1_Input_from_chorus/Chorus_detection_history.csv` (`location_name`, `latitude`, `longitude`, `recording_datetime`) | Dates set the eBird season |
| ARU sites, `K_s`, `k_s` | `Call_density/4_Expected_output/CSV/call_density_by_point.csv` (`total_windows`, `expected_calls_mean`) | Sites without labelled windows have no call density yet and are dropped |
| eBird checklists | `Inputs/2_Other_inputs/eBird/*.parquet`, already on the machine (see above) | Complete checklists, filtered for effort before they arrive; `01_SDM.py` only clips them to the buffer and season. `y` = species reported |
| Habitat covariates `x` | `Inputs/2_Other_inputs/Raster_covariates/*.tif` (shared with Occurrence; the current files cover both reserves plus ~25 km) | Sampled at checklist and ARU locations; standardised over the combined set; the same centring and scaling is used for the maps |
| `N_max` | data | `ceil(2 * max(k/K) / r_ac) + 20`; `N_max_reached` in `model_status.csv` flags fits where `N_real` gets close to it |
