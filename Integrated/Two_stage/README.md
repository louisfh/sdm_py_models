# Integrated / Two_stage: regional eBird encounter rate -> local acoustic abundance

**Stage 1** is not run in this repository (e.g. the CONSERVA_AVES_INTEGRATED random forests). For each species it produces one regional eBird encounter-rate raster, `<species_slug>_encounter_rate.tif`, with an `er_max` band (or weekly `er_week_XX` bands). The slug is the lower-case scientific name with `_` separators.

**Stage 2** is `01_SDM.py`, per species:
`log(lambda_s) = beta0 + gamma * z(cloglog(er_s)) + beta' z(local covariates_s)`
fitted to call density with `../integrated_rn.stan` (`use_ebird = 0`). The model itself is described in `../README.md`.

How the regional predictor enters:
- `cloglog(er)` is used because, for a checklist, `er = 1 - exp(-lambda r)`, so `cloglog(er) = log(lambda) + log(r)`. An unscaled `gamma` of 1 means local abundance is proportional to the regional prediction. It is reported as the `cloglog_er (unscaled)` row.
- Encounter rates below `ER_FLOOR` (0.001) are set to 0.001. The stage 1 calibration returns exact zeros over most of the map.
- A covariate that is constant across the sites is dropped and listed in `dropped_covariates`. Typically this is an encounter rate at the floor at every site, meaning the regional model says the species is absent. The species is still fitted on its local covariates. These are the cases where acoustics tests the regional model.
- Stage 1 is treated as known: its uncertainty is not propagated.

Run from the repository root: `.venv/bin/python run.py Integrated/Two_stage` (or `.venv/bin/python Integrated/Two_stage/01_SDM.py`). Paths can be overridden with `--call-density`, `--chorus`, `--encounter-rate-dir`, `--local-covariate-dir`, `--output`, `--er-band` and `--species`; `--no-local-covariates` fits the regional encounter rate alone.

## Inputs
- `Call_density/4_Expected_output/CSV/call_density_by_point.csv` (output of `Call_density/`, so run that first): `species`, `point`, `total_windows` (K), `expected_calls_mean` (rounded to k)
- `Inputs/1_Input_from_chorus/Chorus_detection_history.csv`: site coordinates (`location_name`, `latitude`, `longitude`)
- `Inputs/2_Other_inputs/Encounter_rate/*.tif`: stage 1 rasters, in any CRS
- `Inputs/2_Other_inputs/Raster_covariates/*.tif`: the shared covariate rasters, used as local covariates by default. The first one (alphabetically) sets the prediction grid. With `--no-local-covariates` (or no rasters), the grid is the stage 1 raster's own grid, cropped to the sites plus `BUFFER_KM`.

## Outputs (`4_Expected_output/`)
- `CSV/model_status.csv`: per species: status, sites, sites with calls, sites at the floor, dropped covariates, `eps`, `N_max`, divergences, R-hat and ESS
- `CSV/parameter_estimates.csv`: coefficients (scaled), `phi` and the unscaled `gamma`
- `CSV/covariate_scaling.csv`: centring and scaling used for each species
- `CSV/site_predictions.csv`: per site:
  - call density and encounter rate
  - modelled `lambda` and `psi`
  - realised `N` and `psi`, given that site's recordings
- `GEOTIFF/<slug>_lambda.tif`, `<slug>_psi.tif`: mean, SD and 95% interval per cell

## Tested
On 37 real Calima and San Carlos site coordinates, real stage 1 rasters (*Aglaiocercus coelestis*, *Bangsia edwardsi*) and the Occurrence covariate rasters, with simulated call counts. All fits converged, and the true coefficients were inside the 95% intervals once `eps` matched the simulation.

- **`eps` matters.** The default (5th percentile of k/K) chose 1e-5 where the truth was 1e-3, and that biased the intercept upwards.
- **With 37 sites, `gamma` and the local effects are weakly identified** (95% intervals about ±1 on the scaled coefficients). This is the "second stage has little to explain" risk in the notes.
