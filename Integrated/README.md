# Integrated: eBird + acoustics (simple Stan model)

Scope for a first, simple integrated model, following the "Proposed integrated model" (Royle-Nichols) in the Escucha Aves notes. One species and one season per fit, with no dynamics.

Files:
- `integrated_rn.stan`: the model
- `01_two_stage.py`: the two-stage pipeline (below). It runs the Stan model on acoustics only, with a regional eBird encounter rate as a covariate.
- `02_joint.py`: the joint model (below). It fits eBird checklists and acoustic call density together, and needs the eBird checklists on the machine.
- `common.py`: settings and helpers shared by both scripts (`R_AC`, `EPS`, MCMC settings, raster and summary functions)
- `simulate_check.py`: simulates data, fits the joint, eBird-only and acoustics-only versions and prints the recovered parameters (needs cmdstanpy and CmdStan; about 1 minute)

## Two-stage pipeline (`01_two_stage.py`)

**Stage 1** is not run in this repository (e.g. the CONSERVA_AVES_INTEGRATED random forests). For each species it produces one regional eBird encounter-rate raster, `<species_slug>_encounter_rate.tif`, with an `er_max` band (or weekly `er_week_XX` bands). The slug is the lower-case scientific name with `_` separators.

**Stage 2** is this script, per species:
`log(lambda_s) = beta0 + gamma * z(cloglog(er_s)) + beta' z(local covariates_s)`
fitted to call density with `integrated_rn.stan` (`use_ebird = 0`).

How the regional predictor enters:
- `cloglog(er)` is used because, for a checklist, `er = 1 - exp(-lambda r)`, so `cloglog(er) = log(lambda) + log(r)`. An unscaled `gamma` of 1 means local abundance is proportional to the regional prediction. It is reported as the `cloglog_er (unscaled)` row.
- Encounter rates below `ER_FLOOR` (0.001) are set to 0.001. The stage 1 calibration returns exact zeros over most of the map.
- A covariate that is constant across the sites is dropped and listed in `dropped_covariates`. Typically this is an encounter rate at the floor at every site, meaning the regional model says the species is absent. The species is still fitted on its local covariates. These are the cases where acoustics tests the regional model.
- Stage 1 is treated as known: its uncertainty is not propagated.

Run from the repository root: `.venv/bin/python Integrated/01_two_stage.py`. Paths can be overridden with `--call-density`, `--chorus`, `--encounter-rate-dir`, `--local-covariate-dir`, `--output`, `--er-band` and `--species`.

### Inputs
- `../Call_density/4_Expected_output/CSV/call_density_by_point.csv`: `species`, `point`, `total_windows` (K), `expected_calls_mean` (rounded to k)
- `1_Input_from_chorus/Chorus_detection_history.csv`: site coordinates (`location_name`, `latitude`, `longitude`)
- `2_Other_inputs/Encounter_rate/*.tif`: stage 1 rasters, in any CRS
- `2_Other_inputs/Raster_covariates/*.tif` (optional): single-band local covariates. The first one (alphabetically) sets the prediction grid. Without any, the grid is the stage 1 raster's own grid, cropped to the sites plus `BUFFER_KM`.

### Outputs (`4_Expected_output/TwoStage/`)
- `CSV/model_status.csv`: per species: status, sites, sites with calls, sites at the floor, dropped covariates, `eps`, `N_max`, divergences, R-hat and ESS
- `CSV/parameter_estimates.csv`: coefficients (scaled), `phi` and the unscaled `gamma`
- `CSV/covariate_scaling.csv`: centring and scaling used for each species
- `CSV/site_predictions.csv`: per site:
  - call density and encounter rate
  - modelled `lambda` and `psi`
  - realised `N` and `psi`, given that site's recordings
- `GEOTIFF/<slug>_lambda.tif`, `<slug>_psi.tif`: mean, SD and 95% interval per cell

### Tested
On 37 real Calima and San Carlos site coordinates, real stage 1 rasters (*Aglaiocercus coelestis*, *Bangsia edwardsi*) and the Occurrence covariate rasters, with simulated call counts. All fits converged, and the true coefficients were inside the 95% intervals once `eps` matched the simulation.

- **`eps` matters.** The default (5th percentile of k/K) chose 1e-5 where the truth was 1e-3, and that biased the intercept upwards.
- **With 37 sites, `gamma` and the local effects are weakly identified** (95% intervals about ±1 on the scaled coefficients). This is the "second stage has little to explain" risk in the notes.

## Joint model (`02_joint.py`)

Fits `integrated_rn.stan` per species with both data streams (see Model below). By default each species is fitted three times: `joint`, `ebird_only` and `acoustic_only`, to show what each stream adds. Choose with `--fits`.

**The eBird checklists must already be on the machine.** The script does not download or filter eBird data. It stops with an error if these files are missing from `2_Other_inputs/eBird/`:

| File | One row per | Columns used |
|---|---|---|
| `checklists.parquet` | complete, effort-filtered checklist | `checklist_id`, `latitude`, `longitude`, `year`, `day_of_year`, `hours_of_day`, `duration_hrs`, `effort_distance_km`, `number_observers` |
| `observations.parquet` | checklist x species detection | `checklist_id`, `target` (scientific name, matching `species` in the call density file) |

This is the format `CONSERVA_AVES_INTEGRATED/processing_scripts/01_prepare_data.py` writes (`checklists_raw.parquet` there; other columns are ignored). A checklist with no row for a species counts as a non-detection, so the checklists must be complete ones.

What the script does with them:
- Keeps checklists within `BUFFER_KM` (25 km) of any ARU site, and within the deployment's season: from the first to the last Chorus `recording_datetime`, plus or minus `SEASON_PAD_DAYS` (30), by day of year. `YEAR_MIN` optionally drops old years.
- Effort covariates `w`: log duration, log(distance + 0.1 km), log observers, hour of day, and (hour - 12)^2. Standardised over the checklists used.
- Habitat covariates `x` (required): every `.tif` in `2_Other_inputs/Raster_covariates/`, sampled at checklists and sites and standardised over both together. The first one (alphabetically) sets the map grid.
- A species with no row in `observations.parquet` is reported as `not_in_ebird_observations` and not fitted.

Run from the repository root: `.venv/bin/python Integrated/02_joint.py`. Paths can be overridden with `--call-density`, `--chorus`, `--ebird-dir`, `--local-covariate-dir`, `--output`, `--fits` and `--species`.

### Outputs (`4_Expected_output/Joint/`)
- `CSV/model_status.csv`: per species and fit: status, checklists, eBird detections, sites, `eps`, `N_max`, divergences, R-hat and ESS
- `CSV/parameter_estimates.csv`: per species and fit: `beta0`, habitat `beta`, `phi`, and the eBird intercept and effort terms (`ebird_*`)
- `CSV/covariate_scaling.csv`, `CSV/effort_scaling.csv`: centring and scaling
- `CSV/site_predictions.csv`: per site and fit, as in the two-stage output
- `GEOTIFF/<slug>_<fit>_lambda.tif` and `<slug>_<fit>_psi.tif`: mean, SD and 95% interval per cell. The `ebird_only` fit has no `psi` map, because its `lambda` is relative (`beta0` = 0).

### Tested
On 52,863 real eBird checklists around the 37 Calima and San Carlos sites (1,257 left after the 25 km and season filters) and the Occurrence covariate rasters:
- **Simulated detections and call counts** from one known surface: all three fits converged. The joint fit recovered every true value inside its 95% interval (e.g. intercept 0.83 vs 0.8, eBird intercept -2.45 vs -2.5). Acoustics alone gave intervals about ±1.7 on the habitat effects; eBird alone and the joint fit about ±0.2. With 37 sites, the habitat effects come almost entirely from eBird, and acoustics sets the scale (`beta0`).
- **Real eBird detections** of *Ortalis columbiana* (317 of 1,257 checklists) with simulated call counts: joint and eBird-only fits converged, and the missing-file error was checked.

## Model

Both data streams share one abundance process. Each stream has its own observation model.

**Process.** For any location `i` (eBird checklist or ARU site):
`N_i ~ Poisson(lambda_i)`, `log(lambda_i) = beta0 + x_i' beta`

**eBird.** One row per complete checklist `j`. Each individual is detected with probability `r_j`, where `logit(r_j) = alpha0 + w_j' alpha` and `w` holds the effort covariates. Summing `N` out with the Poisson pgf (eq. 6 in the notes) gives:
`P(y_j = 1) = 1 - exp(-lambda_j * r_j)`
This is a cloglog binomial GLM, so it is fast for large numbers of checklists and needs no repeat visits.

**Acoustics.** One row per ARU site `s`, using the output of `Call_density/`:
- `K_s` = clips analysed
- `k_s` = clips with the species = `round(call_density_mean * K_s)`
- `theta(n) = 1 - (1 - eps) (1 - r_ac)^n` = probability that a clip contains the species when `n` individuals are present
- `k_s ~ BetaBinomial(K_s, theta(N_s) phi, (1 - theta(N_s)) phi)`, with `N_s` summed out over `0..N_max`

This replaces eq. 8 in the notes: instead of inverting call density to get `N` deterministically, it gives a proper likelihood, so `N_s` keeps its uncertainty and the Poisson process ties it to the habitat covariates.

**Fixed constants**
- `r_ac` (probability that one individual calls in a given 3 s clip) is fixed, as in the notes. It only sets the scale of `lambda`: when `theta` is small, `k/K ≈ eps + r_ac N`, so changing `r_ac` rescales `lambda` and leaves `beta` almost unchanged. Results are an **abundance index**, not absolute abundance, and they are not comparable between species.
- `eps` is the call density expected at a site with no individuals. It is needed because the Platt-calibrated call density is never exactly 0: summing small calibrated probabilities over ~2,500 clips gives a few "calls" even where the species is absent. Without `eps`, `N = 0` would be impossible at every site.

**Priors**
- `beta ~ N(0, 1)` (standardised covariates)
- `beta0 ~ N(0, 2)`
- `alpha0 ~ N(0, 1.5)`
- `alpha ~ N(0, 1)`
- `phi ~ LogNormal(log 50, 1)`

**Identifiability**
- From eBird alone, only the product `lambda * r` is identified. With `use_acoustic = 0`, `beta0` is fixed at 0, so the eBird-only surface is relative.
- In the joint fit, `beta0` is set by acoustics through `r_ac`, and `alpha0` absorbs the difference between the eBird and ARU footprints (traveling checklists cover far more area than an ARU).

## The dominance problem and weighting

The model does no explicit weighting. The between-site spread of call density is handled by `phi`: clips at a site are not independent (calling bouts, diel cycle), so a plain binomial over ~2,500 clips would treat each site as almost noise-free and let acoustics overwhelm eBird at the ARU sites. `phi` is estimated from how much call density varies between sites with similar habitat. It is the honest version of "how much is one site worth", but **its prior matters and should be checked with a sensitivity run**.

To show the information each stream adds, fit the same file three times:

| Fit | `use_ebird` | `use_acoustic` |
|---|---|---|
| Joint | 1 | 1 |
| eBird only | 1 | 0 |
| Acoustics only | 0 | 1 |

Then compare `beta` (estimates and posterior SD, i.e. contraction) and the maps. Maps should always be shown with their uncertainty. Two very similar mean maps don't mean acoustics added nothing if the joint map is narrower.

## Data preparation

| Input | Source | Prep |
|---|---|---|
| ARU sites, `K_s`, `k_s` | `Call_density/4_Expected_output/CSV/call_density_by_point.csv` (`total_windows`, `expected_calls_mean`) | Sites without labelled windows have no call density yet and are dropped |
| eBird checklists | `2_Other_inputs/eBird/*.parquet`, already on the machine (see Joint model) | Complete checklists, filtered for effort before they arrive; `02_joint.py` only clips them to the buffer and season. `y` = species reported |
| Habitat covariates `x` | `2_Other_inputs/Raster_covariates/*.tif` (e.g. copies of `Occurrence/2_Other_inputs/Raster_covariates/`, which cover both reserves plus ~25 km) | Sampled at checklist and ARU locations; standardised over the combined set; the same centring and scaling is used for the maps |
| `N_max` | data | `ceil(2 * max(k/K) / r_ac) + 20`; `N_max_reached` in `model_status.csv` flags fits where `N_real` gets close to it |

## Outputs

- **Maps** (computed in Python from the `beta0` and `beta` draws, as `Occurrence/01_SDM.py` already does): relative abundance `lambda = exp(beta0 + x' beta)` and occupancy `psi = 1 - exp(-lambda)` per cell, with mean, SD and 95% interval, for each of the three fits.
- **Covariate effects:** `beta`, plus effect curves.
- **Process-level vs realised values at ARU sites**, as asked in the notes:
  - `lambda_ac`, `psi_ac` = what the model predicts from habitat
  - `N_real`, `psi_real` = conditional on the acoustic data at that site

  A site with a ground-cuckoo shows up in `psi_real` even if the map says it shouldn't be there.

## Assumptions (first pass)

- No false positives in eBird.
- Call density is known exactly: the posterior mean is used, and its uncertainty isn't propagated.
- No acoustic detection covariates, only effort (`K_s`).
- No eBird georeferencing error and no spatial random effect.
- Checklists at the same location are independent: each checklist gets its own `N`.
- One species per fit; there is no sharing across species.

## Open decisions

1. **Season.** The notes say both "single season (May)" and "fit a single annual model to get started". Which one is it? `02_joint.py` currently uses the deployment's dates plus or minus 30 days.
2. **eBird buffer.** 25 km (deliverables, and the current `BUFFER_KM`) or 50 km (Model 1)? The current covariate rasters cover about 25 km.
3. **`r_ac` value.** Use one common value for all species (fine for a relative index), or species-specific values from the literature?
4. **`eps` value.** One option is the 5th percentile of the species' call density across sites; another is the calibrated call density at sites where review confirmed absence.
5. **Reserves.** One fit per species across both reserves (shared `beta`, as scoped here), or one fit per reserve?
