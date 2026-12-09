# Integrated: eBird + acoustics (simple Stan model)

Scope for a first, simple integrated model, following the "Proposed integrated model" (Royle-Nichols) in the Escucha Aves notes. One species and one season per fit, with no dynamics.

Files:
- `integrated_rn.stan`: the model
- `01_two_stage.py`: the two-stage pipeline (below). It runs the Stan model on acoustics only, so WildMon never needs eBird data.
- `simulate_check.py`: simulates data, fits the joint, eBird-only and acoustics-only versions and prints the recovered parameters (needs cmdstanpy and CmdStan; about 1 minute)

## Two-stage pipeline (`01_two_stage.py`)

**Stage 1** runs offline (Kitzes Lab, e.g. the CONSERVA_AVES_INTEGRATED random forests). For each species it produces one regional eBird encounter-rate raster, `<species_slug>_encounter_rate.tif`, with an `er_max` band (or weekly `er_week_XX` bands). The slug is the lower-case scientific name with `_` separators.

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

## Data preparation (not written yet)

| Input | Source | Prep |
|---|---|---|
| ARU sites, `K_s`, `k_s` | `Call_density/4_Expected_output/CSV/call_density_by_point.csv` (`total_windows`, `expected_calls_mean`) | Sites without labelled windows have no call density yet and are dropped |
| eBird checklists | eBird Basic Dataset for the reserve + buffer, same season | Complete checklists only; drop extreme durations and distances; `y` = species reported. Effort `w`: log duration, log(distance + 0.1), number of observers, hours since sunrise |
| Habitat covariates `x` | `Occurrence/2_Other_inputs/Raster_covariates/*.tif` (current extent covers both reserves plus ~25 km) | Sample at checklist and ARU locations; standardise over the combined set; use the same centring and scaling for the raster |
| `N_max` | data | `ceil(2 * max(k/K) / r_ac) + 20`, then check that the posterior of `N_real` stays well below it |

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

1. **Season.** The notes say both "single season (May)" and "fit a single annual model to get started". Which one is it?
2. **eBird buffer.** 25 km (deliverables) or 50 km (Model 1)? The current covariate rasters cover about 25 km.
3. **`r_ac` value.** Use one common value for all species (fine for a relative index), or species-specific values from the literature?
4. **`eps` value.** One option is the 5th percentile of the species' call density across sites; another is the calibrated call density at sites where review confirmed absence.
5. **Reserves.** One fit per species across both reserves (shared `beta`, as scoped here), or one fit per reserve?
