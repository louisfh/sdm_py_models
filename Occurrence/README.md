# Occurrence

Modelled species occurrence (technical scope, Section 3.1): a Bayesian logistic regression per species, written in Stan (`logistic.stan`) and sampled with cmdstanpy, projected over the covariate rasters. It needs CmdStan installed (see Setup in the top-level README).

- Logistic: y_i ~ Bernoulli(p_i), logit(p_i) = X_i beta, one row per site; y_i = naive occupancy (1 if detected on any visit, else 0). Sites with no observed visits are left out.
- Priors: logistic(0, 1) on the intercept and every coefficient

The occupancy and beta-binomial models are not in the scope and are in `Extras/Occurrence_models/`. They use the same inputs.

Run from the repository root: `.venv/bin/python run.py Occurrence` (or `.venv/bin/python Occurrence/01_SDM.py`)

## Inputs (in the shared `Inputs/` folder)
- `Inputs/1_Input_from_chorus/Chorus_detection_history.csv` (confirmed = 1, rejected / uncertain = 0, unreviewed = missing)
- `Inputs/2_Other_inputs/Raster_covariates/*.tif`: one single-band raster per covariate, named after the file (tracked in git; see the top-level README)

## Outputs (`4_Expected_output/`)
- `Covariates/`: raw and standardized covariate rasters and table
- `Logistic/`:
  - `GEOTIFF/<Species>_p.tif`: projected map (mean, sd, lower_95, upper_95)
  - `CSV/`: model status and diagnostics, site predictions, parameter estimates
  - `JSON/`: per-species summary
  - `NETCDF/`: posterior draws
