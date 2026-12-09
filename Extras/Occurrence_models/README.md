# Extras / Occurrence_models

**Not in the technical scope.** Section 3.1 asks for a logistic regression, which is in `Occurrence/`. These are the two other occurrence models that used to run alongside it, kept for comparison.

Fits two Bayesian models per species (PyMC) and projects them over the covariate rasters:

- Occupancy: z_i ~ Bernoulli(psi_i), y_ij ~ Bernoulli(z_i p), logit(psi_i) = X_i beta, constant p. z_i is marginalised out.
- Beta-binomial: k_i ~ BetaBinomial(n_i, mu_i phi, (1 - mu_i) phi), logit(mu_i) = X_i beta, one row per site; k_i = visits with a detection, n_i = observed visits, mu_i = expected proportion of visits with a detection, phi = precision. Sites with no observed visits are left out.
- Priors: logistic(0, 1) on every intercept and coefficient; phi ~ Exponential(mean 10)

The input handling, covariate standardisation, diagnostics and output layout are the same as in `Occurrence/01_SDM.py`.

Run from the repository root: `.venv/bin/python run.py Extras/Occurrence_models` (or `.venv/bin/python Extras/Occurrence_models/01_SDM.py`)

## Inputs (in the shared `Inputs/` folder)
- `Inputs/1_Input_from_chorus/Chorus_detection_history.csv` (confirmed = 1, rejected / uncertain = 0, unreviewed = missing): the same file as `Occurrence/` uses
- `Inputs/2_Other_inputs/Raster_covariates/*.tif`: the same covariates as `Occurrence/`

## Outputs (`4_Expected_output/`)
- `Covariates/`: raw and standardized covariate rasters and table
- `Occupancy/`, `BetaBinomial/`:
  - `GEOTIFF/<Species>_psi.tif` / `<Species>_mu.tif` (species name with `_` for spaces, e.g. `Ortalis_columbiana`): projected map (mean, sd, lower_95, upper_95)
  - `CSV/`: model status and diagnostics, site predictions (occupancy also gives detection probability and occupancy conditional on the detection history), parameter estimates
  - `JSON/`: per-species summary
  - `NETCDF/`: posterior draws
