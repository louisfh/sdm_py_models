# Integrated: eBird + acoustics (simple Stan model)

This is an example integrated model, and should not be considered the final product. I'm pushing this so we have an example of what the workflow will look like and how computationally heavy it is. One species and one season per fit.

There are two variants of this analysis, each with its own `01_SDM.py`.
- `Two_stage/`: a regional eBird encounter rate (fitted elsewhere) as a covariate for a local acoustic model. Runs the Stan model on acoustics only. The intention here is to keep what has to be run on the cloud relatively light.
- `Joint/`: eBird checklists and acoustic call density fitted together in a single bayesian hierarchical model. Needs the eBird checklists on the machine (a couple of gigabytes if filtered to only the local area) and will be computationally heavier.

For both of these in this folder we have:
- `integrated_rn.stan`: the model
- `common.py`: settings and helpers (`R_AC`, `EPS`, MCMC settings, raster and summary functions)
- `simulate_check.py`: Runs a quick simulation to fit the joint, eBird-only and acoustics-only versions and print the recovered parameters.

## Model

This is a joint likelihood with a shared abundance process. There are two submodels, one for acoustics and one for ebird data.

**Process.** For any location `i` (eBird checklist or ARU site):
`N_i ~ Poisson(lambda_i)`, `log(lambda_i) = beta0 + x_i' beta`

**eBird.** One row per complete checklist `j`. Each individual is detected with probability `r_j`, where `logit(r_j) = alpha0 + w_j' alpha` and `w` holds the effort covariates. Summing `N` out with the Poisson pgf (eq. 6 in the notes) gives:
`P(y_j = 1) = 1 - exp(-lambda_j * r_j)`
This is a cloglog binomial GLM, so it is fast for large numbers of checklists and doesn't need repeated visits.

**Acoustics.** One row per ARU site `s`, using the output of `Call_density/`:
- `K_s` = clips analysed
- `k_s` = clips that are positives = `round(call_density_mean * K_s)`
- `theta(n) = 1 - (1 - eps) (1 - r_ac)^n` = probability that a clip contains the species when `n` individuals are present
- `k_s ~ BetaBinomial(K_s, theta(N_s) phi, (1 - theta(N_s)) phi)`, with `N_s` summed out over `0..N_max`


**Fixed constants**
- `r_ac` (probability that one individual calls in a given 3 s clip) is fixe. It only sets the scale of `lambda`: when `theta` is small, `k/K ≈ eps + r_ac N`, so changing `r_ac` rescales `lambda` and leaves `beta` almost unchanged. Results are an **abundance index**, not absolute abundance, and they are not comparable between species.
- `eps` is the call density expected at a site with no individuals. It is needed because the Platt-calibrated call density is never exactly 0: summing small calibrated probabilities over ~2,500 clips gives a few "calls" even where the species is absent. Without `eps`, `N = 0` would be impossible. Again, this is a work in progress.

**Priors**
- `beta ~ N(0, 1)` (standardised covariates)
- `beta0 ~ N(0, 2)`
- `alpha0 ~ N(0, 1.5)`
- `alpha ~ N(0, 1)`
- `phi ~ LogNormal(log 50, 1)`

**Identifiability**
- From eBird alone, only the product `lambda * r` is identified. With `use_acoustic = 0`, `beta0` is fixed at 0, so the eBird-only surface is relative.
- In the joint fit, `beta0` is set by acoustics through `r_ac`, and `alpha0` absorbs the difference between the eBird and ARU footprints (traveling checklists cover far more area than an ARU).

| Fit | `use_ebird` | `use_acoustic` |
|---|---|---|
| Joint | 1 | 1 |
| eBird only | 1 | 0 |
| Acoustics only | 0 | 1 |

Then compare `beta` (estimates and posterior SD, i.e. contraction) and the maps. 

## Outputs

- **Maps** (computed in Python from the `beta0` and `beta` draws, as `Occurrence/01_SDM.py` already does): relative abundance `lambda = exp(beta0 + x' beta)` and occupancy `psi = 1 - exp(-lambda)` per cell, with mean, SD and 95% interval, for each of the three fits (`Joint/`).
- **Covariate effects:** `beta`, plus effect curves.
- **Process-level vs realised values at ARU sites**:
  - `lambda_ac`, `psi_ac` = what the model predicts from habitat
  - `N_real`, `psi_real` = conditional on the acoustic data at that site

## Assumptions (first pass)

- No false positives in eBird.
- Call density is known exactly: the posterior mean is used, and its uncertainty isn't propagated.
- No acoustic detection covariates, only effort (`K_s`).
- No eBird georeferencing error and no spatial random effect.
- Checklists at the same location are independent: each checklist gets its own `N`.
