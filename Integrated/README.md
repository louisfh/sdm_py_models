# Integrated: eBird + acoustics (simple Stan model)

Scope for a first, simple integrated model, following the "Proposed integrated model" (Royle-Nichols) in the Escucha Aves notes. One species and one season per fit, with no dynamics.

Two analyses, each with its own `01_SDM.py`, inputs and outputs:
- `Two_stage/`: a regional eBird encounter rate (produced elsewhere) as a covariate for a local acoustic model. Runs the Stan model on acoustics only.
- `Joint/`: eBird checklists and acoustic call density fitted together. Needs the eBird checklists on the machine.

Shared by both, in this folder:
- `integrated_rn.stan`: the model (below)
- `common.py`: settings and helpers (`R_AC`, `EPS`, MCMC settings, raster and summary functions)
- `simulate_check.py`: simulates data, fits the joint, eBird-only and acoustics-only versions and prints the recovered parameters (needs cmdstanpy and CmdStan; about 1 minute)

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

## Outputs

- **Maps** (computed in Python from the `beta0` and `beta` draws, as `Occurrence/01_SDM.py` already does): relative abundance `lambda = exp(beta0 + x' beta)` and occupancy `psi = 1 - exp(-lambda)` per cell, with mean, SD and 95% interval, for each of the three fits (`Joint/`).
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

1. **Season.** The notes say both "single season (May)" and "fit a single annual model to get started". Which one is it? `Joint/01_SDM.py` currently uses the deployment's dates plus or minus 30 days.
2. **eBird buffer.** 25 km (deliverables, and the current `BUFFER_KM`) or 50 km (Model 1)? The current covariate rasters cover about 25 km.
3. **`r_ac` value.** Use one common value for all species (fine for a relative index), or species-specific values from the literature?
4. **`eps` value.** One option is the 5th percentile of the species' call density across sites; another is the calibrated call density at sites where review confirmed absence.
5. **Reserves.** One fit per species across both reserves (shared `beta`, as scoped here), or one fit per reserve?
