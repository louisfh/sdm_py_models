# BFI

Bird-Friendliness Index per site and per area, from call density (technical scope, Section 3.5).

For each site and deployment, with call density `d_i`, conservation score `c_i` and functional group `g(i)` per species:
- `conservation_sum = sum_i d_i * c_i / 20`
- `functional_diversity` = Shannon diversity of call density summed within functional groups
- raw score = `conservation_sum * exp(functional_diversity)`, or `conservation_sum` alone when `WEIGHT_BY_FUNCTIONAL_DIVERSITY = False`
- `bfi` = raw score / reference (0 to 1). The reference is `REFERENCE` if set, otherwise the largest upper 95% bound of the raw score in the run.
- Area-level BFI = mean of the site-level BFI in the area, per deployment

Uncertainty comes from 1,000 beta-distributed draws of each call density, using its posterior mean and SD.

Run from the repository root: `.venv/bin/python run.py BFI` (or `.venv/bin/python BFI/01_SDM.py`)

## Inputs
- `Call_density/4_Expected_output/CSV/call_density_by_point.csv` (output of `Call_density/`, so run that first): columns `species`, `point`, `call_density_mean`, `call_density_sd`, and optionally `deployment` (default `all`)
- `Inputs/2_Other_inputs/species.csv`: `scientific_name_avilist`, `actual_or_imputed_ccs_max`, `func_spec_id`
- `Inputs/2_Other_inputs/areas.csv` (optional): `point`, `area`. Without it, all points are in one area, `all`.

## Outputs (`4_Expected_output/CSV/`)
- `bfi_by_site.csv`: BFI, conservation sum and functional diversity per deployment and point (mean, 95% interval)
- `bfi_by_area.csv`: area-level BFI per deployment and area
- `species_not_scored.csv`: species dropped because they are not in `species.csv`
- `bfi_settings.csv`: weighting, reference value and number of draws used
