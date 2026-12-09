"""Bird-Friendliness Index (BFI) per site and per area, from call density.

Follows Section 3.5 of the technical scope:
  For each species at a site, call density is combined with a conservation score,
  optionally weighted by the site's functional diversity. The area-level BFI is the
  average of the site-level values in the area, for each deployment.

For site s (in one deployment), species i with call density d_i, conservation score
c_i (Partners in Flight CCS, max 20) and functional group g(i):
  conservation_s = sum_i d_i * c_i / CCS_MAX
  H_s            = Shannon diversity of call density summed within functional groups
                   (Section 3.4, weighted version)
  raw_s          = conservation_s * exp(H_s)   if WEIGHT_BY_FUNCTIONAL_DIVERSITY
                   conservation_s              otherwise
  BFI_s          = raw_s / reference, reference = REFERENCE or, if None, the largest
                   upper 95% bound of raw_s in this run (so every reported value is 0 to 1)
exp(H_s), the effective number of functional groups, is used as the weight so that a
site with one functional group gets weight 1 instead of 0.

Uncertainty: call density per species and site is drawn from a beta distribution with
the posterior mean and SD from Call_density, and the BFI is computed per draw.

Run from the repository root:
    .venv/bin/python BFI/01_SDM.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Settings
WEIGHT_BY_FUNCTIONAL_DIVERSITY = True
CCS_MAX = 20            # maximum possible Continental Concern Score
REFERENCE = None        # fixed raw score that maps to BFI = 1; None = derived from this run
N_DRAWS = 1000
SEED = 2026

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
# Shared inputs, and where results are written. Defaults: Inputs/ and this folder.
# run.py --inputs/--results/--example set these environment variables.
INPUTS_DIR = Path(os.environ.get("SDM_INPUTS_DIR", REPO_DIR / "Inputs")).resolve()
RESULTS_ROOT = Path(os.environ.get("SDM_RESULTS_DIR", REPO_DIR)).resolve()
RESULTS_DIR = RESULTS_ROOT / PROJECT_DIR.relative_to(REPO_DIR)
CALL_DENSITY_FILE = RESULTS_ROOT / "Call_density" / "4_Expected_output" / "CSV" / "call_density_by_point.csv"
SPECIES_FILE = INPUTS_DIR / "2_Other_inputs" / "species.csv"
AREAS_FILE = INPUTS_DIR / "2_Other_inputs" / "areas.csv"
OUTPUT_DIR = RESULTS_DIR / "4_Expected_output" / "CSV"


def fail(message: str) -> None:
    sys.exit("Error: " + message)


def beta_draws(mean: np.ndarray, sd: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draws (rows x n) from beta distributions with the given mean and SD.

    SD is capped just below the largest SD a beta distribution with that mean can have;
    rows with SD 0 (or mean 0 or 1) are returned as constants.
    """
    mean = np.clip(mean, 0.0, 1.0)
    variance = np.minimum(sd**2, 0.999 * mean * (1 - mean))
    draws = np.repeat(mean[:, None], n, axis=1)
    random = variance > 0
    concentration = mean[random] * (1 - mean[random]) / variance[random] - 1
    draws[random] = rng.beta(mean[random, None] * concentration[:, None],
                             (1 - mean[random, None]) * concentration[:, None],
                             size=(random.sum(), n))
    return draws


def summarise(draws: np.ndarray, prefix: str) -> dict:
    """Mean and 95% interval along the last axis."""
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=-1)
    return {f"{prefix}_mean": draws.mean(axis=-1), f"{prefix}_lower_95": lower, f"{prefix}_upper_95": upper}


def shannon(group_totals: np.ndarray) -> np.ndarray:
    """Shannon diversity over the first axis (functional groups); 0 where the total is 0."""
    total = group_totals.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        proportion = group_totals / total
        terms = np.where(proportion > 0, -proportion * np.log(proportion), 0.0)
    return np.where(total > 0, terms.sum(axis=0), 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--call-density", type=Path, default=CALL_DENSITY_FILE)
    parser.add_argument("--species", type=Path, default=SPECIES_FILE)
    parser.add_argument("--areas", type=Path, default=AREAS_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    # Inputs
    for path in [args.call_density, args.species]:
        if not path.exists():
            fail(f"Required input file not found: {path}")
    density = pd.read_csv(args.call_density)
    required = ["species", "point", "call_density_mean", "call_density_sd"]
    if not set(required) <= set(density.columns):
        fail("Call density input must contain: " + ", ".join(required))
    if "deployment" not in density.columns:
        density["deployment"] = "all"
    if density.duplicated(["deployment", "point", "species"]).any():
        fail("Call density input has more than one row per deployment, point and species.")

    species = pd.read_csv(args.species).rename(columns={
        "scientific_name_avilist": "species", "actual_or_imputed_ccs_max": "ccs", "func_spec_id": "group"})
    if not {"species", "ccs", "group"} <= set(species.columns):
        fail("Species file must contain scientific_name_avilist, actual_or_imputed_ccs_max and func_spec_id.")
    if species["species"].duplicated().any() or species[["ccs", "group"]].isna().any().any():
        fail("Species file must have one row per species with a conservation score and functional group.")
    if not species["ccs"].between(0, CCS_MAX).all():
        fail(f"Conservation scores must be between 0 and {CCS_MAX}.")

    if args.areas.exists():
        areas = pd.read_csv(args.areas)
        if not {"point", "area"} <= set(areas.columns) or areas["point"].duplicated().any():
            fail("Areas file must have one row per point with columns point and area.")
    else:
        areas = pd.DataFrame({"point": density["point"].unique(), "area": "all"})
    if not density["point"].isin(areas["point"]).all():
        fail("Points missing from the areas file: "
             + ", ".join(sorted(set(density["point"]) - set(areas["point"]))))

    # Species without a conservation score or functional group are dropped and reported
    unscored = sorted(set(density["species"]) - set(species["species"]))
    data = density.merge(species[["species", "ccs", "group"]], on="species", how="inner")
    if data.empty:
        fail("No species in the call density input are in the species file.")

    # Call density draws: one row per deployment x point x species
    rng = np.random.default_rng(SEED)
    data = data.sort_values(["deployment", "point", "species"]).reset_index(drop=True)
    draws = beta_draws(data["call_density_mean"].to_numpy(float),
                       data["call_density_sd"].fillna(0).to_numpy(float), N_DRAWS, rng)

    # Site-level components, per draw
    site_keys = data[["deployment", "point"]].drop_duplicates().reset_index(drop=True)
    site_index = pd.MultiIndex.from_frame(site_keys).get_indexer(
        pd.MultiIndex.from_frame(data[["deployment", "point"]]))
    groups = np.sort(data["group"].unique())
    group_index = np.searchsorted(groups, data["group"].to_numpy())

    conservation = np.zeros((len(site_keys), N_DRAWS))
    np.add.at(conservation, site_index, draws * (data["ccs"].to_numpy(float) / CCS_MAX)[:, None])
    group_totals = np.zeros((len(groups), len(site_keys), N_DRAWS))
    np.add.at(group_totals, (group_index, site_index), draws)
    diversity = shannon(group_totals)
    raw = conservation * np.exp(diversity) if WEIGHT_BY_FUNCTIONAL_DIVERSITY else conservation

    reference = REFERENCE if REFERENCE is not None else float(np.quantile(raw, 0.975, axis=1).max())
    if not reference > 0:
        fail("BFI reference must be above 0.")
    bfi = raw / reference

    per_site = data.groupby(["deployment", "point"]).agg(
        species_scored=("species", "size"), functional_groups=("group", "nunique"))
    sites = site_keys.join(per_site, on=["deployment", "point"]).assign(
        area=lambda frame: frame["point"].map(areas.set_index("point")["area"]))
    for column in ["latitude", "longitude"]:   # passed through from Call_density when present
        if column in density.columns:
            sites[column] = sites["point"].map(density.drop_duplicates("point").set_index("point")[column])
    sites = pd.concat([
        sites,
        pd.DataFrame({**summarise(diversity, "functional_diversity"),
                      **summarise(conservation, "conservation_sum"),
                      **summarise(bfi, "bfi")}),
    ], axis=1)

    # Area level: mean of the site-level BFI per area and deployment, per draw
    area_rows = []
    for (deployment, area), members in sites.groupby(["deployment", "area"]):
        area_draws = bfi[members.index].mean(axis=0)
        area_rows.append({"deployment": deployment, "area": area, "sites": len(members),
                          **{key: float(value) for key, value in summarise(area_draws, "bfi").items()}})
    area_table = pd.DataFrame(area_rows)

    # Outputs
    args.output.mkdir(parents=True, exist_ok=True)
    sites.to_csv(args.output / "bfi_by_site.csv", index=False)
    area_table.to_csv(args.output / "bfi_by_area.csv", index=False)
    pd.DataFrame({"species": unscored}).to_csv(args.output / "species_not_scored.csv", index=False)
    pd.DataFrame([{"weight_by_functional_diversity": WEIGHT_BY_FUNCTIONAL_DIVERSITY, "ccs_max": CCS_MAX,
                   "reference": reference, "reference_source": "fixed" if REFERENCE is not None else "this run",
                   "draws": N_DRAWS, "seed": SEED}]).to_csv(args.output / "bfi_settings.csv", index=False)
    print(f"Sites: {len(sites)}; areas: {len(area_table)}; species dropped without a score: {len(unscored)}")
    print("Outputs written to:", args.output)


if __name__ == "__main__":
    main()
