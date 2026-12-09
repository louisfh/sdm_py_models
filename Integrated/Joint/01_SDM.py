"""Joint model: eBird checklists and acoustic call density in one likelihood.

Per species, integrated_rn.stan with both data streams:
    N ~ Poisson(lambda),  log(lambda) = beta0 + beta' z(local covariates)     (shared)
    eBird:     P(y_j = 1) = 1 - exp(-lambda_j * r_j),  logit(r_j) = alpha0 + alpha' z(effort_j)
    Acoustics: k_s ~ BetaBinomial(K_s, theta(N_s), phi)

The eBird checklists must already be on this machine, in Inputs/2_Other_inputs/eBird/:
    checklists.parquet    one row per complete, effort-filtered checklist
    observations.parquet  one row per checklist x species detection
(the format written by CONSERVA_AVES_INTEGRATED/processing_scripts/01_prepare_data.py).
Checklists are kept within BUFFER_KM of any ARU site and within the acoustic
deployment's season (day of year of the Chorus recordings, +- SEASON_PAD_DAYS).

By default each species is fitted three times, to show what each data stream adds:
joint, eBird only (lambda relative: beta0 fixed at 0) and acoustics only.

Run from the repository root:
    .venv/bin/python Integrated/Joint/01_SDM.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cmdstanpy
import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # Integrated/: common.py, integrated_rn.stan
import common as c  # noqa: E402

cmdstanpy.disable_logging()

# Settings
BUFFER_KM = 25.0            # eBird checklists within this distance of any ARU site
SEASON_PAD_DAYS = 30        # season = first to last Chorus recording date, +- this many days
YEAR_MIN = None             # earliest eBird year kept; None = all years in the file
FITS = {                    # name: (use_ebird, use_acoustic)
    "joint": (1, 1),
    "ebird_only": (1, 0),
    "acoustic_only": (0, 1),
}

PROJECT_DIR = Path(__file__).resolve().parent
CHORUS_FILE = c.CHORUS_FILE
LOCAL_COVARIATE_DIR = c.RASTER_DIR                  # same covariates as Occurrence and Two_stage
EBIRD_DIR = c.OTHER_INPUTS_DIR / "eBird"
OUTPUT_DIR = c.RESULTS_ROOT / PROJECT_DIR.relative_to(c.REPO_DIR) / "4_Expected_output"

CHECKLIST_COLUMNS = ["checklist_id", "latitude", "longitude", "year", "day_of_year", "hours_of_day",
                     "duration_hrs", "effort_distance_km", "number_observers"]
OBSERVATION_COLUMNS = ["checklist_id", "target"]
EFFORT_NAMES = ["log_duration", "log_distance", "log_observers", "hour", "hour_from_noon_squared"]


def read_ebird(ebird_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = {name: ebird_dir / f"{name}.parquet" for name in ["checklists", "observations"]}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        c.fail("eBird checklists must be on this machine. Not found: " + ", ".join(missing)
               + " (format: CONSERVA_AVES_INTEGRATED/processing_scripts/01_prepare_data.py)")
    checklists = pd.read_parquet(paths["checklists"])
    observations = pd.read_parquet(paths["observations"])
    for table, columns, name in [(checklists, CHECKLIST_COLUMNS, "checklists"),
                                 (observations, OBSERVATION_COLUMNS, "observations")]:
        absent = [column for column in columns if column not in table.columns]
        if absent:
            c.fail(f"{name}.parquet is missing columns: {', '.join(absent)}")
    return checklists[CHECKLIST_COLUMNS].drop_duplicates("checklist_id"), observations


def in_season(day_of_year: pd.Series, recording_dates: pd.Series, pad_days: int) -> np.ndarray:
    """Day of year within [first recording - pad, last recording + pad], across year ends."""
    start = recording_dates.min() - pd.Timedelta(days=pad_days)
    end = recording_dates.max() + pd.Timedelta(days=pad_days)
    if (end - start).days >= 365:
        return np.ones(len(day_of_year), dtype=bool)
    first, last = start.day_of_year, end.day_of_year
    doy = day_of_year.to_numpy()
    return (doy >= first) & (doy <= last) if first <= last else (doy >= first) | (doy <= last)


def distance_to_nearest_km(lat, lon, site_lat, site_lon) -> np.ndarray:
    """Haversine distance from each point to the nearest site."""
    lat, lon = np.radians(np.asarray(lat, float))[:, None], np.radians(np.asarray(lon, float))[:, None]
    site_lat, site_lon = np.radians(np.asarray(site_lat, float)), np.radians(np.asarray(site_lon, float))
    a = (np.sin((site_lat - lat) / 2) ** 2
         + np.cos(lat) * np.cos(site_lat) * np.sin((site_lon - lon) / 2) ** 2)
    return (2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))).min(axis=1)


def effort_matrix(checklists: pd.DataFrame) -> np.ndarray:
    """Effort covariates: log duration, log(distance + 0.1 km), log observers, hour, (hour - 12)^2."""
    hour = checklists["hours_of_day"].to_numpy(float)
    return np.column_stack([
        np.log(checklists["duration_hrs"].to_numpy(float)),
        np.log(checklists["effort_distance_km"].to_numpy(float) + 0.1),
        np.log(checklists["number_observers"].to_numpy(float)),
        hour, (hour - 12) ** 2,
    ])


def standardise(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers, scales = values.mean(axis=0), values.std(axis=0, ddof=1)
    scales = np.where(np.isfinite(scales) & (scales > 0), scales, 1.0)
    return (values - centers) / scales, centers, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--call-density", type=Path, default=c.CALL_DENSITY_FILE)
    parser.add_argument("--chorus", type=Path, default=CHORUS_FILE,
                        help="for site coordinates and recording dates")
    parser.add_argument("--ebird-dir", type=Path, default=EBIRD_DIR)
    parser.add_argument("--local-covariate-dir", type=Path, default=LOCAL_COVARIATE_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--fits", nargs="*", default=list(FITS), choices=list(FITS))
    parser.add_argument("--species", nargs="*", default=None)
    args = parser.parse_args()

    # Inputs
    density = c.read_call_density(args.call_density, args.chorus)
    recording_dates = pd.to_datetime(
        pd.read_csv(args.chorus, usecols=["recording_datetime"])["recording_datetime"], errors="coerce").dropna()
    if recording_dates.empty:
        c.fail("Chorus file has no valid recording_datetime values (needed for the eBird season).")
    checklists, observations = read_ebird(args.ebird_dir)
    covariate_files = sorted(args.local_covariate_dir.glob("*.tif")) if args.local_covariate_dir.exists() else []
    if not covariate_files:
        c.fail(f"The joint model needs habitat covariates: no .tif files in {args.local_covariate_dir}")
    names = [path.stem for path in covariate_files]

    # eBird checklists in the area and season of the acoustic deployment
    sites = density.drop_duplicates("point")
    n_file = len(checklists)
    near = distance_to_nearest_km(checklists["latitude"], checklists["longitude"],
                                  sites["latitude"], sites["longitude"]) <= BUFFER_KM
    season = in_season(checklists["day_of_year"], recording_dates, SEASON_PAD_DAYS)
    recent = checklists["year"].to_numpy() >= YEAR_MIN if YEAR_MIN is not None else True
    checklists = checklists[near & season & recent].reset_index(drop=True)

    # Covariates on the grid of the first raster, sampled at checklists and sites
    grid = c.grid_of(covariate_files[0])
    stack = np.stack([c.read_on_grid(path, 1, grid) for path in covariate_files]).reshape(len(names), -1).T
    checklist_x = c.sample_points(grid, stack, checklists["longitude"], checklists["latitude"])
    complete = np.isfinite(checklist_x).all(axis=1) & np.isfinite(effort_matrix(checklists)).all(axis=1)
    checklists, checklist_x = checklists[complete].reset_index(drop=True), checklist_x[complete]
    print(f"eBird checklists: {n_file:,} in file; {int(near.sum()):,} within {BUFFER_KM:g} km of a site; "
          f"{len(checklists):,} also in season (day {recording_dates.min().day_of_year}-"
          f"{recording_dates.max().day_of_year} +- {SEASON_PAD_DAYS}) with covariates", flush=True)
    if checklists.empty:
        c.fail("No eBird checklists left in the area and season of the acoustic sites.")
    W, effort_centers, effort_scales = standardise(effort_matrix(checklists))

    out_csv, out_tif = args.output / "CSV", args.output / "GEOTIFF"
    out_csv.mkdir(parents=True, exist_ok=True)
    out_tif.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"covariate": EFFORT_NAMES, "center": effort_centers, "scale": effort_scales}).to_csv(
        out_csv / "effort_scaling.csv", index=False)
    model = CmdStanModel(stan_file=c.STAN_FILE)
    cells = np.flatnonzero(np.isfinite(stack).all(axis=1))

    ebird_species = set(observations["target"])
    species_list = sorted(args.species or density["species"].unique())
    status_rows, parameter_rows, site_rows, scaling_rows = [], [], [], []
    for index, name in enumerate(species_list, start=1):
        base = {"species": name, "ebird_checklists": len(checklists)}
        if name not in ebird_species:
            status_rows.append({**base, "status": "not_in_ebird_observations"})
            continue
        y = checklists["checklist_id"].isin(observations.loc[observations["target"] == name, "checklist_id"])
        base["ebird_detections"] = int(y.sum())

        data = density[density["species"] == name].reset_index(drop=True)
        site_x = c.sample_points(grid, stack, data["longitude"], data["latitude"])
        complete = np.isfinite(site_x).all(axis=1)
        data, site_x = data[complete].reset_index(drop=True), site_x[complete]
        base.update(sites=len(data), sites_dropped_no_covariates=int((~complete).sum()),
                    sites_with_calls=int((data["k"] > 0).sum()))
        if len(data) < c.MIN_SITES or data["k"].sum() == 0:
            status_rows.append({**base, "status": "skipped_too_few_sites_or_no_calls"})
            continue

        # Habitat covariates standardised over checklists and sites together
        scaled, centers, scales = standardise(np.vstack([checklist_x, site_x]))
        X_eb, X_ac = scaled[:len(checklist_x)], scaled[len(checklist_x):]
        scaling_rows += [{"species": name, "covariate": n, "center": m, "scale": s}
                         for n, m, s in zip(names, centers, scales)]
        design = np.column_stack([np.ones(len(cells)), (stack[cells] - centers) / scales])
        K, k = data["K"].to_numpy(), data["k"].to_numpy()
        eps, n_max = c.acoustic_constants(k, K)
        print(f"[{index}/{len(species_list)}] {name}: {base['ebird_detections']:,} eBird detections, "
              f"{len(data)} sites ({base['sites_with_calls']} with calls)", flush=True)

        for fit_name in args.fits:
            use_ebird, use_acoustic = FITS[fit_name]
            status = {**base, "fit": fit_name, "r_ac": c.R_AC, "eps": eps, "N_max": n_max}
            status_rows.append(status)
            fit = model.sample(data=c.stan_data(X_ac, K, k, eps, n_max, use_ebird, use_acoustic,
                                                X_eb, W, y.to_numpy(int)),
                               show_progress=False, **c.MCMC)
            terms = {"(Intercept)": "beta0"} if use_acoustic else {}
            terms.update({n: f"beta[{i + 1}]" for i, n in enumerate(names)})
            if use_acoustic:
                terms["phi"] = "phi[1]"
            if use_ebird:
                terms["ebird_intercept"] = "alpha0[1]"
                terms.update({f"ebird_{n}": f"alpha[{i + 1}]" for i, n in enumerate(EFFORT_NAMES)})
            parameters = c.parameter_table(fit, terms, species=name, fit=fit_name)
            parameter_rows += parameters
            status.update(c.convergence(fit, parameters))

            table, status["N_max_reached"] = c.site_table(fit, data, n_max, species=name, fit=fit_name)
            site_rows.append(table)
            # eBird only: lambda is relative (beta0 = 0), so no psi map
            for label, layers in c.map_layers(fit, design, with_psi=bool(use_acoustic)).items():
                c.write_layers(out_tif / f"{c.slugify(name)}_{fit_name}_{label}.tif", grid, cells, layers)

    pd.DataFrame(status_rows).to_csv(out_csv / "model_status.csv", index=False)
    if parameter_rows:
        pd.DataFrame(parameter_rows).to_csv(out_csv / "parameter_estimates.csv", index=False)
        pd.DataFrame(scaling_rows).to_csv(out_csv / "covariate_scaling.csv", index=False)
        pd.concat(site_rows).to_csv(out_csv / "site_predictions.csv", index=False)
    counts = pd.DataFrame(status_rows)["status"].value_counts().to_dict()
    print(f"Fits: {counts}")
    print("Outputs written to:", args.output)


if __name__ == "__main__":
    main()
