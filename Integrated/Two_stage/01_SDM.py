"""Two-stage model: regional eBird encounter rate -> local acoustic abundance.

Stage 1 (not run here): a regional eBird encounter-rate model per species,
delivered as <species_slug>_encounter_rate.tif with an "er_max" band (e.g. from
the CONSERVA_AVES_INTEGRATED random forests).

Stage 2 (this script), per species, with integrated_rn.stan run acoustics only
(use_ebird = 0):
    N_s ~ Poisson(lambda_s)
    log(lambda_s) = beta0 + gamma * z(cloglog(er_s)) + beta' z(local covariates_s)
    k_s ~ BetaBinomial(K_s, theta(N_s), phi)    (call density, see integrated_rn.stan)

cloglog(er) is used because encounter rate = 1 - exp(-lambda * r) for a checklist,
so cloglog(er) = log(lambda) + log(r): an unscaled gamma of 1 means local abundance is
proportional to the regional prediction. Encounter rates below ER_FLOOR are set to
ER_FLOOR (the stage 1 calibration returns exact zeros over most of the map). Stage 1 is
treated as known (no uncertainty).

Run from the repository root:
    .venv/bin/python Integrated/Two_stage/01_SDM.py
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
ER_BAND = "er_max"          # stage 1 band; e.g. er_week_43 to match an Oct-Nov deployment
ER_FLOOR = 0.001            # encounter rates below this (incl. exact 0) are set to it
BUFFER_KM = 25.0            # prediction extent around the sites when there are no local covariates

PROJECT_DIR = Path(__file__).resolve().parent
CHORUS_FILE = c.CHORUS_FILE
LOCAL_COVARIATE_DIR = c.RASTER_DIR                  # same covariates as Occurrence and Joint
ENCOUNTER_RATE_DIR = c.OTHER_INPUTS_DIR / "Encounter_rate"
OUTPUT_DIR = c.RESULTS_ROOT / PROJECT_DIR.relative_to(c.REPO_DIR) / "4_Expected_output"


def cloglog_floored(er: np.ndarray, floor: float = ER_FLOOR) -> tuple[np.ndarray, float]:
    """cloglog(er) with er clipped to [floor, 1 - 1e-9]; NaN stays NaN."""
    clipped = np.clip(er, floor, 1 - 1e-9)
    return np.log(-np.log1p(-clipped)), float(floor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--call-density", type=Path, default=c.CALL_DENSITY_FILE)
    parser.add_argument("--chorus", type=Path, default=CHORUS_FILE, help="for site coordinates")
    parser.add_argument("--encounter-rate-dir", type=Path, default=ENCOUNTER_RATE_DIR)
    parser.add_argument("--local-covariate-dir", type=Path, default=LOCAL_COVARIATE_DIR,
                        help="single-band .tif files (default: the shared covariate rasters)")
    parser.add_argument("--no-local-covariates", action="store_true",
                        help="use the regional encounter rate as the only covariate")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--er-band", default=ER_BAND)
    parser.add_argument("--species", nargs="*", default=None)
    args = parser.parse_args()

    density = c.read_call_density(args.call_density, args.chorus)

    # Local covariates and the prediction grid
    local_files = ([] if args.no_local_covariates or not args.local_covariate_dir.exists()
                   else sorted(args.local_covariate_dir.glob("*.tif")))
    local_names = [path.stem for path in local_files]
    species_list = sorted(args.species or density["species"].unique())
    er_files = {name: args.encounter_rate_dir / f"{c.slugify(name)}_encounter_rate.tif" for name in species_list}
    available = [name for name in species_list if er_files[name].exists()]
    if not available:
        c.fail(f"No stage 1 rasters (<species_slug>_encounter_rate.tif) found in {args.encounter_rate_dir}")
    if local_files:
        grid = c.grid_of(local_files[0])
    else:
        sites = density.drop_duplicates("point")
        grid = c.grid_around_sites(er_files[available[0]], sites["longitude"].to_numpy(),
                                   sites["latitude"].to_numpy(), BUFFER_KM)
    local_stack = [c.read_on_grid(path, 1, grid) for path in local_files]
    print(f"Prediction grid: {grid['shape'][0]} x {grid['shape'][1]} cells; "
          f"local covariates: {', '.join(local_names) or 'none'}", flush=True)

    out_csv, out_tif = args.output / "CSV", args.output / "GEOTIFF"
    out_csv.mkdir(parents=True, exist_ok=True)
    out_tif.mkdir(parents=True, exist_ok=True)
    model = CmdStanModel(stan_file=c.STAN_FILE)

    status_rows, parameter_rows, site_rows, scaling_rows = [], [], [], []
    for index, name in enumerate(species_list, start=1):
        status = {"species": name, "status": "", "er_band": args.er_band}
        status_rows.append(status)
        if name not in available:
            status["status"] = "no_encounter_rate_raster"
            continue

        # Covariates on the grid: cloglog(er) first, then local covariates
        er = c.read_on_grid(er_files[name], c.band_index(er_files[name], args.er_band), grid)
        regional, floor = cloglog_floored(er)
        names = ["cloglog_er"] + local_names
        stack = np.stack([regional] + local_stack).reshape(len(names), -1).T
        status["er_floor"] = floor

        # Sites: the grid cell containing each point
        data = density[density["species"] == name].reset_index(drop=True)
        site_x = c.sample_points(grid, stack, data["longitude"], data["latitude"])
        complete = np.isfinite(site_x).all(axis=1)
        status["sites_dropped_no_covariates"] = int((~complete).sum())
        data, site_x = data[complete].reset_index(drop=True), site_x[complete]
        status["sites"] = len(data)
        status["sites_at_floor"] = int((site_x[:, 0] <= np.log(-np.log1p(-floor)) + 1e-12).sum())
        status["sites_with_calls"] = int((data["k"] > 0).sum())
        site_er = 1 - np.exp(-np.exp(site_x[:, 0]))
        if len(data) < c.MIN_SITES or data["k"].sum() == 0:
            status["status"] = "skipped_too_few_sites_or_no_calls"
            continue

        # A covariate that is constant across the sites (e.g. encounter rate at the floor
        # everywhere) carries no information: drop it and report it
        centers, scales = site_x.mean(axis=0), site_x.std(axis=0, ddof=1)
        keep = np.isfinite(scales) & (scales > 0)
        status["dropped_covariates"] = "; ".join(n for n, kept in zip(names, keep) if not kept)
        names = [n for n, kept in zip(names, keep) if kept]
        site_x, stack, centers, scales = site_x[:, keep], stack[:, keep], centers[keep], scales[keep]
        scaling_rows += [{"species": name, "covariate": n, "center": m, "scale": s}
                         for n, m, s in zip(names, centers, scales)]
        X = (site_x - centers) / scales

        K, k = data["K"].to_numpy(), data["k"].to_numpy()
        eps, n_max = c.acoustic_constants(k, K)
        status.update(r_ac=c.R_AC, eps=eps, N_max=n_max)
        print(f"[{index}/{len(species_list)}] {name}: {len(data)} sites, {status['sites_with_calls']} with calls",
              flush=True)

        # Stage 2 fit: acoustics only
        fit = model.sample(data=c.stan_data(X, K, k, eps, n_max), show_progress=False, **c.MCMC)

        terms = {"(Intercept)": "beta0", **{n: f"beta[{i + 1}]" for i, n in enumerate(names)}, "phi": "phi[1]"}
        parameters = c.parameter_table(fit, terms, species=name)
        # gamma on the unscaled cloglog(er) scale: 1 = proportional to the regional prediction
        if "cloglog_er" in names:
            gamma = c.chains(fit, "beta[1]").reshape(-1) / scales[0]
            parameters.append({"species": name, "term": "cloglog_er (unscaled)",
                               **{key: float(v) for key, v in c.summarise(gamma).items()},
                               "prob_positive": float((gamma > 0).mean())})
        parameter_rows += parameters
        status.update(c.convergence(fit, parameters))

        # Sites: modelled (process-level) and realised (given the acoustic data)
        table, status["N_max_reached"] = c.site_table(fit, data, n_max, species=name)
        site_rows.append(table.assign(encounter_rate=site_er))

        # Maps: lambda and psi = 1 - exp(-lambda) per cell
        cells = np.flatnonzero(np.isfinite(stack).all(axis=1))
        design = np.column_stack([np.ones(len(cells)), (stack[cells] - centers) / scales])
        for label, layers in c.map_layers(fit, design).items():
            c.write_layers(out_tif / f"{c.slugify(name)}_{label}.tif", grid, cells, layers)

    pd.DataFrame(status_rows).to_csv(out_csv / "model_status.csv", index=False)
    if parameter_rows:
        pd.DataFrame(parameter_rows).to_csv(out_csv / "parameter_estimates.csv", index=False)
        pd.DataFrame(scaling_rows).to_csv(out_csv / "covariate_scaling.csv", index=False)
        pd.concat(site_rows).to_csv(out_csv / "site_predictions.csv", index=False)
    counts = pd.DataFrame(status_rows)["status"].value_counts().to_dict()
    print(f"Species: {counts}")
    print("Outputs written to:", args.output)


if __name__ == "__main__":
    main()
