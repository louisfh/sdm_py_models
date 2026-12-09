"""Two-stage model: regional eBird encounter rate -> local acoustic abundance.

Stage 1 (offline, Kitzes Lab, not run here): a regional eBird encounter-rate model
per species, delivered as <species_slug>_encounter_rate.tif with an "er_max" band
(e.g. from the CONSERVA_AVES_INTEGRATED random forests).

Stage 2 (this script), per species, with integrated_rn.stan run acoustics only
(use_ebird = 0, so no eBird data is needed here):
    N_s ~ Poisson(lambda_s)
    log(lambda_s) = beta0 + gamma * z(cloglog(er_s)) + beta' z(local covariates_s)
    k_s ~ BetaBinomial(K_s, theta(N_s), phi)    (call density, see integrated_rn.stan)

cloglog(er) is used because encounter rate = 1 - exp(-lambda * r) for a checklist,
so cloglog(er) = log(lambda) + log(r): an unscaled gamma of 1 means local abundance is
proportional to the regional prediction. Encounter rates below ER_FLOOR are set to
ER_FLOOR (the stage 1 calibration returns exact zeros over most of the map). Stage 1 is
treated as known (no uncertainty).

Run from the repository root:
    .venv/bin/python Integrated/01_two_stage.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import rasterio
import cmdstanpy
from cmdstanpy import CmdStanModel
from rasterio.warp import Resampling, reproject, transform as transform_points
from rasterio.windows import from_bounds

cmdstanpy.disable_logging()

# Settings
ER_BAND = "er_max"          # stage 1 band; e.g. er_week_43 to match an Oct-Nov deployment
ER_FLOOR = 0.001            # encounter rates below this (incl. exact 0) are set to it
R_AC = 0.01                 # fixed P(one individual calls in a given clip); sets the scale of lambda
EPS = None                  # call density at N = 0; None = 5th percentile of k/K across sites
EPS_MIN = 1e-5
BUFFER_KM = 25.0            # prediction extent around the sites when there are no local covariates
MIN_SITES = 5
MCMC = dict(chains=4, iter_warmup=1000, iter_sampling=1000, seed=2026)
MAP_DRAWS = 500             # posterior draws used for the maps
RHAT_THRESHOLD, ESS_THRESHOLD = 1.01, 400

PROJECT_DIR = Path(__file__).resolve().parent
STAN_FILE = PROJECT_DIR / "integrated_rn.stan"
CALL_DENSITY_FILE = PROJECT_DIR.parent / "Call_density" / "4_Expected_output" / "CSV" / "call_density_by_point.csv"
CHORUS_FILE = PROJECT_DIR / "1_Input_from_chorus" / "Chorus_detection_history.csv"
ENCOUNTER_RATE_DIR = PROJECT_DIR / "2_Other_inputs" / "Encounter_rate"
LOCAL_COVARIATE_DIR = PROJECT_DIR / "2_Other_inputs" / "Raster_covariates"
OUTPUT_DIR = PROJECT_DIR / "4_Expected_output" / "TwoStage"
LAYERS = ["mean", "sd", "lower_95", "upper_95"]


def fail(message: str) -> None:
    sys.exit("Error: " + message)


def slugify(name: str) -> str:
    """Same file naming as the stage 1 scripts."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def read_on_grid(path: Path, band: int, grid: dict) -> np.ndarray:
    """One band resampled (bilinear) onto the grid; nodata becomes NaN."""
    out = np.full(grid["shape"], np.nan, dtype="float64")
    with rasterio.open(path) as source:
        data = source.read(band).astype("float64")
        if source.nodata is not None:
            data[data == source.nodata] = np.nan
        reproject(data, out, src_transform=source.transform, src_crs=source.crs,
                  dst_transform=grid["transform"], dst_crs=grid["crs"],
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out


def band_index(path: Path, name: str) -> int:
    with rasterio.open(path) as source:
        if name not in source.descriptions:
            fail(f"{path.name} has no band {name!r} (bands: {source.descriptions})")
        return source.descriptions.index(name) + 1


def grid_around_sites(path: Path, lon: np.ndarray, lat: np.ndarray, buffer_km: float) -> dict:
    """Window of the raster's own grid around the sites, plus a buffer."""
    with rasterio.open(path) as source:
        x, y = transform_points("EPSG:4326", source.crs, lon, lat)
        buffer = buffer_km * (1000.0 if source.crs.is_projected else 1 / 111.0)
        window = from_bounds(min(x) - buffer, min(y) - buffer, max(x) + buffer, max(y) + buffer,
                             transform=source.transform).round_offsets().round_lengths()
        return {"crs": source.crs, "transform": source.window_transform(window),
                "shape": (int(window.height), int(window.width))}


def grid_of(path: Path) -> dict:
    with rasterio.open(path) as source:
        return {"crs": source.crs, "transform": source.transform, "shape": source.shape}


def cloglog_floored(er: np.ndarray, floor: float = ER_FLOOR) -> tuple[np.ndarray, float]:
    """cloglog(er) with er clipped to [floor, 1 - 1e-9]; NaN stays NaN."""
    clipped = np.clip(er, floor, 1 - 1e-9)
    return np.log(-np.log1p(-clipped)), float(floor)


def summarise(draws: np.ndarray, axis: int = -1) -> dict:
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=axis)
    return {"mean": draws.mean(axis=axis), "sd": draws.std(axis=axis, ddof=1),
            "lower_95": lower, "upper_95": upper}


def write_layers(path: Path, grid: dict, cells: np.ndarray, layers: dict) -> None:
    profile = dict(driver="GTiff", height=grid["shape"][0], width=grid["shape"][1], count=len(layers),
                   dtype="float32", crs=grid["crs"], transform=grid["transform"], nodata=np.nan,
                   compress="deflate")
    with rasterio.open(path, "w", **profile) as destination:
        for band, (name, values) in enumerate(layers.items(), start=1):
            full = np.full(grid["shape"][0] * grid["shape"][1], np.nan, dtype="float32")
            full[cells] = values
            destination.write(full.reshape(grid["shape"]), band)
            destination.set_band_description(band, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--call-density", type=Path, default=CALL_DENSITY_FILE)
    parser.add_argument("--chorus", type=Path, default=CHORUS_FILE, help="for site coordinates")
    parser.add_argument("--encounter-rate-dir", type=Path, default=ENCOUNTER_RATE_DIR)
    parser.add_argument("--local-covariate-dir", type=Path, default=LOCAL_COVARIATE_DIR,
                        help="single-band .tif files; missing or empty = regional predictor only")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--er-band", default=ER_BAND)
    parser.add_argument("--species", nargs="*", default=None)
    args = parser.parse_args()

    # Inputs: call density per species and point, site coordinates
    for path in [args.call_density, args.chorus]:
        if not path.exists():
            fail(f"Required input file not found: {path}")
    density = pd.read_csv(args.call_density)
    required = ["species", "point", "total_windows", "expected_calls_mean"]
    if not set(required) <= set(density.columns):
        fail("Call density input must contain: " + ", ".join(required))
    chorus = pd.read_csv(args.chorus, usecols=["location_name", "latitude", "longitude"])
    sites = chorus.drop_duplicates("location_name").rename(columns={"location_name": "point"})
    if sites[["latitude", "longitude"]].isna().any().any():
        fail("Chorus rows must have coordinates.")
    density = density.merge(sites, on="point", how="left")
    if density["latitude"].isna().any():
        fail("Points without coordinates in the Chorus file: "
             + ", ".join(sorted(density.loc[density["latitude"].isna(), "point"].unique())))
    density = density[density["total_windows"] > 0].copy()
    density["K"] = density["total_windows"].astype(int)
    density["k"] = np.minimum(np.round(density["expected_calls_mean"]).astype(int), density["K"])

    # Local covariates and the prediction grid
    local_files = sorted(args.local_covariate_dir.glob("*.tif")) if args.local_covariate_dir.exists() else []
    local_names = [path.stem for path in local_files]
    species_list = sorted(args.species or density["species"].unique())
    er_files = {name: args.encounter_rate_dir / f"{slugify(name)}_encounter_rate.tif" for name in species_list}
    available = [name for name in species_list if er_files[name].exists()]
    if not available:
        fail(f"No stage 1 rasters (<species_slug>_encounter_rate.tif) found in {args.encounter_rate_dir}")
    if local_files:
        grid = grid_of(local_files[0])
    else:
        grid = grid_around_sites(er_files[available[0]], sites["longitude"].to_numpy(),
                                 sites["latitude"].to_numpy(), BUFFER_KM)
    local_stack = [read_on_grid(path, 1, grid) for path in local_files]
    print(f"Prediction grid: {grid['shape'][0]} x {grid['shape'][1]} cells; "
          f"local covariates: {', '.join(local_names) or 'none'}", flush=True)

    out_csv, out_tif = args.output / "CSV", args.output / "GEOTIFF"
    out_csv.mkdir(parents=True, exist_ok=True)
    out_tif.mkdir(parents=True, exist_ok=True)
    model = CmdStanModel(stan_file=STAN_FILE)

    status_rows, parameter_rows, site_rows, scaling_rows = [], [], [], []
    for index, name in enumerate(species_list, start=1):
        status = {"species": name, "status": "", "er_band": args.er_band}
        status_rows.append(status)
        if name not in available:
            status["status"] = "no_encounter_rate_raster"
            continue

        # Covariates on the grid: cloglog(er) first, then local covariates
        er = read_on_grid(er_files[name], band_index(er_files[name], args.er_band), grid)
        regional, floor = cloglog_floored(er)
        names = ["cloglog_er"] + local_names
        stack = np.stack([regional] + local_stack).reshape(len(names), -1).T
        status["er_floor"] = floor

        # Sites: the grid cell containing each point
        data = density[density["species"] == name].reset_index(drop=True)
        x, y = transform_points("EPSG:4326", grid["crs"], data["longitude"].to_numpy(), data["latitude"].to_numpy())
        rows, cols = rasterio.transform.rowcol(grid["transform"], x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < grid["shape"][0]) & (cols >= 0) & (cols < grid["shape"][1])
        site_x = np.full((len(data), len(names)), np.nan)
        site_x[inside] = stack[rows[inside] * grid["shape"][1] + cols[inside]]
        complete = np.isfinite(site_x).all(axis=1)
        status["sites_dropped_no_covariates"] = int((~complete).sum())
        data, site_x = data[complete].reset_index(drop=True), site_x[complete]
        status["sites"] = len(data)
        status["sites_at_floor"] = int((site_x[:, 0] <= np.log(-np.log1p(-floor)) + 1e-12).sum())
        status["sites_with_calls"] = int((data["k"] > 0).sum())
        site_er = 1 - np.exp(-np.exp(site_x[:, 0]))
        if len(data) < MIN_SITES or data["k"].sum() == 0:
            status["status"] = "skipped_too_few_sites_or_no_calls"
            continue

        # A covariate that is constant across the sites (e.g. encounter rate at the floor
        # everywhere) carries no information: drop it and report it
        centers, scales = site_x.mean(axis=0), site_x.std(axis=0, ddof=1)
        keep = np.isfinite(scales) & (scales > 0)
        status["dropped_covariates"] = "; ".join(n for n, kept in zip(names, keep) if not kept)
        names = [n for n, kept in zip(names, keep) if kept]
        site_x, stack, centers, scales = site_x[:, keep], stack[:, keep], centers[keep], scales[keep]
        scaling_rows += [{"species": name, "covariate": n, "center": c, "scale": s}
                         for n, c, s in zip(names, centers, scales)]
        X = (site_x - centers) / scales

        K, k = data["K"].to_numpy(), data["k"].to_numpy()
        eps = EPS if EPS is not None else max(EPS_MIN, float(np.quantile(k / K, 0.05)))
        n_max = int(np.ceil(2 * (k / K).max() / R_AC)) + 20
        status.update(r_ac=R_AC, eps=eps, N_max=n_max)
        print(f"[{index}/{len(species_list)}] {name}: {len(data)} sites, {status['sites_with_calls']} with calls",
              flush=True)

        # Stage 2 fit: acoustics only
        fit = model.sample(data=dict(
            P=len(names), use_ebird=0, use_acoustic=1,
            J=0, X_eb=np.zeros((0, len(names))), Q=0, W_eb=np.zeros((0, 0)), y_eb=np.zeros(0, dtype=int),
            S=len(data), X_ac=X, K=K, k=k, r_ac=R_AC, eps=eps, N_max=n_max,
        ), show_progress=False, **MCMC)

        draws = fit.draws(concat_chains=False)          # (draw, chain, column)
        columns = list(fit.column_names)

        def chains(column):
            return draws[:, :, columns.index(column)].T  # (chain, draw)

        terms = {"(Intercept)": "beta0", **{n: f"beta[{i + 1}]" for i, n in enumerate(names)}, "phi": "phi[1]"}
        parameters = []
        for term, column in terms.items():
            values = chains(column)
            flat = values.reshape(-1)
            parameters.append({
                "species": name, "term": term, **{key: float(v) for key, v in summarise(flat).items()},
                "prob_positive": float((flat > 0).mean()),
                "rhat": float(az.rhat(values)), "ess_bulk": float(az.ess(values, method="bulk")),
                "ess_tail": float(az.ess(values, method="tail", prob=(0.05, 0.95))),
            })
        # gamma on the unscaled cloglog(er) scale: 1 = proportional to the regional prediction
        if "cloglog_er" in names:
            gamma = chains("beta[1]").reshape(-1) / scales[0]
            parameters.append({"species": name, "term": "cloglog_er (unscaled)",
                               **{key: float(v) for key, v in summarise(gamma).items()},
                               "prob_positive": float((gamma > 0).mean())})
        parameter_rows += parameters
        table = pd.DataFrame(parameters).dropna(subset=["rhat"])
        divergences = int(fit.divergences.sum())
        status.update(divergences=divergences, max_rhat=table["rhat"].max(),
                      min_ess=table[["ess_bulk", "ess_tail"]].min().min())
        status["status"] = ("converged" if divergences == 0 and status["max_rhat"] < RHAT_THRESHOLD
                            and status["min_ess"] >= ESS_THRESHOLD else "not_converged")

        # Sites: modelled (process-level) and realised (given the acoustic data)
        n_real = fit.stan_variable("N_real")
        status["N_max_reached"] = bool((np.quantile(n_real, 0.975, axis=0) >= 0.9 * n_max).any())
        lam = summarise(fit.stan_variable("lambda_ac"), axis=0)
        n_sum = summarise(n_real.astype(float), axis=0)
        site_rows.append(pd.DataFrame({
            "species": name, "point": data["point"], "K": K, "k": k, "call_density": k / K,
            "encounter_rate": site_er,
            "lambda_mean": lam["mean"], "lambda_lower_95": lam["lower_95"], "lambda_upper_95": lam["upper_95"],
            "psi_model_mean": fit.stan_variable("psi_ac").mean(axis=0),
            "psi_realised_mean": fit.stan_variable("psi_real").mean(axis=0),
            "N_realised_mean": n_sum["mean"], "N_realised_lower_95": n_sum["lower_95"],
            "N_realised_upper_95": n_sum["upper_95"],
        }))

        # Maps: lambda and psi = 1 - exp(-lambda) per cell, from MAP_DRAWS draws
        coefficients = np.column_stack([fit.stan_variable("beta0"), fit.stan_variable("beta")])
        coefficients = coefficients[np.linspace(0, len(coefficients) - 1, MAP_DRAWS).astype(int)]
        cells = np.flatnonzero(np.isfinite(stack).all(axis=1))
        design = np.column_stack([np.ones(len(cells)), (stack[cells] - centers) / scales])
        maps = {"lambda": {key: np.empty(len(cells)) for key in LAYERS},
                "psi": {key: np.empty(len(cells)) for key in LAYERS}}
        for start in range(0, len(cells), 20000):
            chunk = slice(start, start + 20000)
            lam_draws = np.exp(design[chunk] @ coefficients.T)
            for label, values in [("lambda", lam_draws), ("psi", 1 - np.exp(-lam_draws))]:
                for key, summary in summarise(values).items():
                    maps[label][key][chunk] = summary
        for label in maps:
            write_layers(out_tif / f"{slugify(name)}_{label}.tif", grid, cells, maps[label])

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
