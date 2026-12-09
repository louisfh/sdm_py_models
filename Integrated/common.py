"""Settings and helpers shared by Two_stage/01_SDM.py and Joint/01_SDM.py."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform as transform_points
from rasterio.windows import from_bounds

# Acoustic submodel and sampling settings
R_AC = 0.01                 # fixed P(one individual calls in a given clip); sets the scale of lambda
EPS = None                  # call density at N = 0; None = 5th percentile of k/K across sites
EPS_MIN = 1e-5
MIN_SITES = 5
MCMC = dict(chains=4, iter_warmup=1000, iter_sampling=1000, seed=2026)
MAP_DRAWS = 500             # posterior draws used for the maps
RHAT_THRESHOLD, ESS_THRESHOLD = 1.01, 400
LAYERS = ["mean", "sd", "lower_95", "upper_95"]

INTEGRATED_DIR = Path(__file__).resolve().parent
STAN_FILE = INTEGRATED_DIR / "integrated_rn.stan"
REPO_DIR = INTEGRATED_DIR.parent
# Shared inputs, and where results are written. Defaults: Inputs/ and the repository.
# run.py --inputs/--results/--example set these environment variables.
INPUTS_DIR = Path(os.environ.get("SDM_INPUTS_DIR", REPO_DIR / "Inputs")).resolve()
RESULTS_ROOT = Path(os.environ.get("SDM_RESULTS_DIR", REPO_DIR)).resolve()
CALL_DENSITY_FILE = RESULTS_ROOT / "Call_density" / "4_Expected_output" / "CSV" / "call_density_by_point.csv"
CHORUS_FILE = INPUTS_DIR / "1_Input_from_chorus" / "Chorus_detection_history.csv"
OTHER_INPUTS_DIR = INPUTS_DIR / "2_Other_inputs"
RASTER_DIR = OTHER_INPUTS_DIR / "Raster_covariates"


def fail(message: str) -> None:
    sys.exit("Error: " + message)


def slugify(name: str) -> str:
    """File naming shared with the stage 1 eBird scripts."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# Rasters

def grid_of(path: Path) -> dict:
    with rasterio.open(path) as source:
        return {"crs": source.crs, "transform": source.transform, "shape": source.shape}


def grid_around_sites(path: Path, lon: np.ndarray, lat: np.ndarray, buffer_km: float) -> dict:
    """Window of the raster's own grid around the sites, plus a buffer."""
    with rasterio.open(path) as source:
        x, y = transform_points("EPSG:4326", source.crs, lon, lat)
        buffer = buffer_km * (1000.0 if source.crs.is_projected else 1 / 111.0)
        window = from_bounds(min(x) - buffer, min(y) - buffer, max(x) + buffer, max(y) + buffer,
                             transform=source.transform).round_offsets().round_lengths()
        return {"crs": source.crs, "transform": source.window_transform(window),
                "shape": (int(window.height), int(window.width))}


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


def sample_points(grid: dict, stack: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Values (points x covariates) of the grid cell containing each point; NaN outside the grid.

    stack: cells x covariates, cells in row-major order of the grid.
    """
    x, y = transform_points("EPSG:4326", grid["crs"], np.asarray(lon, float), np.asarray(lat, float))
    rows, cols = (np.asarray(v) for v in rasterio.transform.rowcol(grid["transform"], x, y))
    inside = (rows >= 0) & (rows < grid["shape"][0]) & (cols >= 0) & (cols < grid["shape"][1])
    values = np.full((len(rows), stack.shape[1]), np.nan)
    values[inside] = stack[rows[inside] * grid["shape"][1] + cols[inside]]
    return values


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


# Acoustic input

def read_call_density(call_density: Path, chorus: Path) -> pd.DataFrame:
    """Call density per species and point with K, k and the point's coordinates."""
    for path in [call_density, chorus]:
        if not path.exists():
            fail(f"Required input file not found: {path}")
    density = pd.read_csv(call_density)
    required = ["species", "point", "total_windows", "expected_calls_mean"]
    if not set(required) <= set(density.columns):
        fail("Call density input must contain: " + ", ".join(required))
    sites = (pd.read_csv(chorus, usecols=["location_name", "latitude", "longitude"])
             .drop_duplicates("location_name").rename(columns={"location_name": "point"}))
    if sites[["latitude", "longitude"]].isna().any().any():
        fail("Chorus rows must have coordinates.")
    # Coordinates come from the Chorus export (Call_density's own copy is dropped to avoid a clash)
    density = density.drop(columns=["latitude", "longitude"], errors="ignore").merge(sites, on="point", how="left")
    if density["latitude"].isna().any():
        fail("Points without coordinates in the Chorus file: "
             + ", ".join(sorted(density.loc[density["latitude"].isna(), "point"].unique())))
    density = density[density["total_windows"] > 0].copy()
    density["K"] = density["total_windows"].astype(int)
    density["k"] = np.minimum(np.round(density["expected_calls_mean"]).astype(int), density["K"])
    return density


def acoustic_constants(k: np.ndarray, K: np.ndarray) -> tuple[float, int]:
    """eps (call density at N = 0) and N_max (upper bound of the sum over N)."""
    eps = EPS if EPS is not None else max(EPS_MIN, float(np.quantile(k / K, 0.05)))
    n_max = int(np.ceil(2 * (k / K).max() / R_AC)) + 20
    return eps, n_max


def stan_data(X_ac, K, k, eps, n_max, use_ebird=0, use_acoustic=1, X_eb=None, W_eb=None, y_eb=None) -> dict:
    P = X_ac.shape[1]
    if not use_ebird or X_eb is None:
        X_eb, W_eb, y_eb = np.zeros((0, P)), np.zeros((0, 0)), np.zeros(0, dtype=int)
    return dict(P=P, use_ebird=int(use_ebird), use_acoustic=int(use_acoustic),
                J=len(y_eb), X_eb=X_eb, Q=W_eb.shape[1], W_eb=W_eb, y_eb=np.asarray(y_eb, dtype=int),
                S=len(k), X_ac=X_ac, K=K, k=k, r_ac=R_AC, eps=eps, N_max=n_max)


# Fit summaries

def summarise(draws: np.ndarray, axis: int = -1) -> dict:
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=axis)
    return {"mean": draws.mean(axis=axis), "sd": draws.std(axis=axis, ddof=1),
            "lower_95": lower, "upper_95": upper}


def chains(fit, column: str) -> np.ndarray:
    """(chain, draw) array of one Stan output column, e.g. 'beta[1]'."""
    return fit.draws(concat_chains=False)[:, :, list(fit.column_names).index(column)].T


def parameter_table(fit, terms: dict[str, str], /, **labels) -> list[dict]:
    """Posterior summary and diagnostics; terms maps output name -> Stan column."""
    rows = []
    for term, column in terms.items():
        values = chains(fit, column)
        flat = values.reshape(-1)
        rows.append({
            **labels, "term": term, **{key: float(v) for key, v in summarise(flat).items()},
            "prob_positive": float((flat > 0).mean()),
            "rhat": float(az.rhat(values)), "ess_bulk": float(az.ess(values, method="bulk")),
            "ess_tail": float(az.ess(values, method="tail", prob=(0.05, 0.95))),
        })
    return rows


def convergence(fit, parameters: list[dict]) -> dict:
    table = pd.DataFrame(parameters).dropna(subset=["rhat"])
    result = {"divergences": int(fit.divergences.sum()), "max_rhat": float(table["rhat"].max()),
              "min_ess": float(table[["ess_bulk", "ess_tail"]].min().min())}
    result["status"] = ("converged" if result["divergences"] == 0 and result["max_rhat"] < RHAT_THRESHOLD
                        and result["min_ess"] >= ESS_THRESHOLD else "not_converged")
    return result


def site_table(fit, data: pd.DataFrame, n_max: int, /, **labels) -> tuple[pd.DataFrame, bool]:
    """Modelled and realised values at the ARU sites; also whether N_real got close to N_max."""
    n_real = fit.stan_variable("N_real")
    lam = summarise(fit.stan_variable("lambda_ac"), axis=0)
    n_sum = summarise(n_real.astype(float), axis=0)
    table = pd.DataFrame({
        **labels, "point": data["point"].to_numpy(),
        "latitude": data["latitude"].to_numpy(), "longitude": data["longitude"].to_numpy(), "K": data["K"].to_numpy(), "k": data["k"].to_numpy(),
        "call_density": (data["k"] / data["K"]).to_numpy(),
        "lambda_mean": lam["mean"], "lambda_lower_95": lam["lower_95"], "lambda_upper_95": lam["upper_95"],
        "psi_model_mean": fit.stan_variable("psi_ac").mean(axis=0),
        "psi_realised_mean": fit.stan_variable("psi_real").mean(axis=0),
        "N_realised_mean": n_sum["mean"], "N_realised_lower_95": n_sum["lower_95"],
        "N_realised_upper_95": n_sum["upper_95"],
    })
    return table, bool((np.quantile(n_real, 0.975, axis=0) >= 0.9 * n_max).any())


def map_layers(fit, design: np.ndarray, with_psi: bool = True) -> dict:
    """lambda (and psi = 1 - exp(-lambda)) summaries per cell from MAP_DRAWS draws.

    design: cells x (1 + P), intercept column first, covariates already scaled.
    """
    coefficients = np.column_stack([fit.stan_variable("beta0"), fit.stan_variable("beta")])
    coefficients = coefficients[np.linspace(0, len(coefficients) - 1, MAP_DRAWS).astype(int)]
    labels = ["lambda", "psi"] if with_psi else ["lambda"]
    maps = {label: {key: np.empty(len(design)) for key in LAYERS} for label in labels}
    for start in range(0, len(design), 20000):
        chunk = slice(start, start + 20000)
        lam = np.exp(design[chunk] @ coefficients.T)
        for label, values in [("lambda", lam), ("psi", 1 - np.exp(-lam))][:len(labels)]:
            for key, summary in summarise(values).items():
                maps[label][key][chunk] = summary
    return maps
