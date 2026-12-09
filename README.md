# sdm_py_models

This repo contains SDM.py model code for running on the cloud. Each different analysis is contained in a separate directory:

- `Occurrence/`: logistic regression per species (occurrence probability), projected over raster covariates
- `Call_density/`: call density per species and point from classifier scores and review labels
- `Integrated/`: eBird + acoustics Royle-Nichols model in Stan. There are multiple ways to do this and I've supplied code for two that we plan to do.
  - `Integrated/Two_stage/`: regional eBird encounter rate as a covariate for a local acoustic model
  - `Integrated/Joint/`: eBird checklists and acoustics fitted together (needs the eBird checklists on the machine)
- `BFI/`: Bird-Friendliness Index per site and area, from call density, conservation scores and functional groups
- `EXAMPLE/`: an example analysis that fits nothing and writes blank outputs, but is intended to show what each directory is expected to contain. Copy it to start a new analysis.

Each of these is meant to be an implementation of one of the sections of the technical scope document.

- `Extras/`: These are analysis that are **not** in the technical scope but I implemented because I thought it was worthwhile to have them. This includes occupancy and beta-binomial models. `Extras/README.md` lists them and gives some specific details. You can ignore this directory if we do not end up implementing any of these models.
- 
## Try it on your machine

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and a C++ toolchain (Xcode Command Line Tools on macOS; `make` and `g++` on Linux). From the repository root:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
.venv/bin/python run.py all --example
```

- The third line installs CmdStan, which Occurrence and Integrated use to run their Stan models. It downloads and compiles CmdStan (a few minutes, once).
- The last line runs the whole pipeline on `Example_inputs/`: made-up data for 30 points and 3 species (`Avis prima`, `Avis secunda`, `Avis tertia`) in exactly the format real inputs must have (`API.md`). It takes about 5 minutes, plus about a minute the first time to compile each Stan model.
- Results go to `Example_results/<Analysis>/4_Expected_output/`, laid out as with real data. The maps are in the `GEOTIFF/` folders.
- `Example_inputs/make_example_inputs.py` documents how the data were simulated and rebuilds them (because I'm not putting the real data up here).

To run on real data, put the inputs in `Inputs/` (formats in `API.md`) and drop `--example`. `--inputs <folder>` and `--results <folder>` read and write elsewhere.

## Pipeline

All inputs go in one shared folder, `Inputs/`. Each analysis reads from it. Some analyses also read another analysis's output - for example to calculate the BFI weighted by call density, you have to have run call density first.

```
Inputs/ ──┬──► Call_density ──┬──► BFI
          │                   ├──► Integrated/Two_stage   (also reads Inputs/)
          │                   └──► Integrated/Joint       (also reads Inputs/)
          └──► Occurrence
```

| Order | Folder | Scope section | Reads from `Inputs/` | Needs output of | Main outputs (in the folder's `4_Expected_output/`) |
|---|---|---|---|---|---|
| 1 | `Call_density/` | 3.2 Call density | Chorus export, unlabelled scores | | `CSV/call_density_by_point.csv` |
| 2 | `Occurrence/` | 3.1 Modelled species occurrence (its map also serves 3.3) | Chorus export, covariate rasters | | `Logistic/CSV/site_predictions.csv`, `Logistic/GEOTIFF/<species_slug>_p.tif`, `Logistic/GEOTIFF/species_richness.tif` |
| 3 | `BFI/` | 3.5 Bird-Friendliness Index | `species.csv`, `areas.csv` (optional) | `Call_density/` | `CSV/bfi_by_site.csv`, `CSV/bfi_by_area.csv` |
| 4 | `Integrated/Two_stage/` | 3.3 Predicted occurrence maps | Chorus export, encounter-rate rasters, covariate rasters | `Call_density/` | `CSV/site_predictions.csv`, `GEOTIFF/<species_slug>_psi.tif` |
| 5 | `Integrated/Joint/` | 3.3 Predicted occurrence maps | Chorus export, eBird checklists, covariate rasters | `Call_density/` | `CSV/site_predictions.csv`, `GEOTIFF/<species_slug>_joint_psi.tif` |

`run.py all` runs these five in this order. `EXAMPLE/` and `Extras/` are not part of the pipeline.

## Inputs/

All of the input files should be in this directory. Only the covariate rasters are stored in git, other data (such as the ebird derived data which I think we don't have the rights to re-share) shouldn't be shared as part of a public repo and so I haven't included them here. 

| Path in `Inputs/` | Content | Used by |
|---|---|---|
| `1_Input_from_chorus/Chorus_detection_history.csv` | standard Chorus export (`API.md`) | Call_density, Occurrence, Integrated/Two_stage, Integrated/Joint, Extras/Occurrence_models |
| `1_Input_from_chorus/Unlabelled_scores/*.csv` | classifier score of every window; **not exported by Chorus yet** (assumed format in `API.md`) | Call_density |
| `2_Other_inputs/Raster_covariates/*.tif` | environmental covariates, **tracked in git** (`API.md`) | Occurrence, Integrated/Joint, Integrated/Two_stage (optional), Extras/Occurrence_models |
| `2_Other_inputs/species.csv` | conservation score and functional group per species (`BFI/README.md`) | BFI |
| `2_Other_inputs/areas.csv` | optional: point to area | BFI |
| `2_Other_inputs/Encounter_rate/<species_slug>_encounter_rate.tif` | regional eBird encounter rate, produced outside this repository (`Integrated/Two_stage/README.md`) | Integrated/Two_stage |
| `2_Other_inputs/eBird/checklists.parquet`, `observations.parquet` | eBird checklists, already on the machine (`Integrated/Joint/README.md`) | Integrated/Joint |

## Directory structure and running

Each analysis folder contains one main script, `01_SDM.py` and a README. The script creates its output folders when it runs, but they follow the below general pattern:

```
Inputs/                      shared inputs (see above)
<Analysis>/
  01_SDM.py                  the analysis script (the only one run.py looks for)
  README.md
  3_Intermediate_outputs/    written by the script, if it produces intermediate files
  4_Expected_output/         written by the script: the results
```

`EXAMPLE/` is a complete example with made-up inputs in its own `1_Input_from_chorus/` and `2_Other_inputs/` (laid out like `Inputs/`) and example outputs. Copy it to start a new analysis.

Run analyses from the repository root with the runner, which finds every `01_SDM.py`:

```bash
.venv/bin/python run.py --list                     # analysis folders and the pipeline order
.venv/bin/python run.py all                        # the whole pipeline, in order; stops at the first failure
.venv/bin/python run.py all --keep-going           # carry on after a failure, list failures at the end
.venv/bin/python run.py all --example              # made-up Example_inputs/ -> Example_results/
.venv/bin/python run.py all --inputs D:/data --results D:/out   # other input and results folders
.venv/bin/python run.py Occurrence
.venv/bin/python run.py Integrated/Joint -- --species "Ortalis columbiana"   # after -- : passed to the script
```

## Input and output formats

`API.md` is meant to be a guideline document for explaining the columns and rules for all the inputs (the standard Chorus export, the assumed unlabelled-scores format, the rasters, species and area tables, encounter-rate rasters and eBird checklists) and every output (tables, GeoTIFFs, file names). The scripts check their inputs against it - but we can of course change things if needed. My intention was to provide something super clear.

Current issues:
- **Chorus does not export the unlabelled scores** that Call_density needs (the score of every window). `API.md` gives a suggested format. We can (as discussed) work with summaries of the unlabeled distribution too
- **The covariate rasters in `Inputs/` currently only cover Calima and San Carlos** (longitude -76.80 to -74.61, latitude 3.70 to 6.45). because those were the pilot sites we've been using `Inputs/2_Other_inputs/Raster_covariates/`.
