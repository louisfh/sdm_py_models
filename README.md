# sdm_py_models

This repo contains SDM.py model code for running on chorus. Each different analysis is contained in a separate directory:

- `Occurrence/`: logistic regression per species (occurrence probability), projected over raster covariates
- `Call_density/`: call density per species and point from classifier scores and review labels
- `Integrated/`: eBird + acoustics Royle-Nichols model in Stan, shared by two analyses:
  - `Integrated/Two_stage/`: regional eBird encounter rate as a covariate for a local acoustic model
  - `Integrated/Joint/`: eBird checklists and acoustics fitted together (needs the eBird checklists on the machine)
- `BFI/`: Bird-Friendliness Index per site and area, from call density, conservation scores and functional groups
- `Template/`: an example analysis that fits nothing and writes blank outputs, showing what each directory contains. Copy it to start a new analysis.

Everything above implements a section of the technical scope document (*Data flow: Chorus → Kitzes Lab analysis pipelines → Canopy*).

- `Extras/`: These are analysis that are **not** in the technical scope but I implemented because I thought it was worthwhile to have them. This includes occupancy and beta-binomial models. `Extras/README.md` lists them and gives some specific details. You can ignore this directory if we do not end up implementing any of these models.
- 
## Directory structure

Each analysis directory has the same layout. Data folders are not tracked in git, except `Occurrence/2_Other_inputs/Raster_covariates` and the example files in `Template/`.

Each analysis directory has exactly one main script, `01_SDM.py` (whatever the analysis is). Run it from the repository root with the runner, which finds every `01_SDM.py`:

```bash
.venv/bin/python run.py --list                     # analysis folders
.venv/bin/python run.py Occurrence
.venv/bin/python run.py Call_density BFI           # in order; stops at the first failure
.venv/bin/python run.py Integrated/Joint -- --species "Ortalis columbiana"   # after -- : passed to the script
```

A unique last folder name also works (`run.py Joint`). Running a script directly (`.venv/bin/python Occurrence/01_SDM.py`) does the same.

```
<Analysis>/
  01_SDM.py                 the analysis script (the only one run.py looks for)
  README.md
  1_Input_from_chorus/      files exported from Chorus
  2_Other_inputs/           other inputs (e.g. Raster_covariates/*.tif for Occurrence)
  3_Intermediate_outputs/   written by the script
  4_Expected_output/        written by the script
```

## 1_Input_from_chorus

Two kinds of input come from Chorus. **Only the first is exported by Chorus today.**

### `Chorus_detection_history.csv`: standard Chorus export

One row per classifier detection window, reviewed or not, in the standard Chorus export format:

```csv
scientific_name,common_name,model_class,location_name,latitude,longitude,filename,recording_datetime,detection_start_seconds,detection_end_seconds,detection_method,model_name,model_version,score,review_status,reviewer,license
Galbula ruficauda,Rufous-tailed Jacamar,Galbula ruficauda,Point_1,9.93399,-75.11408,2MM19459_20251002_083000.flac,2025-10-02T08:30:00,10,15,classifier,perch,2.0,0.20009843674186814,unreviewed,,
Leptotila verreauxi,White-tipped Dove,Leptotila verreauxi,Point_2,9.9339,-75.13302,2MM20513_20251002_075000.flac,2025-10-02T07:50:00,15,20,classifier,perch,2.0,0.1123861078592384,confirmed,Reviewer Name,
```

| Column | Content |
|---|---|
| `scientific_name` | species |
| `common_name` | species common name |
| `model_class` | classifier class |
| `location_name` | point name as set in Chorus (e.g. `Point_1`) |
| `latitude`, `longitude` | point coordinates (WGS84) |
| `filename` | recording file name |
| `recording_datetime` | recording start, `YYYY-MM-DDTHH:MM:SS` |
| `detection_start_seconds`, `detection_end_seconds` | window within the recording (5 s windows in the current export) |
| `detection_method` | e.g. `classifier` |
| `model_name`, `model_version` | classifier name and version (e.g. `perch`, `2.0`) |
| `score` | classifier score, 0 to 1 |
| `review_status` | `confirmed`, `rejected`, `uncertain` or `unreviewed` (empty is also read as unreviewed) |
| `reviewer` | reviewer name; empty if unreviewed |
| `license` | licence; may be empty |

Columns each analysis reads (others are ignored):

| Analysis | Columns |
|---|---|
| `Occurrence/`, `Extras/Occurrence_models/` | `scientific_name`, `location_name`, `latitude`, `longitude`, `recording_datetime`, `filename`, `detection_start_seconds`, `detection_end_seconds`, `review_status` |
| `Call_density/` | `scientific_name`, `location_name`, `filename`, `detection_start_seconds`, `score`, `review_status` |
| `Integrated/Two_stage/` | `location_name`, `latitude`, `longitude` |
| `Integrated/Joint/` | `location_name`, `latitude`, `longitude`, `recording_datetime` |
| `BFI/` | none (reads the Call_density output) |

**Known limitation:** `Occurrence/` and `Call_density/` still expect the pilot's point names, `<project>_<site>` with project `Calima` or `San_Carlos` (e.g. `Calima_14`). They do not yet accept other point names such as `Point_1`.

### `Unlabelled_scores/*.csv`: NOT exported by Chorus (assumed format)

Call density (technical scope, Section 3.2) needs the classifier score of **every** window, not only the windows in the Chorus export. **Chorus does not export these scores yet.** Until it does, `Call_density/` expects them in the format below. This format is an assumption made in this repository, not a Chorus format. It follows the score files from the Calima and San Carlos pilot.

Files go in `Call_density/1_Input_from_chorus/Unlabelled_scores/`:
- One CSV per species (any name ending in `.csv`, e.g. `<Species>_<project>.csv`)
- One row for every window of every recording, with no windows left out, including windows that also appear in `Chorus_detection_history.csv`. The number of windows at a point is the number of rows for that point.
- The same window grid as the Chorus export: a window is matched to `Chorus_detection_history.csv` on file name and start time, so `Start (s)` must equal `detection_start_seconds` exactly, and the window length must be the same (5 s in the current export)

| Column | Content |
|---|---|
| `Start (s)` | window start in the recording (seconds); matched to `detection_start_seconds` |
| `Scientific name` | species, one per file; matched to `scientific_name` |
| `Score` | classifier score **on the logit scale** (unlike the 0 to 1 `score` in the Chorus export) |
| `File` | recording path; the part after the last `/` or `\` is matched to `filename` |
| `site` | site number |
| `project` | `Calima` or `San Carlos`; the point is `<project>_<site>` and must match `location_name` |

Other columns are ignored.

If Chorus adds an export of all window scores, the easiest form for this repository would be the same columns as `Chorus_detection_history.csv`, with `review_status` = `unreviewed`. Only `read_scores()` in `Call_density/01_SDM.py` would need to change, and `site`/`project` would no longer be needed.

## 2_Other_inputs/Raster_covariates (Occurrence)

Covariates for the Occurrence models. Every `.tif` in this folder is used as one covariate.

- Single-band GeoTIFF, one per covariate
- File name without `.tif` = covariate name (must start with a letter; letters, digits, `.` and `_` only)
- Values are sampled at each point's `latitude`/`longitude` to fit the models
- The fitted models are projected over every raster cell that has a value in all covariates
- All rasters are aligned to the grid of the first file (alphabetical); nodata = -9999
- Current files: `bio01_ann_temp.tif`, `bio12_ann_precip.tif`, `ndvi_2020.tif`; EPSG:4326, 306 x 244 cells, 0.00898° resolution, extent -76.80 to -74.61 longitude, 3.70 to 6.45 latitude (covers Calima and San Carlos)

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run.py Occurrence
```
