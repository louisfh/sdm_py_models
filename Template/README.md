# Template

An example analysis folder. `01_SDM.py` fits no model: it checks that its inputs exist and have the right columns, then writes blank outputs. Copy the folder to start a new analysis.

Run from the repository root: `.venv/bin/python run.py Template` (or `.venv/bin/python Template/01_SDM.py`)

Unlike the other analysis folders, the files here are tracked in git so the example is complete.

## Directories

| Directory | Contains | Example here |
|---|---|---|
| `1_Input_from_chorus/` | Files exported from Chorus, unchanged | `Chorus_detection_history.csv`: three made-up rows with the real Chorus columns (see the top-level README) |
| `2_Other_inputs/` | Inputs from anywhere else: covariate rasters, reference tables, lookup files | `Example_other_input.csv`: one made-up species reference row |
| `3_Intermediate_outputs/` | Files the script writes along the way, kept for checking | `Processed_detection_history.csv`: header only |
| `4_Expected_output/` | The results, one subfolder per format (`CSV/`, `JSON/`, `GEOTIFF/`, `NETCDF/`) | `CSV/results_by_site.csv` (header only), `JSON/run_summary.json` |

## Script outline

Every analysis script (`01_SDM.py`) follows the same steps:
1. Define input and output paths, relative to the script's own folder.
2. Check the inputs, and stop with a clear message if a file or column is missing.
3. Process the inputs and fit the model. This step is empty in the template.
4. Write the outputs.
