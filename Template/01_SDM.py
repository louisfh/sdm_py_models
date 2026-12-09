"""Template analysis: checks its inputs and writes blank outputs. Fits no model.

Copy this folder to start a new analysis. Inputs are shared by all analyses
and live in the repository's Inputs/ folder; each analysis writes its own outputs:
    Inputs/1_Input_from_chorus/   files exported from Chorus
    Inputs/2_Other_inputs/        other inputs (covariates, reference tables, ...)
    <Analysis>/3_Intermediate_outputs/   written by this script, for checking
    <Analysis>/4_Expected_output/        written by this script, the results
The template keeps made-up example inputs in its own 1_Input_from_chorus/ and
2_Other_inputs/ folders instead of reading Inputs/.

Run from the repository root:
    .venv/bin/python Template/01_SDM.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

# 1. Define input and output paths
PROJECT_DIR = Path(__file__).resolve().parent
INPUTS_DIR = PROJECT_DIR                            # a real analysis: PROJECT_DIR.parent / "Inputs"
CHORUS_FILE = INPUTS_DIR / "1_Input_from_chorus" / "Chorus_detection_history.csv"
OTHER_INPUT_FILE = INPUTS_DIR / "2_Other_inputs" / "Example_other_input.csv"
INTERMEDIATE_FILE = PROJECT_DIR / "3_Intermediate_outputs" / "Processed_detection_history.csv"
OUTPUT_DIR = PROJECT_DIR / "4_Expected_output"
RESULTS_FILE = OUTPUT_DIR / "CSV" / "results_by_site.csv"
SUMMARY_FILE = OUTPUT_DIR / "JSON" / "run_summary.json"

# Columns the script needs from each input, and the columns of each output
CHORUS_COLUMNS = ["scientific_name", "location_name", "latitude", "longitude", "review_status"]
OTHER_INPUT_COLUMNS = ["scientific_name"]
INTERMEDIATE_COLUMNS = ["site", "visit", "species", "detected"]
RESULT_COLUMNS = ["species", "site", "value_mean", "value_lower_95", "value_upper_95"]


def fail(message: str) -> None:
    sys.exit("Error: " + message)


def check_columns(path: Path, required: list[str]) -> None:
    """Stop if the file is missing or lacks a required column."""
    if not path.exists():
        fail(f"Required input file not found: {path}")
    with open(path, newline="") as handle:
        header = next(csv.reader(handle), [])
    missing = [column for column in required if column not in header]
    if missing:
        fail(f"{path.name} is missing columns: {', '.join(missing)}")


def write_header_only(path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        csv.writer(handle).writerow(columns)


def main() -> None:
    # 2. Check inputs
    check_columns(CHORUS_FILE, CHORUS_COLUMNS)
    check_columns(OTHER_INPUT_FILE, OTHER_INPUT_COLUMNS)

    # 3. Process inputs and fit the model: nothing here in the template

    # 4. Write outputs: blank, with the structure a real analysis would fill in
    write_header_only(INTERMEDIATE_FILE, INTERMEDIATE_COLUMNS)
    write_header_only(RESULTS_FILE, RESULT_COLUMNS)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.write_text(json.dumps({
        "analysis": PROJECT_DIR.name,
        "status": "template_no_model",
        "inputs": [str(path.relative_to(PROJECT_DIR)) for path in [CHORUS_FILE, OTHER_INPUT_FILE]],
        "outputs": [str(path.relative_to(PROJECT_DIR)) for path in [INTERMEDIATE_FILE, RESULTS_FILE]],
    }, indent=2) + "\n")
    print("Outputs written to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
