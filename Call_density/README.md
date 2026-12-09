# Call_density

Call density per species and point from classifier scores and review labels.

Scores are converted to the logit scale before fitting.

1. Bayesian Platt scaling fitted to the reviewed clips at each point, with a separate slope and intercept fitted per species and point: logit(p) = a + b * score; a, b ~ Normal(0, 2.5); confirmed = 1, rejected = 0
2. Calibrate every unreviewed window at the point with the posterior of that point's (a, b). Points without labelled windows are not calibrated.
3. Call density at a point = (sum of labels + sum of calibrated probabilities) / number of windows, per posterior draw

Run from the repository root: `.venv/bin/python run.py Call_density` (or `.venv/bin/python Call_density/01_SDM.py`)

The exact input and output formats are in `API.md` at the top level.

## Inputs (in the shared `Inputs/` folder)
- `Inputs/1_Input_from_chorus/Chorus_detection_history.csv`: the standard Chorus export (see the top-level README). Its reviewed windows (`confirmed` = 1, `rejected` = 0) are used to fit the calibration; `uncertain` and `unreviewed` windows are calibrated from their score like any other window. `score` is read on the scale set by `CHORUS_SCORE_SCALE` in `01_SDM.py`: `"confidence"` (0 to 1, converted to logit; the Chorus export) or `"logit"`.
- `Inputs/1_Input_from_chorus/Unlabelled_scores/*.csv`: classifier scores for every window, in the same columns as the Chorus export and on the same score scale. **Chorus does not export these yet.** Here I've assumed a format, but we can make it work with e.g. a summary of score distribution as discussed rather than the full unlabeled scores. See "Unlabelled scores" in `API.md`.

Scores are rounded to 0.01 (logit units) when summing calibrated probabilities.

## Outputs (`4_Expected_output/`)
- `CSV/call_density_by_point.csv`: expected calls and call density per species and point (mean, sd, 95% interval), with the point's coordinates
- `CSV/calibration_curves.csv`: P(call | score) per species and point, for logit scores -10 to 10 in steps of 0.1
- `CSV/platt_parameters.csv`, `CSV/platt_status.csv`: posterior summaries and diagnostics per species and point
- `NETCDF/`: posterior draws, one file per species with a `point` dimension
