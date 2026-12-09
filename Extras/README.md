# Extras

Analyses that are **not in the technical scope document** (*Data flow: Chorus → Kitzes Lab analysis pipelines → Canopy*). Everything outside `Extras/` implements something the scope document asks for. Anything else goes here, even if it works.

Code in `Extras/` is not packaged for Canopy and has no Canopy integration. It is kept for research, comparison, or as a starting point if the scope grows. Folders here use the same layout as the rest of the repository (one `01_SDM.py` plus the four data folders), so `run.py` finds and runs them:

```bash
.venv/bin/python run.py Extras/Occurrence_models
```

| Folder | What it is | Why it is an extra |
|---|---|---|
| `Occurrence_models/` | Occupancy model (constant detection, latent occupancy marginalised out) and beta-binomial regression on the number of visits with a detection, per species, projected over the covariate rasters | Section 3.1 of the scope specifies a logistic regression ("initially a logistic regression"), which is in `Occurrence/`. These are the other two models that used to run alongside it. |
| `Point-level/` | Placeholder, no code yet | No point-level analysis in the scope |
| `Richness/` | Placeholder, no code yet | Not an analysis in the scope: Canopy already calculates species richness itself from the detections |

## Rules for this folder

- Put a new analysis here unless it implements a section of the scope document. If the scope document changes to include it, move it out of `Extras/` and update this table.
- An extra can read inputs from an in-scope folder: for example, `Occurrence_models/` uses the tracked covariate rasters in `Occurrence/2_Other_inputs/Raster_covariates`. The reverse is not allowed: nothing outside `Extras/` may depend on anything in it.
- Each extra keeps its own README, inputs and outputs, as elsewhere.
