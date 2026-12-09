# Extras

Analyses that are **not in the technical scope document** (*Data flow: Chorus → Kitzes Lab analysis pipelines → Canopy*). Everything outside `Extras/` implements something the scope document asks for. Anything else goes here, even if it works.

Code in `Extras/` is not packaged for Canopy and has no Canopy integration. It is kept for research, comparison, or as a starting point if the scope grows. Folders here use the same layout as the rest of the repository (one `01_SDM.py` and a README; data folders are created as needed), so `run.py` finds and runs them:

```bash
.venv/bin/python run.py Extras/Occurrence_models
```

| Folder | What it is | Why it is an extra |
|---|---|---|
| `Occurrence_models/` | Occupancy model (constant detection, latent occupancy marginalised out) and beta-binomial regression on the number of visits with a detection, per species, projected over the covariate rasters | Section 3.1 of the scope specifies a logistic regression ("initially a logistic regression"), which is in `Occurrence/`. These are the other two models that used to run alongside it. |

## Rules for this folder

- Put a new analysis here unless it implements a section of the scope document. If the scope document changes to include it, move it out of `Extras/` and update this table.
- Extras read the shared `Inputs/` folder like every other analysis, and may read an in-scope analysis's outputs. The reverse is not allowed: nothing outside `Extras/` may depend on anything in it.
- Each extra keeps its own README, inputs and outputs, as elsewhere.
