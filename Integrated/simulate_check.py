"""Simulate data from integrated_rn.stan and check that the three fits recover it.

Fits the joint model, eBird only and acoustics only, and prints beta for each.
Needs cmdstanpy and an installed CmdStan:
    uv pip install --python .venv/bin/python cmdstanpy
    .venv/bin/python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
Run from the repository root:
    .venv/bin/python Integrated/simulate_check.py
"""

from pathlib import Path

import numpy as np
from cmdstanpy import CmdStanModel

rng = np.random.default_rng(1)

# True values
P, Q = 2, 1
BETA0, BETA = 1.0, np.array([0.6, -0.4])
ALPHA0, ALPHA = -1.5, np.array([0.5])
R_AC, EPS, PHI = 0.01, 0.001, 50.0
J, S = 3000, 40


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


# eBird: one N per checklist, each individual detected with probability r
X_eb = rng.normal(size=(J, P))
W_eb = rng.normal(size=(J, Q))
N_eb = rng.poisson(np.exp(BETA0 + X_eb @ BETA))
r = expit(ALPHA0 + W_eb @ ALPHA)
y_eb = (rng.random(J) < 1 - (1 - r) ** N_eb).astype(int)

# Acoustics: clips with the species at each ARU site
X_ac = rng.normal(size=(S, P))
K = rng.integers(2000, 4000, S)
N_ac = rng.poisson(np.exp(BETA0 + X_ac @ BETA))
theta = 1 - (1 - EPS) * (1 - R_AC) ** N_ac
k = rng.binomial(K, rng.beta(theta * PHI, (1 - theta) * PHI))

# N_max from the data only, as it would be set for real data
N_max = int(np.ceil(2 * (k / K).max() / R_AC)) + 20

data = dict(P=P, J=J, X_eb=X_eb, Q=Q, W_eb=W_eb, y_eb=y_eb,
            S=S, X_ac=X_ac, K=K, k=k, r_ac=R_AC, eps=EPS, N_max=N_max)
model = CmdStanModel(stan_file=Path(__file__).with_name("integrated_rn.stan"))

print(f"true beta0 = {BETA0}, beta = {BETA}, phi = {PHI}; eBird detection rate {y_eb.mean():.2f}")
for label, use_ebird, use_acoustic in [("joint", 1, 1), ("eBird only", 1, 0), ("acoustics only", 0, 1)]:
    fit = model.sample(data={**data, "use_ebird": use_ebird, "use_acoustic": use_acoustic},
                       seed=2026, chains=4, show_progress=False)
    summary = fit.summary()
    rows = ["beta0", "beta[1]", "beta[2]"] + (["phi[1]"] if use_acoustic else [])
    print(f"\n{label}: divergences {fit.divergences.sum()}")
    print(summary.loc[rows, ["Mean", "5%", "95%", "R_hat"]].round(3))
    if use_acoustic:
        n_real = fit.stan_variable("N_real").mean(axis=0)
        print(f"realised N vs true N at ARU sites: corr {np.corrcoef(n_real, N_ac)[0, 1]:.2f}")
