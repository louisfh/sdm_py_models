// Integrated Royle-Nichols model: eBird checklists + acoustic call density.
// One species, one season, no dynamics. See README.md for the scope.
//
// Process (shared):  N ~ Poisson(lambda),  log(lambda) = beta0 + x' beta
//
// eBird (one row per complete checklist, no repeat visits):
//   each individual is detected with probability r_j, logit(r_j) = alpha0 + w_j' alpha
//   P(y_j = 1) = 1 - E[(1 - r_j)^N] = 1 - exp(-lambda_j * r_j)      (Poisson pgf)
//
// Acoustics (one row per ARU site):
//   theta(n) = 1 - (1 - eps) * (1 - r_ac)^n   P(a clip contains the species | N = n)
//   k_s ~ BetaBinomial(K_s, theta(N_s) * phi, (1 - theta(N_s)) * phi)
//   N_s is summed out over 0..N_max.
//
// r_ac (P(one individual calls in a given clip)) is fixed, not estimated: it sets
// the scale of lambda. Results are an abundance index, not absolute abundance.
// eps is the call density expected at a site with no individuals (calibration floor).
//
// use_ebird / use_acoustic switch each data stream off, so the same file fits the
// joint model and the two single-stream comparison models. With use_acoustic = 0,
// beta0 is fixed at 0 (only lambda * r is identified from eBird alone).

functions {
  // log P(N = n, k) for n = 0..N_max at one ARU site
  vector site_logp(int k, int K, real log_lambda, vector theta, real phi) {
    int M = rows(theta);
    vector[M] lp;
    for (m in 1:M) {
      lp[m] = poisson_log_lpmf(m - 1 | log_lambda)
              + beta_binomial_lpmf(k | K, theta[m] * phi, (1 - theta[m]) * phi);
    }
    return lp;
  }
}

data {
  int<lower=0> P;                          // habitat covariates (standardised, no intercept)
  int<lower=0, upper=1> use_ebird;
  int<lower=0, upper=1> use_acoustic;

  // eBird: one row per complete checklist
  int<lower=0> J;
  matrix[J, P] X_eb;                       // habitat covariates at the checklist location
  int<lower=0> Q;                          // effort covariates (standardised, no intercept)
  matrix[J, Q] W_eb;                       // e.g. log duration, log distance, observers, time of day
  array[J] int<lower=0, upper=1> y_eb;     // 1 = species reported

  // Acoustics: one row per ARU site
  int<lower=0> S;
  matrix[S, P] X_ac;
  array[S] int<lower=1> K;                 // clips analysed at the site
  array[S] int<lower=0> k;                 // clips with the species: round(call density * K)
  real<lower=0, upper=1> r_ac;             // fixed per-individual clip rate
  real<lower=0, upper=1> eps;              // fixed call density at N = 0, must be > 0
  int<lower=1> N_max;                      // upper bound of the sum over N
}

transformed data {
  vector[N_max + 1] theta;
  int J1 = sum(y_eb);
  array[J1] int pos;
  array[J - J1] int neg;

  if (eps <= 0) reject("eps must be > 0");
  for (s in 1:S) {
    if (k[s] > K[s]) reject("k[", s, "] > K[", s, "]");
  }
  for (n in 0:N_max) {
    theta[n + 1] = 1 - (1 - eps) * (1 - r_ac) ^ n;
  }
  {
    int a = 1;
    int b = 1;
    for (j in 1:J) {
      if (y_eb[j] == 1) {
        pos[a] = j;
        a += 1;
      } else {
        neg[b] = j;
        b += 1;
      }
    }
  }
}

parameters {
  vector[P] beta;                          // habitat effects on log abundance (shared)
  vector[use_acoustic] beta0_free;         // abundance intercept, identified through r_ac
  vector[use_ebird] alpha0;                // eBird per-individual detection intercept (logit)
  vector[use_ebird * Q] alpha;             // eBird effort effects
  // between-site overdispersion of call density; the upper bound only keeps warmup
  // finite (at 1e5 the beta-binomial is effectively binomial)
  vector<lower=0, upper=1e5>[use_acoustic] phi;
}

transformed parameters {
  real beta0 = 0;
  if (use_acoustic) beta0 = beta0_free[1];
}

model {
  beta ~ normal(0, 1);
  beta0_free ~ normal(0, 2);
  alpha0 ~ normal(0, 1.5);
  alpha ~ normal(0, 1);
  phi ~ lognormal(log(50), 1);

  if (use_ebird) {
    vector[J] mu = exp(beta0 + X_eb * beta) .* inv_logit(alpha0[1] + W_eb * alpha);
    target += sum(log1m_exp(-mu[pos])) - sum(mu[neg]);
  }
  if (use_acoustic) {
    vector[S] log_lambda = beta0 + X_ac * beta;
    for (s in 1:S) {
      target += log_sum_exp(site_logp(k[s], K[s], log_lambda[s], theta, phi[1]));
    }
  }
}

generated quantities {
  // Process-level (modelled) values at the ARU sites
  vector[S] lambda_ac = exp(beta0 + X_ac * beta);
  vector[S] psi_ac = 1 - exp(-lambda_ac);
  // Realised values at the ARU sites, conditional on the acoustic data there
  array[S] int N_real;
  vector[S] psi_real;
  for (s in 1:S) {
    if (use_acoustic) {
      vector[N_max + 1] post = softmax(site_logp(k[s], K[s], log(lambda_ac[s]), theta, phi[1]));
      N_real[s] = categorical_rng(post) - 1;
      psi_real[s] = 1 - post[1];
    } else {
      N_real[s] = poisson_rng(lambda_ac[s]);
      psi_real[s] = psi_ac[s];
    }
  }
}
