// Logistic regression on naive occupancy (technical scope, Section 3.1).
//
// One row per surveyed site: y_i = 1 if the species was detected on any
// observed visit, else 0.
//   y_i ~ Bernoulli(p_i),  logit(p_i) = intercept + X_i * beta
// X holds standardised covariates. Every coefficient has a logistic(0, 1)
// prior, which is uniform on p when there are no covariates.
data {
  int<lower=1> N;                     // surveyed sites
  int<lower=0> P;                     // covariates
  matrix[N, P] X;                     // standardised covariates
  array[N] int<lower=0, upper=1> y;   // naive occupancy
}
parameters {
  real intercept;
  vector[P] beta;
}
model {
  intercept ~ logistic(0, 1);
  beta ~ logistic(0, 1);
  y ~ bernoulli_logit_glm(X, intercept, beta);
}
