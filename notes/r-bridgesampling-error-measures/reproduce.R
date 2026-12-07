# error_measures() in the R package bridgesampling (1.2.1) understates the error of log p̂(y).
# Run with: Rscript notes/r-bridgesampling-error-measures/reproduce.R
#
# Normal model with known variance: yᵢ ~ N(μ, 1), μ ~ N(0, 1), n = 20, so log p(y) is known.
# bridge_sampler gets iid posterior draws; over replications we compare the actual sd of the
# estimate of log p(y) with the mean reported error from error_measures(), with the same
# computation without the extra var(f2) factor, and with mcse_logml.

.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({library(bridgesampling); library(coda); library(Brobdingnag)})

set.seed(1)
n <- 20
y <- rnorm(n, 0.5, 1)
v <- 1 / (1 + n); m <- v * sum(y)                       # posterior N(m, v)
logml_true <- sum(dnorm(y, 0, 1, log = TRUE)) + 0.5 * log(v) + m^2 / (2 * v)
log_posterior <- function(theta, data) sum(dnorm(y, theta[1], 1, log = TRUE)) +
    dnorm(theta[1], 0, 1, log = TRUE)

# error_measures.bridge with term2 = spectrum0(f2) / (N1 mean(f2)^2), i.e. without var(f2).
corrected_cv <- function(b) {
    e <- as.brob(exp(1)); ml <- e^b$logml
    p_p <- e^b$q11 / ml; p_g <- e^b$q21 / ml; g_p <- e^b$q12; g_g <- e^b$q22
    N1 <- length(p_p); N2 <- length(g_g); s1 <- N1 / (N1 + N2); s2 <- N2 / (N1 + N2)
    f1 <- as.numeric(p_g / (s1 * p_g + s2 * g_g))
    f2 <- as.numeric(g_p / (s1 * p_p + s2 * g_p))
    sqrt(var(f1) / (N2 * mean(f1)^2) + spectrum0.ar(f2)$spec / (N1 * mean(f2)^2))
}

replications <- 200
ndraws <- 4000
res <- t(replicate(replications, {
    draws <- matrix(rnorm(ndraws, m, sqrt(v)), ncol = 1, dimnames = list(NULL, "mu"))
    b <- bridge_sampler(draws, log_posterior = log_posterior, data = NULL,
                        lb = c(mu = -Inf), ub = c(mu = Inf), silent = TRUE)
    c(logml = b$logml, cv = error_measures(b)$cv, corrected = corrected_cv(b),
      mcse = b$mcse_logml)
}))

sdlogml <- sd(res[, "logml"])
cat(sprintf("bias of log p̂(y):               %9.2e\n", mean(res[, "logml"]) - logml_true))
cat(sprintf("actual sd of log p̂(y):          %9.5f\n", sdlogml))
cat(sprintf("error_measures()$cv / sd:        %9.2f\n", mean(res[, "cv"]) / sdlogml))
cat(sprintf("without the var(f2) factor / sd: %9.2f\n", mean(res[, "corrected"]) / sdlogml))
cat(sprintf("mcse_logml / sd:                 %9.2f\n", mean(res[, "mcse"]) / sdlogml))
