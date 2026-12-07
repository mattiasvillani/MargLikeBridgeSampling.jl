# Comparison with R's bridgesampling and sqwayer/BridgeSampling.jl

Milestone 3, PLAN §5. `compare.jl` compares MargLikeBridgeSampling with the R package
bridgesampling 1.2.1 (through RCall) and sqwayer/BridgeSampling.jl v0.2.1 (commit `83f734d`).
Run by hand, not in CI:

```
R_HOME=$(R RHOME) julia --project=notes/m3-compare-references notes/m3-compare-references/compare.jl [--quick]
```

R needs bridgesampling and coda. BridgeSampling.jl cannot be installed: its compat bounds
(Turing 0.39–0.41 or 0.45, DynamicPPL 0.42) have no solution. The script therefore includes its
`iterative_algorithm.jl`, `error_estimate.jl` and `proposal.jl` from GitHub at the pinned commit.
The full run (200 replications) takes about 30 minutes, `--quick` (20) about 3.

Five conjugate models with exact log marginal likelihoods: normal with known variance, normal
with unknown mean and variance (NIG), NIG regression with three coefficients, and the
exponential–gamma and negative binomial–beta models from BridgeSampling.jl's tests. Each has
10 000 draws, either iid from the exact posterior, or from random walk Metropolis (RWM) started
at an exact draw. RWM is either well tuned (scale 2.38/√d, ESS ≈ 7–25% of the draws) or slow
(scale 0.3, ESS ≈ 2%).

## Findings

1. **The iteration agrees.** From the same log density ratios `l₁`, `l₂`, our log p̂(y)
   agrees with R's `.run.iterative.scheme` and with BridgeSampling.jl's `iterative_algorithm` to
   about 1e-11 or better, with either choice of weights. Our effective sample size agrees with
   `coda::effectiveSize` to 1e-13, and our AR spectral density agrees with `coda::spectrum0.ar`
   to 12 digits.

2. **R's ESS weights are worth having, so they are now our default.** R's `bridge_sampler`
   weights the posterior draws by their effective sample size, `s₁ = ESS/(ESS + N₂)`
   (`use_neff = TRUE`), not by `N₁` as in Gronau et al. (2017). For slowly mixing chains this
   reduces the sd of log p̂(y) by a factor of 2.5–3.4, and for well tuned RWM by 1.1–1.8. For
   iid draws, where ESS ≈ N₁, it makes no difference. PLAN §2 is updated.

3. **Our NSE is accurate, and equals R's `mcse_logml`.** The mean reported NSE divided by the
   actual sd is 0.83–1.02 over all 15 settings. On the same inputs, our NSE equals R's
   `mcse_logml` (from the iterative scheme) to all printed digits. R's `deni` is proportional to
   `f₂`, and `var(deni) n/ESS(deni)` is its AR spectral density, so the two are the same
   Frühwirth-Schnatter approximation. R takes `√log(1 + RE²)` instead of `√RE²` and divides
   both terms by `N₂`, which differs only when `N₁ ≠ N₂`.

4. **R's `error_measures` understates the error, by a factor of 0.46–0.74.** It multiplies
   `coda::spectrum0.ar(f₂)$spec`, which is already the long-run variance `2πS_f₂(0)`, by
   `var(f₂)` once more. The normalized spectral density that the formula needs is
   `2πS_f₂(0)/var(f₂)`. Since `var(f₂) < 1` for a reasonable proposal, the posterior term is
   too small, even for iid draws (0.59–0.74). This is the "approximate percentage error" that
   `error_measures()` and `summary()` print. It is not a difference to fix on our side. See
   [`../r-bridgesampling-error-measures`](../r-bridgesampling-error-measures) for a note on the
   bug with an R-only reproduction.

5. **BridgeSampling.jl's interleaved split is biased for autocorrelated draws.** It fits the
   proposal to the even draws and evaluates the bridge at the odd draws. With autocorrelated
   draws the two sets are nearly the same, so the estimate has the downward bias of fitting and
   evaluating on the same draws: −0.004 to −0.030 for slow RWM, which is 0.8–2.4 sds, and up to
   −0.007 (1.5 sds) for well tuned RWM in the NIG regression. For iid draws there is no bias.

6. **BridgeSampling.jl's error estimate is inflated for autocorrelated draws.** Its `spectrum0`
   returns `1/(1 − Σb)²`, leaving out the innovation variance (the `σ²` line is commented out).
   That is the normalized spectral density multiplied by `γ₀/σ²`, which is at least one. The
   NSE/sd ratio is 1.19–1.53 for slow RWM, and about one for iid draws, where `γ₀ ≈ σ²`. This
   confirms the reading in PML §9.

7. **Newey–West with 10 lags.** In section 1 ("ours NW") it is close to the AR estimate,
   because with ESS weights the posterior term, the only one with a spectral density, is small.
   With `ess = false` the posterior term dominates for autocorrelated draws, and 10 lags
   understate the NSE by a factor of 0.35–0.45 for slow RWM (measured during development, PLAN
   §2). That is why the AR estimate is our default.

One remaining difference from R: R fits the proposal to the first `round(ndraws/2)` draws, and
we fit to the first `⌊ndraws/2⌋`. These differ by one draw when `ndraws/2` is a half-integer
that R rounds up. It has no practical effect and is left as is.

## Results

```
1. Identical inputs (one data set and one run per model and sampler, 10000 draws)

model              draws       ESS rel    ours−R    N₁: −R N₁: −BSjl  ESS/N₁ |     ours  ours NW     R FS   R mcse     BSjl
normal             iid        -1.2e-15   0.0e+00   0.0e+00  -1.4e-14    1.00 |  0.00012  0.00012  0.00009  0.00012  0.00012
normal             RWM        -8.9e-16  -1.4e-14   0.0e+00   9.9e-14    0.21 |  0.00028  0.00027  0.00015  0.00028  0.00051
normal             slow RWM   -4.4e-14  -1.4e-14  -1.6e-13   5.7e-12    0.02 |  0.00281  0.00277  0.00143  0.00281  0.02924
NIG                iid        -1.4e-15   0.0e+00   0.0e+00   2.8e-13    1.00 |  0.00181  0.00179  0.00128  0.00181  0.00181
NIG                RWM        -1.8e-15  -1.4e-14   1.4e-14   2.0e-13    0.13 |  0.00286  0.00272  0.00136  0.00286  0.00595
NIG                slow RWM    2.9e-15   1.4e-14  -7.1e-14  -1.0e-11    0.02 |  0.00335  0.00331  0.00176  0.00335  0.02578
NIG regression     iid        -2.3e-15   2.8e-14   2.8e-14   1.8e-12    1.00 |  0.00248  0.00246  0.00177  0.00248  0.00246
NIG regression     RWM        -4.6e-15   2.8e-14   6.0e-13   9.4e-13    0.07 |  0.00495  0.00491  0.00240  0.00495  0.01240
NIG regression     slow RWM    1.5e-14  -2.8e-14   9.9e-14   1.2e-12    0.02 |  0.00894  0.00891  0.00384  0.00894  0.03427
exponential–gamma  iid        -2.8e-15   3.6e-15   4.4e-15   3.6e-15    1.00 |  0.00121  0.00118  0.00086  0.00121  0.00118
exponential–gamma  RWM        -3.6e-15   2.1e-14  -5.3e-15   2.1e-14    0.25 |  0.00135  0.00134  0.00083  0.00135  0.00178
exponential–gamma  slow RWM   -1.8e-13  -3.6e-15   5.3e-15   8.0e-15    0.02 |  0.00212  0.00211  0.00135  0.00212  0.01259
NB–beta            iid         1.6e-15   1.1e-14   1.4e-14   3.6e-14    1.00 |  0.00045  0.00045  0.00030  0.00045  0.00045
NB–beta            RWM         2.2e-15   3.6e-14   3.6e-15   4.8e-13    0.25 |  0.00075  0.00073  0.00043  0.00075  0.00135
NB–beta            slow RWM    2.1e-14   7.1e-15   5.3e-14  -1.1e-12    0.02 |  0.00307  0.00306  0.00202  0.00307  0.01886

ESS rel: our effective sample size relative to coda's effectiveSize, minus one.
ours−R: difference in log p̂(y) from the same l₁, l₂ with ESS weights (the defaults).
N₁: −R, N₁: −BSjl: the same with weights s₁ = N₁/(N₁ + N₂), against R and BridgeSampling.jl.
NSE columns: ours (AR spectral density), ours with Newey–West (10 lags), R's error_measures,
R's mcse_logml from the iterative scheme (default use_ess = TRUE), BridgeSampling.jl's cv
(the last with N₁ weights, as BridgeSampling.jl has no ESS weights).

2. Over 200 replications (10000 draws): bias and sd of log p̂(y), and the mean
   reported NSE divided by the sd. Ours with ESS weights (default) and N₁ weights
   (ess = false); R with its defaults (ESS weights, first and second half); BSjl with its
   interleaved split.

model              draws     | ours bias       sd |   N₁ bias       sd |    R bias       sd | BSjl bias       sd |  ours    N₁  R FS R mcse  BSjl
normal             iid       |  -1.1e-05  0.00021 |  -1.6e-05  0.00019 |  -1.1e-05  0.00021 |   3.4e-06  0.00023 |  0.83  0.89  0.59   0.83  0.77
normal             RWM       |   3.4e-05  0.00057 |  -2.2e-05  0.00070 |   3.4e-05  0.00057 |  -4.6e-04  0.00052 |  0.91  0.96  0.50   0.91  0.74
normal             slow RWM  |  -1.7e-04  0.00172 |  -4.4e-04  0.00569 |  -1.7e-04  0.00172 |  -3.9e-03  0.00406 |  0.92  0.90  0.51   0.92  1.51
NIG                iid       |  -4.5e-05  0.00187 |   3.3e-07  0.00179 |  -4.5e-05  0.00187 |  -2.6e-04  0.00182 |  1.02  1.07  0.74   1.02  1.05
NIG                RWM       |  -2.8e-04  0.00306 |  -4.6e-04  0.00400 |  -2.8e-04  0.00306 |  -2.0e-03  0.00292 |  0.94  0.94  0.49   0.94  1.03
NIG                slow RWM  |  -2.7e-04  0.00476 |  -1.3e-03  0.01271 |  -2.7e-04  0.00476 |  -1.2e-02  0.00889 |  0.94  0.87  0.52   0.94  1.37
NIG regression     iid       |  -1.8e-04  0.00271 |  -2.4e-04  0.00241 |  -1.8e-04  0.00271 |  -1.9e-04  0.00248 |  0.90  1.01  0.65   0.90  0.98
NIG regression     RWM       |  -1.2e-04  0.00427 |  -2.6e-05  0.00775 |  -1.2e-04  0.00427 |  -7.3e-03  0.00479 |  1.02  0.88  0.53   1.02  1.15
NIG regression     slow RWM  |  -5.8e-04  0.00756 |  -5.1e-04  0.01949 |  -5.8e-04  0.00756 |  -3.0e-02  0.01255 |  0.96  0.92  0.62   0.96  1.44
exponential–gamma  iid       |  -3.0e-05  0.00125 |   7.7e-05  0.00122 |  -3.0e-05  0.00125 |   1.9e-05  0.00107 |  0.94  0.96  0.68   0.94  1.09
exponential–gamma  RWM       |   1.1e-04  0.00165 |  -4.5e-05  0.00189 |   1.1e-04  0.00165 |  -4.8e-04  0.00138 |  0.97  1.01  0.54   0.97  1.13
exponential–gamma  slow RWM  |   2.5e-04  0.00299 |  -1.1e-04  0.00740 |   2.5e-04  0.00299 |  -4.3e-03  0.00493 |  0.91  0.95  0.47   0.91  1.53
NB–beta            iid       |   7.8e-06  0.00037 |   1.4e-05  0.00038 |   7.8e-06  0.00037 |   2.7e-05  0.00041 |  1.02  1.01  0.71   1.02  0.93
NB–beta            RWM       |  -4.8e-05  0.00069 |   5.2e-05  0.00092 |  -4.8e-05  0.00069 |  -4.4e-04  0.00065 |  0.98  0.91  0.54   0.98  0.91
NB–beta            slow RWM  |  -3.2e-05  0.00223 |   3.3e-04  0.00754 |  -3.2e-05  0.00223 |  -4.4e-03  0.00531 |  0.83  0.77  0.46   0.83  1.19
```
