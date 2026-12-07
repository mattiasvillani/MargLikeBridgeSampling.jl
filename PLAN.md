# MargLikeBridgeSampling.jl — plan

This plan starts from §9 of the plan of
[PartialMarginalLikelihood.jl](https://github.com/mattiasvillani/PartialMarginalLikelihood.jl)
(PML below), which needs a bridge sampling estimator of the log marginal likelihood for its
`Bridge` adapter (PML §7) and the paper's bridge sampling PML (Gustafsson and Villani, 2026,
§5).

---

## 1. Purpose and scope

Estimate `log p(y)` from posterior draws of any sampler by iterative optimal bridge sampling
(Meng and Wong, 1996, eq. 4.1), as in Gronau et al. (2017) and the R package `bridgesampling`,
with a numerical standard error that accounts for the autocorrelation of MCMC draws.

- The input is a matrix of draws and a log posterior function. There is no dependency on Turing or another
  probabilistic programming language.
- **The draws are on the unconstrained scale**, and the log posterior includes the log Jacobian of
  the transformation. There are no built-in bound transformations (probit, log), unlike
  sqwayer/BridgeSampling.jl and the R package.
- The core is short enough to review line by line: fit the proposal, run the iteration, compute
  the NSE.

**Why not [sqwayer/BridgeSampling.jl](https://github.com/sqwayer/BridgeSampling.jl)** (checked
2026-12-06, v0.2.1), see PML §9: it is unregistered and "[WIP]", hard-depends on Turing,
DynamicPPL, Bijectors and AbstractMCMC, interleaves the split (even and odd draws, which are far from
independent for autocorrelated MCMC draws), appears to omit the variance in its spectral density
at zero, and has no `rng` argument. It is used as a reference, together with the R package.

---

## 2. Method

Let `q(θ) = p(y | θ) p(θ)` be the unnormalized posterior and `g(θ)` a normalized proposal density. With
`N₁` posterior draws `θ̃ᵢ` and `N₂` proposal draws `θ̂ⱼ ~ g`, write

    l₁ᵢ = log q(θ̃ᵢ) − log g(θ̃ᵢ),   l₂ⱼ = log q(θ̂ⱼ) − log g(θ̂ⱼ),
    s₁ = N₁/(N₁ + N₂),            s₂ = N₂/(N₁ + N₂).

The iterative scheme (Gronau et al., 2017, eq. 7) updates `r ≈ p(y)` by

    r⁽ᵗ⁺¹⁾ = [ (1/N₂) ∑ⱼ exp(l₂ⱼ) / (s₁ exp(l₂ⱼ) + s₂ r⁽ᵗ⁾) ] / [ (1/N₁) ∑ᵢ 1 / (s₁ exp(l₁ᵢ) + s₂ r⁽ᵗ⁾) ].

For numerical stability, everything is computed on the scale `l − l*` with `l* = median(l₁)`, as in
the R package, and the sums are taken on the log scale (LogExpFunctions) instead of clamping. The iteration
stops when the relative change in `r` is below `tol` (the R package's default criterion), or after `maxiter`
iterations, with a warning.

**Split chain.** The proposal is fitted to the first half of the draws, and the bridge is
evaluated on the second half (`N₁ = ⌊ndraws/2⌋`), as in the R package and paper §5. Fitting and
evaluating on the same draws biases the estimate. `split = false` uses all draws for both, for
comparison.

**Proposal.** `NormalProposal()`: a multivariate normal with the mean and covariance of the
fitting draws. The proposal is a type, so that `StudentTProposal(ν)` and warp-III (Meng and
Schilling, 2002) can be added later. `N₂ = N₁` by default (`nproposal`).

**NSE.** The relative mean squared error of Frühwirth-Schnatter (2004), as in Gronau et al.
(2017, eq. 17):

    RE² = (1/N₂) Var_g(f₂)/E_g(f₂)² + (ρ_f₁(0)/N₁) Var_post(f₁)/E_post(f₁)²,

    f₁(θ) = g(θ) / (s₁ p̂(θ | y) + s₂ g(θ))  at the posterior draws,
    f₂(θ) = p̂(θ | y) / (s₁ p̂(θ | y) + s₂ g(θ))  at the proposal draws,

with `p̂(θ | y) = q(θ)/p̂(y)` and `ρ_f₁(0)` the normalized spectral density of `f₁` at frequency
zero (the integrated autocorrelation time, `1` for independent draws). By the delta method,
`nse(log p̂(y)) ≈ RE`. The spectral density is a Newey–West estimate, as in
MargLikeGibbsOutput (`longrunvariance(x, lags) / var(x)`). The R package uses
`coda::spectrum0.ar` instead, and the difference is measured in milestone 3.

---

## 3. Interface

```julia
bridgesampling([rng], draws::AbstractMatrix, logposterior;
               proposal = NormalProposal(), split = true, nproposal = nothing,
               tol = 1e-10, maxiter = 1_000, lags = 10) -> BridgeEstimate
```

- `draws`: `ndraws × d`, one draw per row, as in PML §7 (and as MCMCChains stores them).
- `logposterior(θ)`: the unnormalized log posterior with all normalizing constants, for a
  vector `θ` on the unconstrained scale. One argument: the data are closed over. PML's `Bridge`
  adapter wraps its `logposterior(θ, data)` as `θ -> logposterior(θ, data)`.
- `BridgeEstimate`: `logmarglik`, `nse`, `iterations`, `converged`, `proposal` (the fitted
  proposal distribution), and the log density ratios `l₁`, `l₂` for diagnostics and the
  comparison with the references. (PML §9 said `niter`; `iterations` matches PML's
  `LaplaceDetails`.)
- `show` prints the estimate and NSE in the style of MargLikeGibbsOutput's `ChibEstimate`.

**Dependencies:** Distributions (`MvNormal` now, `MvTDist` for `StudentTProposal` later),
LinearAlgebra, LogExpFunctions, Random, Statistics. Julia ≥ 1.10.

---

## 4. Tests

Conjugate models with exact marginal likelihoods (in `test/testhelpers.jl`):

- normal with known variance (Gaussian posterior: with the normal proposal fitted to many draws the
  estimate is nearly exact);
- normal with unknown mean and variance, `θ = (μ, log σ²)` with the log Jacobian;
- normal–inverse-gamma linear regression, `θ = (β, log σ²)`.

For each: the estimate is within a few NSEs of the exact value, with iid draws from the exact
posterior and with autocorrelated draws (a Gibbs sampler for the NIG models, or an AR(1)
Gaussian copula of exact draws). The reported NSE agrees with the sd over a few hundred independent
replications, for iid and autocorrelated draws, so that the spectral correction is tested.
Argument checks, the non-convergence warning and `show`.

---

## 5. Comparison with the reference implementations

A script in `notes/m3-compare-references/` with its own environment, run by hand and not in CI,
since BridgeSampling.jl is unregistered and depends on Turing. The R package is called through RCall.

1. **Identical inputs.** Our `l₁, l₂` go into BridgeSampling.jl's internal
   `iterative_algorithm(l₁, l₂, n₁, n₂)` and into R's `bridgesampling:::.run.iterative.scheme`
   (or the closest internal function). The log marginal likelihoods must agree to about 1e-8. The
   relative MSE is compared on the same inputs. The difference to BridgeSampling.jl should be
   exactly the spectral factor (PML §9), if the reading of its `spectrum0` is right. The R package
   (`coda::spectrum0.ar`) should match ours up to the choice of spectral estimator.
2. **Over replications.** Conjugate models (the three above, and the exponential–gamma and
   negative binomial–beta tests from BridgeSampling.jl) with many independent replications. For
   each package: the mean and sd of the estimates against the exact log marginal likelihood, and
   the reported NSE against the actual sd. Draws both iid and autocorrelated (thinned and
   unthinned MCMC).

The results are written up in `notes/m3-compare-references/README.md`. Any remaining
difference from the R package is explained or fixed before milestone 3 is merged.

---

## 6. Layout

```
MargLikeBridgeSampling/
├── Project.toml, PLAN.md, README.md, CHANGELOG.md, LICENSE, codecov.yml, .gitignore
├── src/
│   ├── MargLikeBridgeSampling.jl   # module, exports, includes
│   ├── proposals.jl                # NormalProposal, fitproposal
│   ├── bridge.jl                   # bridgesampling, BridgeEstimate, the iteration
│   └── nse.jl                      # relative MSE, longrunvariance
├── test/                           # runtests.jl, testhelpers.jl, one file per src file
├── docs/                           # make.jl, src/{index,method,api}.md
├── examples/                       # Literate scripts, one page each
└── notes/                          # comparison scripts, not in CI
```

Docs and examples follow MargLikeGibbsOutput: a `docs/Project.toml` with `[sources]` pointing to
the package, and each Literate script in `examples/` becomes a page. The docs deploy job is
commented out in CI until the repo is public; the docs are built locally with
`julia --project=docs docs/make.jl`.

---

## 7. Milestones

Each milestone after the first is one pull request, reviewed and merged by Mattias Villani, with
follow-up commits only. Docs and the changelog are updated in each milestone's last commit.

1. **Skeleton** (straight to `main`): Project.toml, module, CI (tests and coverage; docs job
   commented out), CompatHelper, TagBot, docs setup, README, CHANGELOG, LICENSE, this plan.
   The private GitHub repo `mattiasvillani/MargLikeBridgeSampling.jl`.
2. **Iterative bridge sampling with `NormalProposal`**: `bridgesampling` with `split = false`,
   `BridgeEstimate` without the NSE, the conjugate test models, accuracy tests with iid draws.
3. **Split chain and NSE**: `split = true` as the default, the relative MSE with the Newey–West
   spectral density, NSE tests over replications with iid and autocorrelated draws, and the
   comparison with BridgeSampling.jl and R's `bridgesampling` (§5).
4. **Docs**: a method page, Literate examples (NIG regression with a Gibbs sampler; a
   non-conjugate model, e.g. logistic regression with HMC draws from AdvancedHMC or Turing,
   checked against a long-run estimate), README example.

After milestone 4, PML milestone 7 (the `Bridge` adapter) uses this package through
`[sources]`, as for MargLikeGibbsOutput.

Later: `StudentTProposal(ν)`; warp-III; an extension on DynamicPPL that gets the linked draws and
log density from a Turing `Chains` and model; making the repo public and registering it.

---

## 8. References

- Frühwirth-Schnatter, S. (2004). Estimating marginal likelihoods for mixture and Markov
  switching models using bridge sampling techniques. *The Econometrics Journal*, 7, 143–167.
- Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S.,
  Forster, J. J., Wagenmakers, E.-J. and Steingroever, H. (2017). A tutorial on bridge
  sampling. *Journal of Mathematical Psychology*, 81, 80–97.
- Gronau, Q. F., Singmann, H. and Wagenmakers, E.-J. (2020). bridgesampling: An R package for
  estimating normalizing constants. *Journal of Statistical Software*, 92(10).
- Gustafsson, O. and Villani, M. (2026). Log predictive density score estimation in the presence
  of outliers. arXiv:2610.04748.
- Meng, X.-L. and Schilling, S. (2002). Warp bridge sampling. *Journal of Computational and
  Graphical Statistics*, 11, 552–586.
- Meng, X.-L. and Wong, W. H. (1996). Simulating ratios of normalizing constants via a simple
  identity: a theoretical exploration. *Statistica Sinica*, 6, 831–860.
