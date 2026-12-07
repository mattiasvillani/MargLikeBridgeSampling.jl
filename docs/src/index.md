```@meta
CurrentModule = MargLikeBridgeSampling
```

# MargLikeBridgeSampling.jl

## Description

Estimation of the log marginal likelihood `log p(y)` from posterior draws by iterative bridge
sampling (Meng and Wong, 1996; Gronau et al., 2017). The draws can come from any MCMC sampler.
A proposal distribution is fitted to the draws, and the marginal likelihood is estimated from
the log posterior evaluated at the posterior draws and at draws from the proposal. The
numerical standard error accounts for the autocorrelation of the MCMC draws.

The package is under development and the interface may change.

## Installation

The package is not yet registered. Type `]` in the Julia REPL, followed by
```
add https://github.com/mattiasvillani/MargLikeBridgeSampling.jl
```

## Authors and contributors

- Mattias Villani (author)
- Claude (Anthropic), contributor: wrote the code from scratch, following the design in
  `PLAN.md`

The package is developed in milestones, each a pull request that Mattias Villani reviews and
merges.
