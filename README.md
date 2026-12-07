# MargLikeBridgeSampling.jl

[![Build Status](https://github.com/mattiasvillani/MargLikeBridgeSampling.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mattiasvillani/MargLikeBridgeSampling.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/mattiasvillani/MargLikeBridgeSampling.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/mattiasvillani/MargLikeBridgeSampling.jl)

## Description

Julia implementation of iterative bridge sampling (Meng and Wong, 1996) for estimating the log
marginal likelihood from posterior draws, as in

> Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S.,
> Forster, J. J., Wagenmakers, E.-J. and Steingroever, H. (2017). A tutorial on bridge sampling.
> *Journal of Mathematical Psychology*, 81, 80–97.

The draws can come from any MCMC sampler, for example Turing, and the package has no dependency
on a probabilistic programming language. You supply a matrix of posterior draws on the
unconstrained scale and the log posterior on the same scale, and get the estimated log marginal
likelihood with its numerical standard error. The package was written for
[PartialMarginalLikelihood.jl](https://github.com/mattiasvillani/PartialMarginalLikelihood.jl),
and is a companion to
[MargLikeGibbsOutput.jl](https://github.com/mattiasvillani/MargLikeGibbsOutput.jl).

The package is under development and the interface may change.

## Installation

The package is not yet registered. Type `]` in the Julia REPL, followed by
```
add https://github.com/mattiasvillani/MargLikeBridgeSampling.jl
```

## Authors and contributors

- Mattias Villani (author)
- Claude (Anthropic), contributor: wrote the code from scratch, following the design in
  [PLAN.md](PLAN.md)

The package is developed in milestones, each a pull request that Mattias Villani reviews and
merges.
