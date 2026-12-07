# Comparison of MargLikeBridgeSampling with the R package bridgesampling (1.2.1) and
# sqwayer/BridgeSampling.jl (v0.2.1), PLAN §5. Run by hand, not in CI:
#
#   R_HOME=$(R RHOME) julia --project=notes/m3-compare-references notes/m3-compare-references/compare.jl [--quick]
#
# R needs the packages bridgesampling and coda (in ~/R/library or another library path).
# BridgeSampling.jl cannot be installed (its compat bounds on Turing and DynamicPPL have no
# solution), so its iteration and error estimate are included from the source files at a pinned
# commit. Results go to notes/m3-compare-references/output/results.txt.

using MargLikeBridgeSampling
using Distributions, Downloads, LinearAlgebra, Printf, Random, RCall, SpecialFunctions, Statistics

include(joinpath(@__DIR__, "..", "..", "test", "testhelpers.jl"))

const QUICK = "--quick" in ARGS
const REPLICATIONS = QUICK ? 20 : 200
const NDRAWS = 10_000

# sqwayer/BridgeSampling.jl, src/iterative_algorithm.jl, src/error_estimate.jl and
# src/proposal.jl at a pinned commit (MIT license, Copyright (c) 2021 Sami Beaumont).
module Sqwayer
using Distributions, Downloads, LinearAlgebra, Statistics
using StatsBase: autocov
const COMMIT = "83f734d1714f2b16717cc1e175d6208363c2d29e"
for file in ("iterative_algorithm.jl", "error_estimate.jl", "proposal.jl")
    url = "https://raw.githubusercontent.com/sqwayer/BridgeSampling.jl/$COMMIT/src/$file"
    include(Downloads.download(url))
end
value(estimate) = estimate.logml
end
using .Sqwayer

R"""
.libPaths(c("~/R/library", .libPaths()))
library(bridgesampling)
library(coda)
"""
const R_ITERATIVE = R"bridgesampling:::.run.iterative.scheme"
const R_ERRORMEASURES = R"bridgesampling:::error_measures.bridge"

# Two more conjugate models, from the tests of BridgeSampling.jl.

# yᵢ ~ Exponential with rate λ, λ ~ Gamma(α, rate β), θ = [log λ].
function expgamma_model(y; α = 2.0, β = 1.0)
    n, s = length(y), sum(y)
    logposterior(θ) = (α + n) * θ[1] - (β + s) * exp(θ[1]) + α * log(β) - loggamma(α)
    logmarglik = α * log(β) - loggamma(α) + loggamma(α + n) - (α + n) * log(β + s)
    posteriordraws(rng, ndraws) = log.(rand(rng, Gamma(α + n, 1 / (β + s)), ndraws, 1))
    return (; logposterior, logmarglik, posteriordraws)
end

# yᵢ ~ NegativeBinomial(r, p), p ~ Beta(α, β), θ = [logit p].
function nbbeta_model(y; r = 5, α = 2.0, β = 3.0)
    n, s = length(y), sum(y)
    constant = sum(loggamma.(y .+ r) .- loggamma.(y .+ 1) .- loggamma(r))
    function logposterior(θ)
        logp, log1mp = -log1pexp(-θ[1]), -log1pexp(θ[1])
        return constant + (n * r + α) * logp + (s + β) * log1mp - logbeta(α, β)
    end
    logmarglik = constant + logbeta(α + n * r, β + s) - logbeta(α, β)
    posteriordraws(rng, ndraws) = logit.(rand(rng, Beta(α + n * r, β + s), ndraws, 1))
    return (; logposterior, logmarglik, posteriordraws)
end

log1pexp(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
logit(p) = log(p / (1 - p))

function models(rng)
    y = 1 .+ 2 .* randn(rng, 30)
    X = [ones(50) randn(rng, 50, 2)]
    yreg = X * [1.0, -0.5, 2.0] + 0.7 * randn(rng, 50)
    return ["normal" => normal_model(y),
            "NIG" => nig_model(y, ones(30, 1)),
            "NIG regression" => nig_model(yreg, X),
            "exponential–gamma" => expgamma_model(rand(rng, Exponential(1 / 2), 10)),
            "NB–beta" => nbbeta_model([4, 2, 0, 6, 1, 3, 2, 1, 0, 4])]
end

samplers = ["iid" => (rng, model) -> model.posteriordraws(rng, NDRAWS),
            "RWM" => (rng, model) -> mcmcdraws(rng, model, NDRAWS),
            "slow RWM" => (rng, model) -> mcmcdraws(rng, model, NDRAWS; scale = 0.3)]

# R's iterative scheme on our log density ratios. With neff = N₁ and use_ess = FALSE it is the
# scheme in Gronau et al. (2017); bridge_sampler's default uses neff = the median effective
# sample size of the bridge draws, and use_ess = TRUE.
function r_iterative(l₁, l₂; neff = length(l₁), use_ess = false)
    out = rcall(R_ITERATIVE; q11 = l₁, q12 = zero(l₁),
        q21 = l₂, q22 = zero(l₂), r0 = 0.5, tol = 1e-10, L = nothing, method = "normal",
        maxiter = 1000, silent = true, criterion = "r", neff, use_ess)
    return rcopy(out[:logml]), rcopy(out[:mcse_logml])
end

# R's error_measures (relative MSE of Frühwirth-Schnatter, 2004) on our log density ratios.
r_errormeasure(l₁, l₂, logml) = rcopy(rcall(R_ERRORMEASURES,
    RObject(Dict(:logml => logml, :q11 => l₁, :q12 => zero(l₁), :q21 => l₂, :q22 => zero(l₂),
        :method => "normal")))[:cv])

r_ess(draws) = rcopy(R"median(coda::effectiveSize(coda::mcmc($draws)))")

# BridgeSampling.jl's error estimate on the log density ratios.
sqwayer_cv(l₁, l₂, logml) = Sqwayer.error_estimate((; logml, p_posterior = l₁,
    g_posterior = zero(l₁), p_proposal = l₂, g_proposal = zero(l₂))).cv

# BridgeSampling.jl's pipeline: the proposal is fitted to the even draws and the bridge is
# evaluated at the odd draws.
function sqwayer_pipeline(rng, draws, logposterior)
    g = fitproposal(NormalProposal(), draws[2:2:end, :])
    bridge = draws[1:2:end, :]
    l₁ = [logposterior(θ) - logpdf(g, θ) for θ in eachrow(bridge)]
    l₂ = [logposterior(θ) - logpdf(g, θ) for θ in eachcol(rand(rng, g, size(bridge, 1)))]
    logml, _ = Sqwayer.iterative_algorithm(l₁, l₂, length(l₁), length(l₂); tol = 1e-10,
        maxiter = 1000)
    return logml, sqwayer_cv(l₁, l₂, logml)
end

output = IOBuffer()
report(args...) = (println(args...); println(output, args...))

# 1. Identical inputs: our l₁, l₂ into each implementation.
report("1. Identical inputs (one data set and one run per model and sampler, $NDRAWS draws)")
report()
report(@sprintf("%-18s %-9s %9s %9s %9s %9s %7s | %8s %8s %8s %8s %8s",
    "model", "draws", "ESS rel", "ours−R", "N₁: −R", "N₁: −BSjl", "ESS/N₁",
    "ours", "ours NW", "R FS", "R mcse", "BSjl"))
rng = Xoshiro(1)
for (name, model) in models(rng), (samplername, sampler) in samplers
    draws = sampler(rng, model)
    e = bridgesampling(rng, draws, model.logposterior)
    (; l₁, l₂) = e
    N₁, N₂ = length(l₁), length(l₂)
    bridgedraws = draws[NDRAWS÷2+1:end, :]
    ess, ess_r = MargLikeBridgeSampling.effectivesize(bridgedraws), r_ess(bridgedraws)
    logml_r, mcse_r = r_iterative(l₁, l₂; neff = ess_r, use_ess = true)
    logml_n, _, _ = MargLikeBridgeSampling.iterativescheme(l₁, l₂, N₁ / (N₁ + N₂);
        tol = 1e-10, maxiter = 1000)
    logml_rn, _ = r_iterative(l₁, l₂)
    logml_bs, _ = Sqwayer.iterative_algorithm(l₁, l₂, N₁, N₂; tol = 1e-10, maxiter = 1000)
    nse_nw = sqrt(MargLikeBridgeSampling.relativemse(l₁, l₂, e.logmarglik, ess / (ess + N₂), 10))
    report(@sprintf("%-18s %-9s %9.1e %9.1e %9.1e %9.1e %7.2f | %8.5f %8.5f %8.5f %8.5f %8.5f",
        name, samplername, ess / ess_r - 1, e.logmarglik - logml_r, logml_n - logml_rn,
        logml_n - logml_bs, ess / N₁, e.nse, nse_nw, r_errormeasure(l₁, l₂, logml_r), mcse_r,
        sqwayer_cv(l₁, l₂, logml_n)))
end
report()
report("ESS rel: our effective sample size relative to coda's effectiveSize, minus one.")
report("ours−R: difference in log p̂(y) from the same l₁, l₂ with ESS weights (the defaults).")
report("N₁: −R, N₁: −BSjl: the same with weights s₁ = N₁/(N₁ + N₂), against R and BridgeSampling.jl.")
report("NSE columns: ours (AR spectral density), ours with Newey–West (10 lags), R's error_measures,")
report("R's mcse_logml from the iterative scheme (default use_ess = TRUE), BridgeSampling.jl's cv")
report("(the last with N₁ weights, as BridgeSampling.jl has no ESS weights).")

# 2. Over replications: the actual sd of the estimates against the mean reported NSE.
report()
report("2. Over $REPLICATIONS replications ($NDRAWS draws): bias and sd of log p̂(y), and the mean")
report("   reported NSE divided by the sd. Ours with ESS weights (default) and N₁ weights")
report("   (ess = false); R with its defaults (ESS weights, first and second half); BSjl with its")
report("   interleaved split.")
report()
report(@sprintf("%-18s %-9s | %9s %8s | %9s %8s | %9s %8s | %9s %8s | %5s %5s %5s %6s %5s",
    "model", "draws", "ours bias", "sd", "N₁ bias", "sd", "R bias", "sd", "BSjl bias", "sd",
    "ours", "N₁", "R FS", "R mcse", "BSjl"))
for (name, model) in models(Xoshiro(1)), (samplername, sampler) in samplers
    local rng = Xoshiro(hash((name, samplername)))
    rows = map(1:REPLICATIONS) do _
        draws = sampler(rng, model)
        e = bridgesampling(rng, draws, model.logposterior)
        n = bridgesampling(rng, draws, model.logposterior; ess = false)
        ess_r = r_ess(draws[NDRAWS÷2+1:end, :])
        logml_r, mcse_r = r_iterative(e.l₁, e.l₂; neff = ess_r, use_ess = true)
        fs_r = r_errormeasure(e.l₁, e.l₂, logml_r)
        logml_bs, cv_bs = sqwayer_pipeline(rng, draws, model.logposterior)
        (; ours = e.logmarglik, nse = e.nse, n = n.logmarglik, nse_n = n.nse, r = logml_r, fs_r,
           mcse_r, bs = logml_bs, cv_bs)
    end
    col(f) = [getproperty(row, f) for row in rows]
    bias(f) = mean(col(f)) - model.logmarglik
    sd(f) = std(col(f))
    report(@sprintf("%-18s %-9s | %9.1e %8.5f | %9.1e %8.5f | %9.1e %8.5f | %9.1e %8.5f | %5.2f %5.2f %5.2f %6.2f %5.2f",
        name, samplername, bias(:ours), sd(:ours), bias(:n), sd(:n), bias(:r), sd(:r),
        bias(:bs), sd(:bs), mean(col(:nse)) / sd(:ours), mean(col(:nse_n)) / sd(:n),
        mean(col(:fs_r)) / sd(:r), mean(col(:mcse_r)) / sd(:r), mean(col(:cv_bs)) / sd(:bs)))
end

mkpath(joinpath(@__DIR__, "output"))
write(joinpath(@__DIR__, "output", "results.txt"), take!(output))
