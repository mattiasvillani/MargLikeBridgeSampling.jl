"""
    BridgeEstimate

The log marginal likelihood estimate returned by [`bridgesampling`](@ref).

# Fields
- `logmarglik`: the estimated log marginal likelihood `log p(y)`.
- `iterations`: the number of iterations of the iterative scheme.
- `converged`: whether the iterative scheme converged within `maxiter` iterations.
- `proposal`: the fitted proposal distribution.
- `l₁`, `l₂`: the log density ratios `log q(θ) − log g(θ)` at the posterior draws and at the
  proposal draws, where `q` is the unnormalized posterior and `g` the proposal density.
"""
struct BridgeEstimate{P}
    logmarglik::Float64
    iterations::Int
    converged::Bool
    proposal::P
    l₁::Vector{Float64}
    l₂::Vector{Float64}
end

"""
    bridgesampling([rng], draws, logposterior; proposal = NormalProposal(),
                   nproposal = size(draws, 1), tol = 1e-10, maxiter = 1_000) -> BridgeEstimate

The log marginal likelihood `log p(y)` by iterative optimal bridge sampling (Meng and Wong,
1996; Gronau et al., 2017).

# Arguments
- `draws`: an `ndraws × d` matrix of posterior draws, one draw per row, on the unconstrained
  scale. They can come from any sampler.
- `logposterior(θ)`: the unnormalized log posterior `log p(y | θ) + log p(θ)`, with all
  normalizing constants, for a vector `θ` on the same scale as the draws. It includes the log
  Jacobian of any transformation to the unconstrained scale.
- `proposal`: a [`Proposal`](@ref), fitted to the draws with [`fitproposal`](@ref).
- `nproposal`: the number of draws from the proposal.
- `tol`, `maxiter`: the iteration stops when the relative change in the estimate of `p(y)` is
  below `tol`, or after `maxiter` iterations with a warning.

The iterative scheme updates the estimate `r` of `p(y)` by

    r ← [(1/N₂) ∑ⱼ exp(l₂ⱼ)/(s₁ exp(l₂ⱼ) + s₂ r)] / [(1/N₁) ∑ᵢ 1/(s₁ exp(l₁ᵢ) + s₂ r)],

where `l₁ᵢ` and `l₂ⱼ` are the log density ratios `log q(θ) − log g(θ)` of the unnormalized
posterior `q` and the proposal density `g` at the `N₁` posterior draws and the `N₂` proposal
draws, and `sₖ = Nₖ/(N₁ + N₂)`. It is computed on the log scale, relative to the median of
`l₁` as in the R package `bridgesampling`.

The proposal is fitted to the same draws that the bridge is evaluated at.

# Examples
A normal model with known variance, where the posterior and the marginal likelihood are known:
```jldoctest
julia> using Distributions, Random

julia> y = [0.3, -1.2, 0.8, 2.0];  # yᵢ ~ N(μ, 1), μ ~ N(0, 1)

julia> logposterior(θ) = sum(logpdf.(Normal(θ[1], 1), y)) + logpdf(Normal(0, 1), θ[1]);

julia> rng = Xoshiro(1);

julia> draws = rand(rng, Normal(sum(y) / 5, sqrt(1 / 5)), 10_000, 1);

julia> estimate = bridgesampling(rng, draws, logposterior)
BridgeEstimate(log marginal likelihood = -7.205)

julia> exact = logpdf(MvNormal(zeros(4), [i == j ? 2.0 : 1.0 for i in 1:4, j in 1:4]), y);

julia> abs(estimate.logmarglik - exact) < 0.001
true
```
"""
function bridgesampling(rng::AbstractRNG, draws::AbstractMatrix, logposterior;
        proposal::Proposal = NormalProposal(), nproposal::Integer = size(draws, 1),
        tol = 1e-10, maxiter::Integer = 1_000)
    size(draws, 1) ≥ 2 || throw(ArgumentError("at least two posterior draws are needed"))
    nproposal ≥ 1 || throw(ArgumentError("nproposal must be positive"))
    g = fitproposal(proposal, draws)
    proposaldraws = rand(rng, g, nproposal)
    l₁ = [logposterior(θ) - logpdf(g, θ) for θ in eachrow(draws)]
    l₂ = [logposterior(θ) - logpdf(g, θ) for θ in eachcol(proposaldraws)]
    all(isfinite, l₁) ||
        throw(DomainError(l₁, "the log posterior must be finite at all posterior draws"))
    all(l -> !isnan(l) && l < Inf, l₂) ||
        throw(DomainError(l₂, "the log posterior is NaN or Inf at a proposal draw"))
    logml, iterations, converged = iterativescheme(l₁, l₂; tol, maxiter)
    converged || @warn "Bridge sampling did not converge in $maxiter iterations."
    return BridgeEstimate(logml, iterations, converged, g, l₁, l₂)
end

bridgesampling(draws::AbstractMatrix, logposterior; kwargs...) =
    bridgesampling(default_rng(), draws, logposterior; kwargs...)

# The iterative scheme of Meng and Wong (1996, eq. 4.1) on the log scale, with the log density
# ratios shifted by l* = median(l₁). Returns log p̂(y), the number of iterations and whether it
# converged.
function iterativescheme(l₁, l₂; tol, maxiter)
    N₁, N₂ = length(l₁), length(l₂)
    logs₁, logs₂ = log(N₁ / (N₁ + N₂)), log(N₂ / (N₁ + N₂))
    lstar = median(l₁)
    a₁, a₂ = l₁ .- lstar, l₂ .- lstar
    logr = 0.0
    for iteration in 1:maxiter
        lognumerator = logsumexp(a₂ .- logaddexp.(logs₁ .+ a₂, logs₂ + logr)) - log(N₂)
        logdenominator = logsumexp(.-logaddexp.(logs₁ .+ a₁, logs₂ + logr)) - log(N₁)
        logrnew = lognumerator - logdenominator
        # The relative change |r_new − r|/r_new, as in the R package's default criterion
        change = abs(expm1(logr - logrnew))
        logr = logrnew
        change < tol && return logr + lstar, iteration, true
    end
    return logr + lstar, maxiter, false
end

Base.show(io::IO, e::BridgeEstimate) =
    print(io, "BridgeEstimate(log marginal likelihood = ", round(e.logmarglik; digits = 3), ")")
