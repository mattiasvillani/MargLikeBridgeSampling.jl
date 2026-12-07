# Conjugate models with closed-form marginal likelihoods and exact posterior draws, used as
# ground truth in the tests. Each model gives the unnormalized log posterior on the
# unconstrained scale, with all normalizing constants and the log Jacobian, the exact log
# marginal likelihood, and a function that draws from the exact posterior (one draw per row).

# Normal model with known variance: yᵢ | μ ~ N(μ, σ²), μ ~ N(μ₀, σ²/κ₀), θ = [μ].
function normal_model(y; μ₀ = 0.0, κ₀ = 1.0, σ² = 1.0)
    n = length(y)
    logposterior(θ) = -n * log(2π * σ²) / 2 - sum(abs2, y .- θ[1]) / (2σ²) -
                      log(2π * σ² / κ₀) / 2 - κ₀ * (θ[1] - μ₀)^2 / (2σ²)
    r = y .- μ₀
    logmarglik = -(n * log(2π * σ²) + log(1 + n / κ₀) +
                   (sum(abs2, r) - sum(r)^2 / (κ₀ + n)) / σ²) / 2
    κₙ = κ₀ + n
    μₙ = (κ₀ * μ₀ + sum(y)) / κₙ
    posteriordraws(rng, ndraws) = μₙ .+ sqrt(σ² / κₙ) .* randn(rng, ndraws, 1)
    return (; logposterior, logmarglik, posteriordraws)
end

# Normal–inverse-gamma linear regression:
#   y | β, σ² ~ N(Xβ, σ²I),   β | σ² ~ N(β₀, σ²Λ₀⁻¹),   σ² ~ IG(a₀, b₀),
# with θ = [β; log σ²]. With X a column of ones this is the normal model with unknown mean and
# variance.
function nig_model(y, X; β₀ = zeros(size(X, 2)), Λ₀ = Matrix(0.5I, size(X, 2), size(X, 2)),
        a₀ = 3.0, b₀ = 2.0)
    n, p = size(X)
    function logposterior(θ)
        β, logσ² = θ[1:p], θ[p+1]
        σ² = exp(logσ²)
        loglik = -n * log(2π * σ²) / 2 - sum(abs2, y - X * β) / (2σ²)
        logprior_β = -p * log(2π * σ²) / 2 + logdet(Λ₀) / 2 - dot(β - β₀, Λ₀, β - β₀) / (2σ²)
        logprior_σ² = a₀ * log(b₀) - loggamma(a₀) - (a₀ + 1) * logσ² - b₀ / σ²
        return loglik + logprior_β + logprior_σ² + logσ²
    end
    Λₙ = Symmetric(X'X + Λ₀)
    βₙ = Λₙ \ (Λ₀ * β₀ + X'y)
    aₙ = a₀ + n / 2
    bₙ = b₀ + (dot(y, y) + dot(β₀, Λ₀, β₀) - dot(βₙ, Λₙ, βₙ)) / 2
    logmarglik = -n / 2 * log(2π) + (logdet(Λ₀) - logdet(Λₙ)) / 2 + a₀ * log(b₀) -
                 aₙ * log(bₙ) + loggamma(aₙ) - loggamma(a₀)
    L = cholesky(Λₙ).U
    function posteriordraws(rng, ndraws)
        draws = Matrix{Float64}(undef, ndraws, p + 1)
        for i in 1:ndraws
            σ² = rand(rng, InverseGamma(aₙ, bₙ))
            draws[i, 1:p] = βₙ + sqrt(σ²) * (L \ randn(rng, p))
            draws[i, p+1] = log(σ²)
        end
        return draws
    end
    return (; logposterior, logmarglik, posteriordraws)
end

# Autocorrelated draws from a random walk Metropolis sampler with a normal proposal with
# covariance `scale² Σ`, started at a draw from the posterior so that the chain is stationary.
function rwmetropolis(rng, logposterior, θ₀, Σ, ndraws; scale = 2.38 / sqrt(length(θ₀)))
    L = cholesky(Symmetric(Σ)).L
    draws = Matrix{Float64}(undef, ndraws, length(θ₀))
    θ, logp = copy(θ₀), logposterior(θ₀)
    for i in 1:ndraws
        θproposal = θ + scale * (L * randn(rng, length(θ)))
        logpproposal = logposterior(θproposal)
        if log(rand(rng)) < logpproposal - logp
            θ, logp = θproposal, logpproposal
        end
        draws[i, :] = θ
    end
    return draws
end

# Draws from the model's exact posterior (iid) or from random walk Metropolis (autocorrelated).
function mcmcdraws(rng, model, ndraws; scale = nothing)
    long = model.posteriordraws(rng, 10_000)
    Σ = cov(long)
    θ₀ = model.posteriordraws(rng, 1)[1, :]
    return isnothing(scale) ? rwmetropolis(rng, model.logposterior, θ₀, Σ, ndraws) :
           rwmetropolis(rng, model.logposterior, θ₀, Σ, ndraws; scale)
end
