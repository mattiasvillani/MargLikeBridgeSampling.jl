# The relative mean squared error of the bridge sampling estimate of p(y) (Frühwirth-Schnatter,
# 2004; Gronau et al., 2017, eq. 17), which is approximately the variance of log p̂(y):
#
#   RE² = Var_g(f₁)/(N₂ E_g(f₁)²) + ρ_f₂(0) Var_post(f₂)/(N₁ E_post(f₂)²),
#
# with f₁ = p̂(θ | y)/(s₁ p̂(θ | y) + s₂ g(θ)) at the proposal draws,
# f₂ = g(θ)/(s₁ p̂(θ | y) + s₂ g(θ)) at the posterior draws, p̂(θ | y) = q(θ)/p̂(y), and ρ_f₂(0)
# the normalized spectral density of f₂ at frequency zero, so that ρ_f₂(0) Var(f₂) = 2πS_f₂(0)
# is the long-run variance of f₂. (The R package bridgesampling multiplies the unnormalized
# 2πS_f₂(0) by Var(f₂) once more.) Both f's are bounded, by 1/s₁ and 1/s₂, and are computed
# from the log density ratios without overflow. The approximation holds for any weights s₁ and
# s₂ = 1 − s₁ in the bridge function, so also for the effective sample size weights.
function relativemse(l₁, l₂, logml, s₁, lags)
    N₁, N₂ = length(l₁), length(l₂)
    logs₁, logs₂ = log(s₁), log1p(-s₁)
    f₁ = [exp(x - logaddexp(logs₁ + x, logs₂)) for x in l₂ .- logml]
    f₂ = [exp(-logaddexp(logs₁ + x, logs₂)) for x in l₁ .- logml]
    return var(f₁) / (N₂ * mean(f₁)^2) + spectrum0(f₂, lags) / (N₁ * mean(f₂)^2)
end

# Newey–West estimate of 2πS(0), the spectral density of x at frequency zero, with Bartlett
# weights and `lags` lags (as in MargLikeGibbsOutput). For independent draws it estimates the
# variance of x. With a fixed number of lags it understates 2πS(0) for slowly mixing chains.
function longrunvariance(x, lags)
    e = x .- mean(x)
    γ(s) = dot(view(e, 1+s:length(e)), view(e, 1:length(e)-s)) / length(e)
    return γ(0) + 2 * sum(s -> (1 - s / (lags + 1)) * γ(s), 1:min(lags, length(e) - 1); init = 0.0)
end

# The spectral density at frequency zero, 2πS(0), from an autoregression fitted by Yule–Walker
# with the order chosen by AIC up to ⌊10 log₁₀ n⌋, as `spectrum0.ar` in the R package coda:
# σ²/(1 − ∑ᵢ φᵢ)², where σ² is the innovation variance. The Levinson–Durbin recursion gives the
# fits of all orders from the autocovariances.
function arspectrum0(x)
    n = length(x)
    maxorder = min(n - 1, floor(Int, 10 * log10(n)))
    e = x .- mean(x)
    γ = [dot(view(e, 1+s:n), view(e, 1:n-s)) / n for s in 0:maxorder]
    γ[1] > 0 || return 0.0
    φ = zeros(0)
    v = γ[1]
    best = (aic = n * log(v), φ = φ, v = v)
    for k in 1:maxorder
        κ = (γ[k+1] - sum(φ[i] * γ[k+1-i] for i in 1:k-1; init = 0.0)) / v
        φ = [φ .- κ .* reverse(φ); κ]
        v *= 1 - κ^2
        v > 0 || break
        aic = n * log(v) + 2k
        aic < best.aic && (best = (; aic, φ, v))
    end
    order = length(best.φ)
    σ² = best.v * n / (n - (order + 1))
    return σ² / (1 - sum(best.φ; init = 0.0))^2
end

# 2πS(0) by Newey–West with `lags` lags, or from an autoregression for `lags = nothing`.
spectrum0(x, lags::Integer) = longrunvariance(x, lags)
spectrum0(x, ::Nothing) = arspectrum0(x)

# The effective sample size of the draws, n Var(x)/2πS(0), with the AR spectral density, for
# each column, and its median over the columns, as `median(coda::effectiveSize(draws))` in the R
# package bridgesampling. It falls back to the number of draws if it is not positive and finite,
# for example for constant draws.
function effectivesize(draws::AbstractMatrix)
    n = size(draws, 1)
    neff = median(n * var(x) / arspectrum0(x) for x in eachcol(draws))
    return isfinite(neff) && neff > 0 ? neff : float(n)
end
