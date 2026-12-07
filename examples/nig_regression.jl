# # Linear regression with a Gibbs sampler
#
# This example estimates the marginal likelihood of a linear regression with a conjugate
# normal–inverse-χ² prior, from the draws of a Gibbs sampler. The marginal likelihood is
# known in closed form for this model, which checks the estimate. The example then compares
# two regressions by a Bayes factor.

using MargLikeBridgeSampling, Distributions, LinearAlgebra, Random, Statistics, Plots

# ## Data
#
# The prostate cancer data from *The Elements of Statistical Learning* (Hastie,
# Tibshirani and Friedman, 2009, Section 3.2.1), with all 97 observations. The response
# is `lpsa` in the last column, and the covariates are `lcavol`, `lweight`, `age`,
# `lbph`, `svi`, `lcp`, `gleason` and `pgg45`.

prostate = [
    -0.579818 2.769459 50 -1.386294 0 -1.386294 6 0 -0.430783
    -0.994252 3.319626 58 -1.386294 0 -1.386294 6 0 -0.162519
    -0.510826 2.691243 74 -1.386294 0 -1.386294 7 20 -0.162519
    -1.203973 3.282789 58 -1.386294 0 -1.386294 6 0 -0.162519
    0.751416 3.432373 62 -1.386294 0 -1.386294 6 0 0.371564
    -1.049822 3.228826 50 -1.386294 0 -1.386294 6 0 0.765468
    0.737164 3.473518 64 0.615186 0 -1.386294 6 0 0.765468
    0.693147 3.539509 58 1.536867 0 -1.386294 6 0 0.854415
    -0.776529 3.539509 47 -1.386294 0 -1.386294 6 0 1.047319
    0.223144 3.244544 63 -1.386294 0 -1.386294 6 0 1.047319
    0.254642 3.604138 65 -1.386294 0 -1.386294 6 0 1.266948
    -1.347074 3.598681 63 1.266948 0 -1.386294 6 0 1.266948
    1.61343 3.022861 63 -1.386294 0 -0.597837 7 30 1.266948
    1.477049 2.998229 67 -1.386294 0 -1.386294 7 5 1.348073
    1.205971 3.442019 57 -1.386294 0 -0.430783 7 5 1.398717
    1.541159 3.061052 66 -1.386294 0 -1.386294 6 0 1.446919
    -0.415515 3.516013 70 1.244155 0 -0.597837 7 30 1.470176
    2.288486 3.649359 66 -1.386294 0 0.371564 6 0 1.492904
    -0.562119 3.267666 41 -1.386294 0 -1.386294 6 0 1.558145
    0.182322 3.825375 70 1.658228 0 -1.386294 6 0 1.599388
    1.147402 3.419365 59 -1.386294 0 -1.386294 6 0 1.638997
    2.059239 3.501043 60 1.474763 0 1.348073 7 20 1.658228
    -0.544727 3.37588 59 -0.798508 0 -1.386294 6 0 1.695616
    1.781709 3.451574 63 0.438255 0 1.178655 7 60 1.713798
    0.385262 3.6674 69 1.599388 0 -1.386294 6 0 1.731656
    1.446919 3.124565 68 0.300105 0 -1.386294 6 0 1.766442
    0.512824 3.719651 65 -1.386294 0 -0.798508 7 70 1.800058
    -0.400478 3.865979 67 1.816452 0 -1.386294 7 20 1.816452
    1.040277 3.128951 67 0.223144 0 0.04879 7 80 1.848455
    2.409644 3.37588 65 -1.386294 0 1.619388 6 0 1.894617
    0.285179 4.090169 65 1.962908 0 -0.798508 6 0 1.924249
    0.182322 3.804438 65 1.704748 0 -1.386294 6 0 2.008214
    1.275363 3.037354 71 1.266948 0 -1.386294 6 0 2.008214
    0.00995 3.267666 54 -1.386294 0 -1.386294 6 0 2.021548
    -0.01005 3.216874 63 -1.386294 0 -0.798508 6 0 2.047693
    1.308333 4.11985 64 2.171337 0 -1.386294 7 5 2.085672
    1.423108 3.657131 73 -0.579819 0 1.658228 8 15 2.157559
    0.457425 2.374906 64 -1.386294 0 -1.386294 7 15 2.191654
    2.660959 4.085136 68 1.373716 1 1.832581 7 35 2.213754
    0.797507 3.013081 56 0.936093 0 -0.162519 7 5 2.277267
    0.620576 3.141995 60 -1.386294 0 -1.386294 9 80 2.297573
    1.442202 3.68261 68 -1.386294 0 -1.386294 7 10 2.307573
    0.582216 3.865979 62 1.713798 0 -0.430783 6 0 2.327278
    1.771557 3.896909 61 -1.386294 0 0.81093 7 6 2.374906
    1.48614 3.409496 66 1.7492 0 -0.430783 7 20 2.521721
    1.663926 3.392829 61 0.615186 0 -1.386294 7 15 2.553344
    2.727853 3.995445 79 1.879465 1 2.656757 9 100 2.568788
    1.163151 4.035125 68 1.713798 0 -0.430783 7 40 2.568788
    1.745716 3.498022 43 -1.386294 0 -1.386294 6 0 2.591516
    1.22083 3.568123 70 1.373716 0 -0.798508 6 0 2.591516
    1.091923 3.993603 68 -1.386294 0 -1.386294 7 50 2.656757
    1.660131 4.234831 64 2.073172 0 -1.386294 6 0 2.677591
    0.512824 3.633631 64 1.492904 0 0.04879 7 70 2.68444
    2.127041 4.121473 68 1.766442 0 1.446919 7 40 2.691243
    3.15359 3.516013 59 -1.386294 0 -1.386294 7 5 2.704711
    1.266948 4.280132 66 2.122262 0 -1.386294 7 15 2.718001
    0.97456 2.865054 47 -1.386294 0 0.500775 7 4 2.788093
    0.463734 3.764682 49 1.423108 0 -1.386294 6 0 2.794228
    0.542324 4.178226 70 0.438255 0 -1.386294 7 20 2.806386
    1.061257 3.851211 61 1.294727 0 -1.386294 7 40 2.81241
    0.457425 4.524502 73 2.326302 0 -1.386294 6 0 2.841998
    1.997418 3.719651 63 1.619388 1 1.909542 7 40 2.853592
    2.775709 3.524889 72 -1.386294 0 1.558145 9 95 2.853592
    2.034706 3.917011 66 2.008214 1 2.110213 7 60 2.882004
    2.073172 3.623007 64 -1.386294 0 -1.386294 6 0 2.882004
    1.458615 3.836221 61 1.321756 0 -0.430783 7 20 2.88759
    2.022871 3.878466 68 1.783391 0 1.321756 7 70 2.92047
    2.198335 4.050915 72 2.307573 0 -0.430783 7 10 2.962692
    -0.446287 4.408547 69 -1.386294 0 -1.386294 6 0 2.962692
    1.193922 4.780383 72 2.326302 0 -0.798508 7 5 2.972975
    1.86408 3.593194 60 -1.386294 1 1.321756 7 60 3.013081
    1.160021 3.341093 77 1.7492 0 -1.386294 7 25 3.037354
    1.214913 3.825375 69 -1.386294 1 0.223144 7 20 3.056357
    1.838961 3.236716 60 0.438255 1 1.178655 9 90 3.075006
    2.999226 3.849083 69 -1.386294 1 1.909542 7 20 3.275256
    3.14113 3.263849 68 -0.051293 1 2.420368 7 50 3.337547
    2.010895 4.433789 72 2.122262 0 0.500775 7 60 3.392829
    2.537657 4.354784 78 2.326302 0 -1.386294 7 10 3.435599
    2.6483 3.582129 69 -1.386294 1 2.583998 7 70 3.457893
    2.77944 3.823192 63 -1.386294 0 0.371564 7 50 3.513037
    1.467874 3.070376 66 0.559616 0 0.223144 7 40 3.516013
    2.513656 3.473518 57 0.438255 0 2.327278 7 60 3.530763
    2.613007 3.888754 77 -0.527633 1 0.559616 7 30 3.565298
    2.677591 3.838376 65 1.115142 0 1.7492 9 70 3.57094
    1.562346 3.709907 60 1.695616 0 0.81093 7 30 3.587677
    3.302849 3.51898 64 -1.386294 1 2.327278 7 60 3.630985
    2.024193 3.731699 58 1.638997 0 -1.386294 6 0 3.680091
    1.731656 3.369018 62 -1.386294 1 0.300105 7 30 3.712352
    2.807594 4.718052 65 -1.386294 1 2.463853 7 60 3.984344
    1.562346 3.69511 76 0.936093 1 0.81093 7 75 3.993603
    3.246491 4.101817 68 -1.386294 0 -1.386294 6 0 4.029806
    2.532903 3.677566 61 1.348073 1 -1.386294 7 15 4.129551
    2.830268 3.876396 68 -1.386294 1 1.321756 7 60 4.385147
    3.821004 3.896909 44 -1.386294 1 2.169054 7 40 4.684443
    2.907447 3.396185 52 -1.386294 1 2.463853 7 10 5.143124
    2.882564 3.77391 68 1.558145 1 1.558145 7 80 5.477509
    3.471966 3.974998 68 0.438255 1 2.904165 7 20 5.582932
]

covariates = prostate[:, 1:8]
standardized = (covariates .- mean(covariates; dims = 1)) ./ std(covariates; dims = 1)
y = prostate[:, 9]
X = [ones(length(y)) standardized]
nothing #hide

# ## Model
#
# The regression is ``y = X\beta + \varepsilon`` with ``\varepsilon \sim N(0, \sigma^2 I_n)``,
# and the conjugate prior is
#
# ```math
# \beta \mid \sigma^2 \sim N(\beta_0, \sigma^2 \Omega_0^{-1}), \qquad
# \sigma^2 \sim \text{Inv-}\chi^2(\nu_0, \sigma_0^2).
# ```
#
# With the covariates standardized, a prior centred at zero with ``\Omega_0 = 0.1 I`` is
# weakly informative.

prior(p) = (β₀ = zeros(p), Ω₀ = 0.1I(p), ν₀ = 5.0, σ₀² = 1.0)
nothing #hide

# The marginal likelihood is a multivariate ``t`` density,
# ``y \sim t_{\nu_0}\big(X\beta_0, \sigma_0^2 (I_n + X \Omega_0^{-1} X^\top)\big)``.

function exactlogmarglik(y, X, prior)
    (; β₀, Ω₀, ν₀, σ₀²) = prior
    Σ = Matrix(Symmetric(σ₀² * (I + X * (Ω₀ \ X'))))
    return logpdf(MvTDist(ν₀, X * β₀, Σ), y)
end
nothing #hide

# ## Gibbs sampler
#
# The posterior can be sampled directly, but we use a Gibbs sampler to get autocorrelated
# draws, as from most MCMC samplers. The full conditional posteriors are
#
# ```math
# \begin{aligned}
# \beta \mid \sigma^2, y &\sim N\big(\mu_n, \sigma^2 \Omega_n^{-1}\big), \qquad
#   \Omega_n = X^\top X + \Omega_0, \quad \mu_n = \Omega_n^{-1}(X^\top y + \Omega_0 \beta_0), \\
# \sigma^2 \mid \beta, y &\sim \text{Inv-}\chi^2\Big(\nu_0 + n + p,\,
#   \frac{\nu_0 \sigma_0^2 + \lVert y - X\beta \rVert^2 + (\beta - \beta_0)^\top \Omega_0 (\beta - \beta_0)}
#        {\nu_0 + n + p}\Big).
# \end{aligned}
# ```
#
# An ``\text{Inv-}\chi^2(\nu, s^2)`` distribution is ``\text{InverseGamma}(\nu/2, \nu s^2/2)``.

invchisq(ν, s²) = InverseGamma(ν / 2, ν * s² / 2)

function gibbs(rng, y, X, prior, ndraws; σ² = 1.0)
    (; β₀, Ω₀, ν₀, σ₀²) = prior
    n, p = size(X)
    Ωₙ = X'X + Ω₀
    μₙ = Ωₙ \ (X'y + Ω₀ * β₀)
    Lₙ = cholesky(Symmetric(Ωₙ)).U   # β = μₙ + σ Lₙ⁻¹ z has covariance σ² Ωₙ⁻¹
    draws = zeros(ndraws, p + 1)
    for i in 1:ndraws
        β = μₙ + sqrt(σ²) * (Lₙ \ randn(rng, p))
        ssr = sum(abs2, y - X * β) + dot(β - β₀, Ω₀ * (β - β₀))
        σ² = rand(rng, invchisq(ν₀ + n + p, (ν₀ * σ₀² + ssr) / (ν₀ + n + p)))
        draws[i, :] = [β; log(σ²)]
    end
    return draws
end
nothing #hide

# The draws are stored as ``\theta = (\beta, \log \sigma^2)``, since `bridgesampling` needs
# draws on the unconstrained scale.

# ## Log posterior on the unconstrained scale
#
# `bridgesampling` needs the unnormalized log posterior ``\log p(y \mid \theta) + \log p(\theta)``
# with all normalizing constants, as a function of ``\theta = (\beta, \log \sigma^2)``. The
# prior is on ``\sigma^2``, so the log Jacobian ``\log \sigma^2`` of the transformation is
# added.

function logposterior(θ, y, X, prior)
    (; β₀, Ω₀, ν₀, σ₀²) = prior
    β, logσ² = θ[1:end-1], θ[end]
    σ² = exp(logσ²)
    loglik = logpdf(MvNormal(X * β, σ² * I), y)
    logprior = logpdf(MvNormal(β₀, σ² * inv(Ω₀)), β) + logpdf(invchisq(ν₀, σ₀²), σ²)
    return loglik + logprior + logσ²
end
nothing #hide

# ## Estimate
#
# 10 000 Gibbs draws after a burn-in of 1000:

rng = Xoshiro(2026)
p = size(X, 2)
draws = gibbs(rng, y, X, prior(p), 11_000)[1001:end, :]
plot(exp.(draws[1:1000, end]); label = "", xlabel = "iteration", ylabel = "σ²", color = :gray30)

# `bridgesampling` takes the draws and the log posterior as a function of ``\theta`` alone,
# so the data and the prior are closed over:

estimate = bridgesampling(rng, draws, θ -> logposterior(θ, y, X, prior(p)))

# The estimate agrees with the exact log marginal likelihood

exact = exactlogmarglik(y, X, prior(p))

# to within a fraction of an NSE:

round((estimate.logmarglik - exact) / estimate.nse; digits = 2)

# ## Diagnostics
#
# The estimate is reliable when the proposal resembles the posterior. Then the log density
# ratios ``l_1 = \log q(\theta) - \log g(\theta)`` at the posterior draws and ``l_2`` at the
# proposal draws, where ``q`` is the unnormalized posterior and ``g`` the proposal density,
# have similar distributions, centred near ``\log p(y)``:

histogram(estimate.l₁; normalize = true, label = "l₁ (posterior draws)", alpha = 0.5,
    color = :steelblue, linecolor = :white)
histogram!(estimate.l₂; normalize = true, label = "l₂ (proposal draws)", alpha = 0.5,
    color = :darkorange, linecolor = :white)
vline!([exact]; label = "exact log p(y)", color = :black, linewidth = 2)

# ## Numerical standard error
#
# The NSE accounts for the autocorrelation of the draws. Over independent Gibbs runs, the
# spread of the estimates agrees with the reported NSE:

replications = map(1:100) do _
    draws = gibbs(rng, y, X, prior(p), 11_000)[1001:end, :]
    bridgesampling(rng, draws, θ -> logposterior(θ, y, X, prior(p)))
end
map(x -> round(x; sigdigits = 2), (sd = std(e.logmarglik for e in replications),
    meanNSE = mean(e.nse for e in replications)))

# ## A Bayes factor
#
# The marginal likelihood compares models. A regression with only `lcavol`, `lweight` and
# `svi` (columns 2, 3 and 6 of `X`) against the full regression:

Xsmall = X[:, [1, 2, 3, 6]]
psmall = size(Xsmall, 2)
drawssmall = gibbs(rng, y, Xsmall, prior(psmall), 11_000)[1001:end, :]
small = bridgesampling(rng, drawssmall, θ -> logposterior(θ, y, Xsmall, prior(psmall)))

# The log Bayes factor of the small model against the full model, with its NSE (the two
# estimates are independent):

map(x -> round(x; digits = 4), (logBF = small.logmarglik - estimate.logmarglik,
    nse = hypot(small.nse, estimate.nse),
    exact = exactlogmarglik(y, Xsmall, prior(psmall)) - exact))

# The data favour the small model. The NSE is far smaller than the log Bayes factor, so the
# conclusion does not depend on the Monte Carlo error.
