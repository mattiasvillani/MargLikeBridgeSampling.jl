# # Logistic regression with HMC
#
# This example estimates the marginal likelihood of a logistic regression, a model without a
# closed-form marginal likelihood, from draws of the No-U-Turn sampler in
# [AdvancedHMC](https://github.com/TuringLang/AdvancedHMC.jl). Any sampler works:
# `bridgesampling` only needs the draws and the log posterior. The model has two parameters,
# so numerical integration on a grid gives an accurate reference value.

using MargLikeBridgeSampling, AdvancedHMC, LogDensityProblems, Distributions, LinearAlgebra,
    Random, Statistics, Plots

# ## Data
#
# The 23 space shuttle launches before the Challenger accident (Dalal, Fowlkes and Hoadley,
# 1989): the temperature at launch in degrees Fahrenheit, and whether any O-ring was damaged.

temperature = [66, 70, 69, 68, 67, 72, 73, 70, 57, 63, 70, 78, 67, 53, 67, 75, 70, 81, 76, 79,
    75, 76, 58]
damage = [0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1]
X = [ones(23) (temperature .- mean(temperature)) ./ std(temperature)]
nothing #hide

# ## Model
#
# ```math
# \Pr(\text{damage}_i = 1 \mid \beta) = \frac{1}{1 + \exp(-x_i^\top \beta)}, \qquad
# \beta \sim N(0, 10^2 I_2),
# ```
#
# with the standardized temperature as covariate. The parameters are unconstrained, so no
# Jacobian is needed. The log posterior includes all normalizing constants, here those of the
# prior.

log1pexp(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
logistic(x) = 1 / (1 + exp(-x))
prior = MvNormal(zeros(2), 10^2 * I)

function logposterior(β)
    η = X * β
    return sum(damage .* η .- log1pexp.(η)) + logpdf(prior, β)
end
nothing #hide

# ## HMC draws
#
# AdvancedHMC takes the log density and its gradient through the
# [LogDensityProblems](https://github.com/tpapp/LogDensityProblems.jl) interface. The gradient is
# simple enough to write out.

gradient(β) = X' * (damage .- logistic.(X * β)) .- β ./ 10^2

struct Posterior end
LogDensityProblems.logdensity(::Posterior, β) = logposterior(β)
LogDensityProblems.logdensity_and_gradient(::Posterior, β) = (logposterior(β), gradient(β))
LogDensityProblems.dimension(::Posterior) = 2
LogDensityProblems.capabilities(::Type{Posterior}) = LogDensityProblems.LogDensityOrder{1}()

function nuts(rng, ndraws; nadapts = 1000)
    transitions = sample(rng, Posterior(), NUTS(0.8), nadapts + ndraws; n_adapts = nadapts,
        initial_params = zeros(2), progress = false, verbose = false)
    return reduce(vcat, (t.z.θ' for t in transitions[nadapts+1:end]))
end
nothing #hide

# 10 000 draws after 1000 adaptation steps, of which every fifth is plotted:

rng = Xoshiro(1986)
draws = nuts(rng, 10_000)
scatter(draws[1:5:end, 1], draws[1:5:end, 2]; label = "", xlabel = "β₁ (intercept)",
    ylabel = "β₂ (temperature)", markersize = 1, markerstrokewidth = 0, alpha = 0.3,
    color = :gray30)

# Lower temperatures increase the probability of damage. The posterior is skewed, with a long
# tail towards strongly negative temperature effects.

# ## Estimate

estimate = bridgesampling(rng, draws, logposterior)

# ## Check by numerical integration
#
# With two parameters, ``p(y) = \int p(y \mid \beta) p(\beta)\, d\beta`` can be computed on a
# grid that covers the posterior. The sum is taken on the log scale to avoid underflow.

function gridlogmarglik(draws; npoints = 800, width = 10)
    m, s = mean(draws; dims = 1), std(draws; dims = 1)
    grid1 = range(m[1] - width * s[1], m[1] + width * s[1]; length = npoints)
    grid2 = range(m[2] - width * s[2], m[2] + width * s[2]; length = npoints)
    logq = [logposterior([b1, b2]) for b1 in grid1, b2 in grid2]
    c = maximum(logq)
    return c + log(sum(exp.(logq .- c)) * step(grid1) * step(grid2))
end
reference = gridlogmarglik(draws)

# The estimate differs from it by an ordinary Monte Carlo error, in units of the NSE:

round((estimate.logmarglik - reference) / estimate.nse; digits = 2)

# ## Diagnostics
#
# If the posterior were Gaussian, the fitted normal proposal would match it, and the log
# density ratios ``l_1`` and ``l_2`` (see the [linear regression example](nig_regression.md))
# would be nearly constant at ``\log p(y)``. Here the posterior is skewed, so they vary, and the
# proposal draws reach into the tails, where ``l_2`` is small. The two distributions still
# overlap well, so the estimate is reliable:

histogram(estimate.l₁; normalize = true, label = "l₁ (posterior draws)", alpha = 0.5,
    color = :steelblue, linecolor = :white)
histogram!(estimate.l₂; normalize = true, label = "l₂ (proposal draws)", alpha = 0.5,
    color = :darkorange, linecolor = :white)
vline!([reference]; label = "log p(y) by integration", color = :black, linewidth = 2)

# ## Numerical standard error
#
# Over independent HMC runs, the spread of the estimates agrees with the reported NSE:

replications = [bridgesampling(rng, nuts(rng, 10_000), logposterior) for _ in 1:50]
map(x -> round(x; sigdigits = 2), (sd = std(e.logmarglik for e in replications),
    meanNSE = mean(e.nse for e in replications),
    bias = mean(e.logmarglik for e in replications) - reference))

# ## Turing models
#
# For a Turing model, the draws and the log posterior must be on the unconstrained scale,
# with the log Jacobian included. A later version of the package may get both from a Turing
# model and its chain directly.
