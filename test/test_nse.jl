@testset "spectral density at frequency zero" begin
    rng = Xoshiro(7)
    iid = randn(rng, 100_000)
    @test MargLikeBridgeSampling.longrunvariance(iid, 10) ≈ 1 atol = 0.05
    @test MargLikeBridgeSampling.arspectrum0(iid) ≈ 1 atol = 0.05

    # AR(1) with φ = 0.9 and unit innovations: 2πS(0) = 1/(1 − φ)² = 100.
    ar1 = zeros(100_000)
    for t in 2:length(ar1)
        ar1[t] = 0.9 * ar1[t-1] + randn(rng)
    end
    @test MargLikeBridgeSampling.arspectrum0(ar1) ≈ 100 rtol = 0.15
    @test MargLikeBridgeSampling.longrunvariance(ar1, 200) ≈ 100 rtol = 0.15
    # Ten lags are far too few for this chain.
    @test MargLikeBridgeSampling.longrunvariance(ar1, 10) < 50
    @test MargLikeBridgeSampling.arspectrum0(fill(2.0, 10)) == 0
end

@testset "effective sample size" begin
    rng = Xoshiro(9)
    # AR(1) with φ: ESS ≈ n (1 − φ)/(1 + φ), and the median over the columns is taken.
    n = 50_000
    draws = zeros(n, 3)
    for t in 2:n
        draws[t, :] = [0.0, 0.5, 0.9] .* draws[t-1, :] + randn(rng, 3)
    end
    @test MargLikeBridgeSampling.effectivesize(draws) ≈ n / 3 rtol = 0.1
    @test MargLikeBridgeSampling.effectivesize(fill(1.0, 100, 2)) == 100
end

@testset "NSE over replications" begin
    # The reported NSE against the sd of the estimates over independent replications, for iid
    # draws and for autocorrelated random walk Metropolis draws (see notes/m3-compare-references
    # for more models and samplers).
    rng = Xoshiro(8)
    X = [ones(50) randn(rng, 50, 2)]
    model = nig_model(X * [1.0, -0.5, 2.0] + 0.7 * randn(rng, 50), X)
    for draws in (n -> model.posteriordraws(rng, n), n -> mcmcdraws(rng, model, n),
                  n -> mcmcdraws(rng, model, n; scale = 0.3))
        estimates = [bridgesampling(rng, draws(4000), model.logposterior) for _ in 1:150]
        logml = [e.logmarglik for e in estimates]
        ratio = mean(e.nse for e in estimates) / std(logml)
        @test 0.7 < ratio < 1.35
        @test abs(mean(logml) - model.logmarglik) < 4 * std(logml) / sqrt(150)
    end
end
