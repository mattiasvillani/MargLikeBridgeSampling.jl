@testset "iterative scheme" begin
    # With the proposal equal to the posterior, l₁ and l₂ are log p(y) at every draw, and the
    # first iteration gives log p(y) exactly.
    logml, iterations, converged = MargLikeBridgeSampling.iterativescheme(fill(-3.2, 50),
        fill(-3.2, 80), 0.3; tol = 1e-10, maxiter = 100)
    @test logml ≈ -3.2
    @test converged && iterations ≤ 2

    # The log scale iteration agrees with the iteration on the natural scale.
    function naive(l₁, l₂, s₁; iterations = 200)
        s₂ = 1 - s₁
        r = 1.0
        for _ in 1:iterations
            r = mean(exp.(l₂) ./ (s₁ .* exp.(l₂) .+ s₂ * r)) / mean(1 ./ (s₁ .* exp.(l₁) .+ s₂ * r))
        end
        return log(r)
    end
    rng = Xoshiro(2)
    l₁, l₂ = 0.5 .* randn(rng, 300) .- 1.0, randn(rng, 200) .- 1.5
    for s₁ in (0.6, 0.1)
        logml, _, converged = MargLikeBridgeSampling.iterativescheme(l₁, l₂, s₁; tol = 1e-12,
            maxiter = 1000)
        @test converged
        @test logml ≈ naive(l₁, l₂, s₁) atol = 1e-10
    end
    logml, _, _ = MargLikeBridgeSampling.iterativescheme(l₁, l₂, 0.6; tol = 1e-12, maxiter = 1000)

    # Shifting the log density ratios shifts the estimate, also far outside the range of Float64.
    logml_shifted, _, _ = MargLikeBridgeSampling.iterativescheme(l₁ .- 2000, l₂ .- 2000, 0.6;
        tol = 1e-12, maxiter = 1000)
    @test logml_shifted ≈ logml - 2000
end

@testset "conjugate models with iid draws" begin
    rng = Xoshiro(3)
    y = 1 .+ 2 .* randn(rng, 30)
    X = [ones(50) randn(rng, 50, 2)]
    yreg = X * [1.0, -0.5, 2.0] + 0.7 * randn(rng, 50)
    models = ["normal, known variance" => normal_model(y),
              "normal–inverse-gamma" => nig_model(y, ones(30, 1)),
              "normal–inverse-gamma regression" => nig_model(yreg, X)]
    # Over 200 replications with 5000 draws, the sd of the error is below 0.004 for all three.
    @testset "$name" for (name, model) in models
        draws = model.posteriordraws(rng, 5000)
        estimate = bridgesampling(rng, draws, model.logposterior)
        @test estimate.converged
        @test estimate.logmarglik ≈ model.logmarglik atol = 0.02
        @test length(estimate.l₁) == length(estimate.l₂) == 2500
        @test abs(estimate.logmarglik - model.logmarglik) < 5 * estimate.nse
        @test bridgesampling(rng, draws, model.logposterior; ess = false).logmarglik ≈
              model.logmarglik atol = 0.02
        unsplit = bridgesampling(rng, draws, model.logposterior; split = false)
        @test length(unsplit.l₁) == 5000
        @test unsplit.logmarglik ≈ model.logmarglik atol = 0.02
        @test length(bridgesampling(rng, draws, model.logposterior; nproposal = 2000).l₂) == 2000
    end
end

@testset "estimate" begin
    model = normal_model([0.3, -1.2, 0.8, 2.0])
    draws = model.posteriordraws(Xoshiro(4), 1000)
    estimate = bridgesampling(Xoshiro(5), draws, model.logposterior)
    @test bridgesampling(Xoshiro(5), draws, model.logposterior).logmarglik == estimate.logmarglik
    @test estimate.proposal isa MvNormal
    @test estimate.iterations ≥ 1
    @test bridgesampling(draws, model.logposterior) isa BridgeEstimate
    @test estimate.nse > 0
    @test sprint(show, estimate) ==
          "BridgeEstimate(log marginal likelihood = $(round(estimate.logmarglik; digits = 3)), " *
          "NSE = $(round(estimate.nse; sigdigits = 2)))"
end

@testset "errors and warnings" begin
    model = normal_model([0.3, -1.2, 0.8, 2.0])
    draws = model.posteriordraws(Xoshiro(6), 1000)
    @test_throws ArgumentError bridgesampling(draws[1:3, :], model.logposterior)
    @test_throws ArgumentError bridgesampling(draws[1:1, :], model.logposterior; split = false)
    @test_throws ArgumentError bridgesampling(draws, model.logposterior; nproposal = 1)
    @test_throws DomainError bridgesampling(draws, θ -> θ[1] > 0 ? -Inf : 0.0)
    @test_throws DomainError bridgesampling(draws, θ -> NaN)
    estimate = @test_logs (:warn, r"did not converge") bridgesampling(draws, model.logposterior;
        maxiter = 1)
    @test !estimate.converged
    @test estimate.iterations == 1
end

@testset "split" begin
    draws = reshape(collect(1.0:7.0), 7, 1)
    fit, bridge = MargLikeBridgeSampling.splitdraws(draws, true)
    @test vec(fit) == 1:3 && vec(bridge) == 4:7
    @test MargLikeBridgeSampling.splitdraws(draws, false) == (draws, draws)
end
