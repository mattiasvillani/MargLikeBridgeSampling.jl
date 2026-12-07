@testset "NormalProposal" begin
    rng = Xoshiro(1)
    draws = randn(rng, 10_000, 2) * [1.0 0.5; 0.0 2.0] .+ [1.0 -3.0]
    g = fitproposal(NormalProposal(), draws)
    @test g isa MvNormal
    @test mean(g) ≈ vec(mean(draws; dims = 1))
    @test cov(g) ≈ cov(draws)
    @test length(fitproposal(NormalProposal(), randn(rng, 100, 1))) == 1
end
