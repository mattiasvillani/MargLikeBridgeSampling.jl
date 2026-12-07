using MargLikeBridgeSampling
using Distributions, LinearAlgebra, Random, SpecialFunctions, Statistics
using Test

include("testhelpers.jl")

@testset "MargLikeBridgeSampling.jl" begin
    include("test_proposals.jl")
    include("test_bridge.jl")
    include("test_nse.jl")
end
