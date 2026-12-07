"""
    Proposal

The supertype of proposal specifications. A proposal is fitted to posterior draws with
[`fitproposal`](@ref), which returns a distribution with `rand` and `logpdf`.
"""
abstract type Proposal end

"""
    NormalProposal()

A multivariate normal proposal with the mean and covariance of the posterior draws.
"""
struct NormalProposal <: Proposal end

"""
    fitproposal(proposal::Proposal, draws::AbstractMatrix) -> distribution

Fit `proposal` to `draws`, an `ndraws × d` matrix with one draw per row.
"""
function fitproposal(::NormalProposal, draws::AbstractMatrix)
    return MvNormal(vec(mean(draws; dims = 1)), Symmetric(cov(draws)))
end
