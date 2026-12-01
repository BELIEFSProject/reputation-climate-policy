struct NonCommittedGrid{T}
    φ::Vector{T}
    xᶜ::Vector{T}
end

function NonCommittedGrid(; beliefs=31, capacities=61, lower=0.05, upper=3.0)
    if !(beliefs >= 3 && capacities >= 3 && 0 <= lower < upper)
        throw(ArgumentError("Require at least three nodes in each direction and 0≤lower<upper."))
    end
    lower, upper = promote(float(lower), float(upper))
    NonCommittedGrid(collect(range(zero(lower), one(lower); length=beliefs)), collect(range(lower, upper; length=capacities)))
end

struct NonCommittedAllocation{T, A}
    allocation::A
    τᶜ::T
    τⁿᶜ::T
    σφ::T
    bφ::T
end

struct FullDepartureSolution{T, G, A}
    grid::G
    aᶜ::T
    q::Matrix{T}
    vᵈ::Matrix{T}
    vᶜ::Matrix{T}
    u::Matrix{T}
    allocations::Matrix{A}
    ∂φu::Matrix{T}
    gain::Matrix{T}
    residuals::SA.SVector{4, T}
    iterations::Int
end

# Keep the original result type available for the full-departure benchmark.
const NonCommittedEvaluation = FullDepartureSolution

struct NonCommittedSolution{T, E}
    aⁿᶜ::Matrix{T}
    evaluation::E
    complementarity::Matrix{T}
    regions::Matrix{Symbol}
    iterations::Int
end

"Stationary private values and policy equations; the singular mask is used only when κτ=0."
struct NonCommittedStationaryParameters{M, G, T, A, S}
    model::M
    grid::G
    aᶜ::T
    singular::A
    scale::S
end

struct NonCommittedStationarySolution{P, E, A, R, S}
    parameters::P
    evaluation::E
    ratio::A
    closure::A
    residuals::R
    regions::Matrix{Symbol}
    solution::S
    converged::Bool
end
