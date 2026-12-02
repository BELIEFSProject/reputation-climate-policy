struct NonCommittedGrid{T, TP <: AbstractVector{T}, TX <: AbstractVector{T}}
    φ::TP
    xᶜ::TX
end

Base.size(grid::NonCommittedGrid) = (length(grid.φ), length(grid.xᶜ))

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

"One implicit backward calendar-time step, with the next normalised values held fixed."
struct NonCommittedTimeParameters{P, A, T}
    parameters::P
    next::A
    Δt::T
end

"Physical columns (q,vᵈ,vᶜ,u,τⁿᶜ/τᶜ) on each calendar-time slice."
struct NonCommittedTransition{M, G, TT, A, V, S, R, D, I, C, E}
    model::M
    grid::G
    t::TT
    aᶜ::A
    values::V
    scale::S
    residuals::R
    gain::D
    upperinvestment::D
    iterations::I
    retcodes::C
    terminal::E
end
