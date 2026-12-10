abstract type AbstractNonCommittedGrid end
abstract type AbstractLogitGrid <: AbstractNonCommittedGrid end

struct NonCommittedGrid{T, TP <: AbstractVector{T}, TX <: AbstractVector{T}} <: AbstractNonCommittedGrid
    φ::TP
    xᶜ::TX
end

"Uniform log-odds and capacity grid; outer rows match the known-type continuations."
struct LogitGrid{T, TM <: AbstractVector{T}, TX <: AbstractVector{T}} <: AbstractLogitGrid
    m::TM
    xᶜ::TX
end

"Uniform log odds, clean capacity and the physical carbon nodes at the initial date."
struct CarbonGrid{TM <: AbstractVector, TX <: AbstractVector, TS <: AbstractVector} <: AbstractLogitGrid
    m::TM
    xᶜ::TX
    sᶜ::TS
end

beliefnodes(grid::NonCommittedGrid) = grid.φ
beliefnodes(grid::AbstractLogitGrid) = grid.m
beliefname(::NonCommittedGrid) = "φ"
beliefname(::AbstractLogitGrid) = "m"
Base.size(grid::AbstractNonCommittedGrid) = (length(beliefnodes(grid)), length(grid.xᶜ))
Base.size(grid::CarbonGrid) = (length(grid.m), length(grid.xᶜ), length(grid.sᶜ))
carbonspeed(model, grid::CarbonGrid) = model.dirty.η * model.dirty.kᵈ / (last(grid.sᶜ) - first(grid.sᶜ))

function logistic(m)
    if m < zero(m)
        weight = exp(m)
        return weight / (one(m) + weight)
    end
    inv(one(m) + exp(-m))
end

belief(grid::NonCommittedGrid, i) = grid.φ[i]
belief(grid::AbstractLogitGrid, i) = logistic(grid.m[i])
allocationbelief(grid::NonCommittedGrid, i) = belief(grid, i)

"Outer logit rows match known-type continuations; interior allocations use the finite posterior."
function allocationbelief(grid::AbstractLogitGrid, i)
    i == 1 && return zero(eltype(grid.m))
    i == length(grid.m) && return one(eltype(grid.m))
    belief(grid, i)
end

"Stationary policy and values in physical carbon coordinates."
struct CarbonNonCommittedTail{G,V}
    grid::G
    values::V
end

"Physical columns (q,b,u,τⁿᶜ/τᶜ) at each calendar date, with m varying fastest."
struct CarbonNonCommittedTransition{M,G,TT,A,V,S,R,D,I,P,T}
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
    tail::P
    tailerror::T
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
    ∂u::Matrix{T} # Derivative in the grid coordinate: φ or m.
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

"One implicit valuation step, with the next normalised values held fixed."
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
