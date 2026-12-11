abstract type AbstractNonCommittedGrid end
abstract type AbstractLogitGrid <: AbstractNonCommittedGrid end

struct NonCommittedGrid{T, TP <: AbstractVector{T}, TX <: AbstractVector{T}} <: AbstractNonCommittedGrid
    φ::TP
    xᶜ::TX
end

"Uniform log-odds and capacity grid; outer rows match the known-type continuations."
struct LogitGrid{T, TM <: AbstractVector{T}, TX <: AbstractVector{T}} <: AbstractLogitGrid
    ℓ::TM
    xᶜ::TX
end

"Uniform log odds, clean capacity and the physical carbon nodes at the initial date."
struct CarbonGrid{TM <: AbstractVector, TX <: AbstractVector, TS <: AbstractVector} <: AbstractLogitGrid
    ℓ::TM
    xᶜ::TX
    m::TS
end

beliefnodes(grid::NonCommittedGrid) = grid.φ
beliefnodes(grid::AbstractLogitGrid) = grid.ℓ
beliefname(::NonCommittedGrid) = "φ"
beliefname(::AbstractLogitGrid) = "ℓ"
Base.size(grid::AbstractNonCommittedGrid) = (length(beliefnodes(grid)), length(grid.xᶜ))
Base.size(grid::CarbonGrid) = (length(grid.ℓ), length(grid.xᶜ), length(grid.m))
carbonspeed(model, grid::CarbonGrid) = model.dirty.η * model.dirty.kᵈ / (last(grid.m) - first(grid.m))

function logistic(ℓ)
    if ℓ < zero(ℓ)
        weight = exp(ℓ)
        return weight / (one(ℓ) + weight)
    end
    inv(one(ℓ) + exp(-ℓ))
end

belief(grid::NonCommittedGrid, i) = grid.φ[i]
belief(grid::AbstractLogitGrid, i) = logistic(grid.ℓ[i])
allocationbelief(grid::NonCommittedGrid, i) = belief(grid, i)

"Outer logit rows match known-type continuations; interior allocations use the finite posterior."
function allocationbelief(grid::AbstractLogitGrid, i)
    if i == 1
        return zero(eltype(grid.ℓ))
    end

    if i == length(grid.ℓ)
        return one(eltype(grid.ℓ))
    end

    belief(grid, i)
end

struct CarbonSliceDiagnostics{V,T}
    residual::V
    gain::T
    policygap::T
    upperinvestment::T
    interior::Int
    iterations::Int
end

"Stationary policy and values in physical carbon coordinates."
struct CarbonNonCommittedTail{G,V,D}
    grid::G
    values::V
    diagnostics::D
end

"Physical columns (q,b,u,τⁿᶜ/τᶜ) at each calendar date, with ℓ varying fastest."
struct CarbonNonCommittedTransition{M,G,TT,A,V,S,R,D,I,P,T}
    model::M
    grid::G
    t::TT
    aᶜ::A
    values::V
    scale::S
    residuals::R
    gain::D
    policygap::D
    upperinvestment::D
    interior::I
    iterations::I
    tail::P
    tailerror::T
    costs::D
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
    ∂u::Matrix{T} # Derivative in the grid coordinate: φ or ℓ.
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
