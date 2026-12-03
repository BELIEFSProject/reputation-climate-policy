"Log odds, clean capacity, cumulative emissions and discounted welfare and government payoff."
struct MarkovState{T} <: SA.FieldVector{5, T}
    m::T
    xᶜ::T
    emissions::T
    welfare::T
    payoff::T
end

SA.similar_type(::Type{<:MarkovState}, ::Type{T}, ::SA.Size{(5,)}) where T = MarkovState{T}

struct MarkovParameters{M, G, A, P, T}
    model::M
    grid::G
    aᶜ::A
    q::P
    vᵈ::P
    vᶜ::P
    ratio::P
    government::T
end

markovpoint(state, ::LogitGrid, t) = (state.m, state.xᶜ, t)
markovpoint(state, ::NonCommittedGrid, t) = (logistic(state.m), state.xᶜ, t)

"Firms use the public posterior and expected levy under either true government type."
function markovallocation(state, parameters, t)
    @unpack model, aᶜ, q, vᵈ, vᶜ, ratio = parameters
    point = markovpoint(state, parameters.grid, t)
    noncommittedtaxallocation(model, logistic(state.m), state.xᶜ, vᵈ(point), vᶜ(point), q(point), aᶜ(t), ratio(point))
end

markovdrift(::Val{:noncommitted}, σm) = -σm^2 / 2
markovdrift(::Val{:committed}, σm) = σm^2 / 2
markovlevy(::Val{:noncommitted}, allocation) = allocation.τⁿᶜ
markovlevy(::Val{:committed}, allocation) = allocation.τᶜ

"Physical dynamics conditional on the true type; no finite-difference numerical diffusion."
function markovdrift(state, parameters, t)
    @unpack model, government = parameters
    allocation = markovallocation(state, parameters, t)
    a = allocation.allocation
    σm = model.signal.ϵ / model.signal.σ * (allocation.τᶜ - allocation.τⁿᶜ)
    discount = exp(-model.household.r * t)
    payoff = governmentpayoff(a.welfare, markovlevy(government, allocation), model.government)
    MarkovState(markovdrift(government, σm), a.investment, a.e, discount * a.welfare, discount * payoff)
end

function markovdiffusion(state, parameters, t)
    allocation = markovallocation(state, parameters, t)
    σm = parameters.model.signal.ϵ / parameters.model.signal.σ * (allocation.τᶜ - allocation.τⁿᶜ)
    # Only the belief equation is exposed to Brownian noise.
    MarkovState(σm, zero(σm), zero(σm), zero(σm), zero(σm))
end

"Stop at the finite policy domain; its logit endpoints are not absorbing economic beliefs."
function markovboundary(state, t, integrator)
    grid = integrator.p.grid
    coordinate = first(markovpoint(state, grid, t))
    nodes = beliefnodes(grid)
    min(coordinate - first(nodes), last(nodes) - coordinate, state.xᶜ - first(grid.xᶜ), last(grid.xᶜ) - state.xᶜ)
end
