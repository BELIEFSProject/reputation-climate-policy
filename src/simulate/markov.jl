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

struct CarbonMarkovParameters{M,G,A,P,T,K}
    model::M
    grid::G
    aᶜ::A
    q::P
    b::P
    ratio::P
    deadline::T
    government::K
end

markovpoint(state, ::LogitGrid, t) = (state.m, state.xᶜ, t)
markovpoint(state, ::NonCommittedGrid, t) = (logistic(state.m), state.xᶜ, t)

function markovpoint(state, parameters::CarbonMarkovParameters, t)
    model, grid = parameters.model, parameters.grid
    # Interpolate in the initial coordinates of the moving carbon grid.
    s₀ = first(grid.sᶜ)
    sᶜ = s₀ + (model.climate.sᶜ₀ - s₀ + state.emissions) / (1 + t * carbonspeed(model, grid))
    state.m, state.xᶜ, sᶜ, t
end

"Firms use the public posterior and expected levy under either true government type."
function markovallocation(state, parameters::MarkovParameters, t)
    @unpack model, aᶜ, q, vᵈ, vᶜ, ratio = parameters
    point = markovpoint(state, parameters.grid, t)
    noncommittedtaxallocation(model, logistic(state.m), state.xᶜ, vᵈ(point), vᶜ(point), q(point), aᶜ(t), ratio(point))
end

function markovallocation(state, parameters::CarbonMarkovParameters, t)
    model = parameters.model
    point = markovpoint(state, parameters, t)
    q, b = parameters.q(point), parameters.b(point)
    sᶜ = model.climate.sᶜ₀ + state.emissions
    if t >= parameters.deadline
        return noncommittedtaxallocation(model, logistic(state.m), state.xᶜ, q, b, sᶜ, zero(t), one(t))
    end
    noncommittedtaxallocation(model, logistic(state.m), state.xᶜ, q, b, sᶜ, parameters.aᶜ(t), parameters.ratio(point))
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
markovboundary(state, t, integrator) = markovboundary(state, t, integrator.p)

function markovboundary(state, t, parameters::MarkovParameters)
    grid = parameters.grid
    coordinate = first(markovpoint(state, grid, t))
    nodes = beliefnodes(grid)
    min(coordinate - first(nodes), last(nodes) - coordinate, state.xᶜ - first(grid.xᶜ), last(grid.xᶜ) - state.xᶜ)
end

function markovboundary(state, t, parameters::CarbonMarkovParameters)
    grid = parameters.grid
    m, xᶜ, sᶜ, _ = markovpoint(state, parameters, t)
    min(m - first(grid.m), last(grid.m) - m, last(grid.xᶜ) - xᶜ, last(grid.sᶜ) - sᶜ)
end

function markovsource(options, calibration)
    get(options, :source) do
        model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
        deadlinefilename("noncommitted", model, calibration.kᵈ * calibration.initialcleanratio, scriptdatebounds(options))
    end
end

function loadmarkov(source, government)
    isfile(source) || error("Non-committed equilibrium not found: $(source). Run scripts/solve/noncommitted.jl with the same calibration and deadline.")
    model = loadmodel(source)
    JLD2.jldopen(source, "r") do file
        t = file["solution/time"]
        markovparameters(file, model, t, government), t
    end
end

function markovparameters(file, model::FlowModel, t, government)
    nodes, xᶜ = file["solution/coordinate"], file["solution/xᶜ"]
    grid = file["problem/beliefcoordinate"] == "m" ? LogitGrid(nodes, xᶜ) : NonCommittedGrid(nodes, xᶜ)
    aᶜ = FI.linear_interp(t, file["solution/announcement"])
    values = file["solution/values"]
    dimensions = (size(grid)..., length(t))
    q, vᵈ, vᶜ, ratio = map((1, 2, 3, 5)) do j
        FI.linear_interp((nodes, xᶜ, t), reshape(view(values, :, j, :), dimensions); extrap=FI.ClampExtrap())
    end
    MarkovParameters(model, grid, aᶜ, q, vᵈ, vᶜ, ratio, government)
end

function markovparameters(file, model::CumulativeModel, t, government)
    m, xᶜ, sᶜ = file["solution/coordinate"], file["solution/xᶜ"], file["solution/sᶜ"][:, 1]
    grid = CarbonGrid(m, xᶜ, sᶜ)
    aᶜ = FI.linear_interp(file["solution/announcementtime"], file["solution/announcementleft"])
    values = file["solution/values"]
    # The terminal u is independent of m, so the unconstrained left-limit levy is zero.
    # The common cap gives ratio one at the deadline itself.
    values[:, 4, end] .= 0
    dimensions = (size(grid)..., length(t))
    q, b, ratio = map((1, 2, 4)) do j
        FI.linear_interp((m, xᶜ, sᶜ, t), reshape(view(values, :, j, :), dimensions); extrap=FI.ClampExtrap())
    end
    CarbonMarkovParameters(model, grid, aᶜ, q, b, ratio, last(t), government)
end

markovparameters(p::MarkovParameters, government) = MarkovParameters(p.model, p.grid, p.aᶜ, p.q, p.vᵈ, p.vᶜ, p.ratio, government)
markovparameters(p::CarbonMarkovParameters, government) = CarbonMarkovParameters(p.model, p.grid, p.aᶜ, p.q, p.b, p.ratio, p.deadline, government)
