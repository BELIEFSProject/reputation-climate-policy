"Log odds, clean capacity, cumulative emissions and discounted welfare and government payoff."
struct MarkovState{T} <: SA.FieldVector{5, T}
    ℓ::T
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

struct CarbonMarkovParameters{M,G,A,P,T,C,K}
    model::M
    grid::G
    aᶜ::A
    q::P
    b::P
    ratio::P
    horizon::T
    tail::C
    government::K
end

markovpoint(state, ::LogitGrid, t) = (state.ℓ, state.xᶜ, t)
markovpoint(state, ::NonCommittedGrid, t) = (logistic(state.ℓ), state.xᶜ, t)

struct CarbonMarkovTail{G,P}
    grid::G
    q::P
    b::P
    ratio::P
end

function markovpoint(state, parameters::CarbonMarkovParameters, t)
    model, grid = parameters.model, parameters.grid
    # Interpolate in the initial coordinates of the moving carbon grid.
    s₀ = first(grid.m)
    m = s₀ + (model.climate.m₀ - s₀ + state.emissions) / (1 + t * carbonspeed(model, grid))
    state.ℓ, state.xᶜ, m, t
end

"Firms use the public posterior and expected levy under either true government type."
function markovallocation(state, parameters::MarkovParameters, t)
    @unpack model, aᶜ, q, vᵈ, vᶜ, ratio = parameters
    point = markovpoint(state, parameters.grid, t)
    fixedstocktaxallocation(model, logistic(state.ℓ), state.xᶜ, vᵈ(point), vᶜ(point), q(point), aᶜ(t), ratio(point))
end

function markovallocation(state, parameters::CarbonMarkovParameters, t)
    model = parameters.model
    m = model.climate.m₀ + state.emissions
    if t >= parameters.horizon
        point = (state.ℓ, state.xᶜ, m)
        tail = parameters.tail
        return carbonallocation(model, logistic(state.ℓ), state.xᶜ, tail.q(point), tail.b(point), m, parameters.aᶜ(t), tail.ratio(point))
    end
    point = markovpoint(state, parameters, t)
    carbonallocation(model, logistic(state.ℓ), state.xᶜ, parameters.q(point), parameters.b(point), m, parameters.aᶜ(t), parameters.ratio(point))
end

markovbeliefdrift(::Val{:noncommitted}, variance) = -variance / 2
markovbeliefdrift(::Val{:committed}, variance) = variance / 2
markovlevy(::Val{:noncommitted}, allocation) = allocation.τⁿᶜ
markovlevy(::Val{:committed}, allocation) = allocation.τᶜ

"Within-cell signal variance under rapid switching between announced regimes."
function markovbeliefvariance(allocation, signal)
    issuanceaverage(a -> (signal.ϵ / signal.σ * (a.τᶜ - a.τⁿᶜ))^2, allocation)
end

"Physical dynamics conditional on the true type; no finite-difference numerical diffusion."
function markovdrift(state, parameters, t)
    @unpack model, government = parameters
    allocation = markovallocation(state, parameters, t)
    variance = markovbeliefvariance(allocation, model.signal)
    investment, emissions, welfare, payoff = issuanceaverage(allocation) do stage
        a = stage.allocation
        SA.SVector(a.investment, a.e, a.welfare, governmentpayoff(a.welfare, markovlevy(government, stage), model.government))
    end
    discount = exp(-model.household.r * t)
    MarkovState(markovbeliefdrift(government, variance), investment, emissions, discount * welfare, discount * payoff)
end

function markovdiffusion(state, parameters, t)
    allocation = markovallocation(state, parameters, t)
    σℓ = sqrt(markovbeliefvariance(allocation, parameters.model.signal))
    # Only the belief equation is exposed to Brownian noise.
    MarkovState(σℓ, zero(σℓ), zero(σℓ), zero(σℓ), zero(σℓ))
end

"Stop at a physical grid boundary. The cumulative-carbon policy has known-type limits in log odds."
markovboundary(state, t, integrator) = markovboundary(state, t, integrator.p)

function markovboundary(state, t, parameters::MarkovParameters)
    grid = parameters.grid
    coordinate = first(markovpoint(state, grid, t))
    nodes = beliefnodes(grid)
    min(coordinate - first(nodes), last(nodes) - coordinate, state.xᶜ - first(grid.xᶜ), last(grid.xᶜ) - state.xᶜ)
end

function markovboundary(state, t, parameters::CarbonMarkovParameters)
    grid = parameters.grid
    _, xᶜ, m, _ = markovpoint(state, parameters, t)
    # Use physical carbon distances on each side so extending the grid at H does not create an exit.
    carbon = (last(grid.m) - m) * (1 + t * carbonspeed(parameters.model, grid))
    if t >= parameters.horizon
        carbon = last(parameters.tail.grid.m) - parameters.model.climate.m₀ - state.emissions
    end
    min(last(grid.xᶜ) - xᶜ, carbon)
end

markovstops(::MarkovParameters) = Float64[]
markovstops(parameters::CarbonMarkovParameters) = parameters.aᶜ.time[2:end]

function markovsource(options, calibration)
    get(options, :source) do
        model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
        noncommittedfilename(committedfilename(model, calibration.kᵈ * calibration.initialcleanratio))
    end
end

function loadmarkov(source, government)
    if !isfile(source)
        error("Non-committed equilibrium not found: $(source). Run scripts/solve/noncommitted.jl with the same calibration.")
    end

    model = loadmodel(source)
    JLD2.jldopen(source, "r") do file
        t = file["solution/time"]
        horizon = haskey(file, "problem/simulationhorizon") ? file["problem/simulationhorizon"] : last(t)
        parameters = haskey(file, "solution/m") ? markovparameters(file, model, t, government) : fixedstockmarkov(file, model, t, government)
        parameters, horizon
    end
end

function fixedstockmarkov(file, model, t, government)
    nodes, xᶜ = file["solution/coordinate"], file["solution/xᶜ"]
    grid = file["problem/beliefcoordinate"] == "ℓ" ? LogitGrid(nodes, xᶜ) : NonCommittedGrid(nodes, xᶜ)
    aᶜ = FI.linear_interp(t, file["solution/announcement"])
    values = file["solution/values"]
    dimensions = (size(grid)..., length(t))
    q, vᵈ, vᶜ, ratio = map((1, 2, 3, 5)) do j
        FI.linear_interp((nodes, xᶜ, t), reshape(view(values, :, j, :), dimensions); extrap=FI.ClampExtrap())
    end
    MarkovParameters(model, grid, aᶜ, q, vᵈ, vᶜ, ratio, government)
end

function markovparameters(file, model::CumulativeModel, t, government)
    if !haskey(file, "solution/tail/values")
        error("Expected a cumulative-carbon equilibrium from scripts/solve/noncommitted.jl.")
    end

    ℓ, xᶜ, m = file["solution/coordinate"], file["solution/xᶜ"], file["solution/m"][:, 1]
    grid = CarbonGrid(ℓ, xᶜ, m)
    time = file["solution/announcementtime"]
    aᶜ = if haskey(file, "solution/announcementshare")
        IssuanceAnnouncement(time, IssuanceMix.(file["solution/announcementlow"], file["solution/announcementhigh"], file["solution/announcementshare"]))
    else
        IssuanceAnnouncement(time, file["solution/announcementrates"])
    end
    values = file["solution/values"]
    dimensions = (size(grid)..., length(t))
    q, b, ratio = map((1, 2, 4)) do j
        FI.linear_interp((ℓ, xᶜ, m, t), reshape(view(values, :, j, :), dimensions); extrap=FI.ClampExtrap())
    end
    tailgrid = CarbonGrid(ℓ, xᶜ, file["solution/tail/m"])
    tailvalues = file["solution/tail/values"]
    tails = map((1, 2, 4)) do j
        FI.linear_interp((ℓ, xᶜ, tailgrid.m), reshape(view(tailvalues, :, j), size(tailgrid)); extrap=FI.ClampExtrap())
    end
    CarbonMarkovParameters(model, grid, aᶜ, q, b, ratio, last(t), CarbonMarkovTail(tailgrid, tails...), government)
end

markovparameters(p::MarkovParameters, government) = MarkovParameters(p.model, p.grid, p.aᶜ, p.q, p.vᵈ, p.vᶜ, p.ratio, government)
markovparameters(p::CarbonMarkovParameters, government) = CarbonMarkovParameters(p.model, p.grid, p.aᶜ, p.q, p.b, p.ratio, p.horizon, p.tail, government)
