"Cumulative-carbon BVP; nodes and weights integrate discounted damages along the constant private tail."
struct CumulativeCommittedParameters{M, T, Q, W} <: AbstractCommittedParameters
    model::M
    xᶜ₀::T
    nodes::Q
    weights::W
end

convergencevariables(::CumulativeCommittedParameters) = (1, 2, 3, 4, 5, 10)
# The imposed post-terminal policy may jump; its left-hand private drift need not vanish.
horizonconverged(::CumulativeCommittedParameters, change, drift, tolerance) = change <= tolerance

"Discounted retained output and its derivatives in initial carbon and constant emissions, using Gauss–Laguerre quadrature."
function carboncontinuation(sᶜ, e, r, climate::CumulativeClimate, nodes, weights)
    value, ∂sᶜ, ∂e = zero(sᶜ + e + r), zero(sᶜ + e + r), zero(sᶜ + e + r)
    @inbounds for i in eachindex(nodes, weights)
        t = nodes[i] / r
        carbon = sᶜ + e * t
        retained = weights[i] * exp(-climate.γ * (climate.β * carbon)^2 / 2) / r
        marginal = -climate.γ * climate.β^2 * carbon * retained
        value += retained
        ∂sᶜ += marginal
        ∂e += t * marginal
    end
    SA.SVector(value, ∂sᶜ, ∂e)
end

"Private allocations remain constant; carbon and its welfare consequences continue evolving after the terminal date."
function cumulativetail(parameters::CumulativeCommittedParameters, xᶜ, vᵈ, q, sᶜ)
    model = parameters.model
    r = model.household.r
    allocation, ∂f, ∂g, ∂τ, ∂e, ∂y = committedtail(model, xᶜ, vᵈ, q, sᶜ)
    retained = exp(-model.climate.γ * (model.climate.β * sᶜ)^2 / 2)
    integral = carboncontinuation(sᶜ, allocation.e, r, model.climate, parameters.nodes, parameters.weights)
    cost = retained * allocation.y - allocation.payoff
    value = allocation.y * integral[1] - cost / r
    gradient = integral[1] * ∂y + allocation.y * integral[3] * ∂e - (retained * ∂y / r - ∂g)
    allocation, ∂f, gradient, ∂τ, ∂e, value, allocation.y * integral[2]
end

"Order: (xᶜ,q,vᵈ,vᶜ,sᶜ,λxᶜ,λq,λvᵈ,λvᶜ,λsᶜ); carbon has no depreciation or independent noise."
function dynamics(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters, t)
    model = parameters.model
    r = model.household.r
    state = committedstate(u)
    (; sᶜ, λsᶜ) = state
    allocation, ∂w, ∂p, ∂π, ∂e = committedpolicy(model, u)
    private = committedstate(committedprivatedynamics(model, state, allocation, ∂w, ∂p, ∂π, ∂e, λsᶜ))
    λ̇sᶜ = r * λsᶜ + allocation.y * last(damages(allocation.e, sᶜ, model.climate))
    cumulativecommittedstate(; xᶜ = private.xᶜ, q = private.q, vᵈ = private.vᵈ, vᶜ = private.vᶜ, sᶜ = allocation.e, λxᶜ = private.λxᶜ, λq = private.λq, λvᵈ = private.λvᵈ, λvᶜ = private.λvᶜ, λsᶜ = λ̇sᶜ)
end

function initialboundary(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters)
    state = committedstate(u)
    SA.SVector(state.xᶜ - parameters.xᶜ₀, state.sᶜ - parameters.model.climate.sᶜ₀, state.λq, state.λvᵈ, state.λvᶜ)
end

"Match the continuation derivatives, including the free terminal carbon stock, with the private stationarity constraints."
function terminalboundary(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters, scale::AbstractVector)
    model = parameters.model
    state = committedstate(u)
    allocation, ∂f, ∂g, ∂τ, ∂a, value, ∂sᶜ = cumulativetail(parameters, state.xᶜ, state.vᵈ, state.q, state.sᶜ)
    policy = committedterminalpolicy(model, allocation, ∂τ, ∂a)
    scales = committedterminalscales(u, scale)
    private = committedterminalcomplementarity(model, state, allocation, ∂f, ∂g, policy; qscale = scales.q, dirtyvaluescale = scales.dirtyvalue, cleanvaluescale = scales.cleanvalue, qmultiplierscale = scales.qmultiplier, valuationcostatescale = scales.valuationcostate)
    SA.SVector(private..., (state.λsᶜ - ∂sᶜ) / scale[10])
end

terminalboundary(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters) = terminalboundary(u, parameters, SA.SVector(1., 1., 1., 1., 1., 1., 1., 1., 1., 1.))

function committedscale(parameters::CumulativeCommittedParameters, reference::CommittedAllocation)
    model = parameters.model
    r, dirty, clean = model.household.r, model.dirty, model.clean
    xscale, qscale = max(parameters.xᶜ₀, dirty.kᵈ), clean.c
    vscale, vcscale = dirty.γᵈ * dirty.kᵈ^2 / (2r), qscale * xscale
    carbon = max(model.climate.sᶜ₀, inv(model.climate.β))
    welfare = reference.y / r
    SA.SVector(xscale, qscale, vscale, vcscale, carbon, welfare / xscale, welfare / qscale, welfare / vscale, welfare / vcscale, welfare / carbon)
end

function committedguess(parameters::CumulativeCommittedParameters, reference::CommittedAllocation, horizon)
    model, xᶜ₀ = parameters.model, parameters.xᶜ₀
    increase = max(reference.xᶜ - xᶜ₀, 0.)
    ratio = (1 - model.bank.κᶜ) * model.bank.θᶜ / ((1 - model.bank.κᵈ) * model.bank.θ)
    return @closure s -> begin
        xᶜ = xᶜ₀ + increase * s * (2 - s)
        q = model.clean.c + 2 * model.clean.ξ * increase * (1 - s) / horizon
        sᶜ = model.climate.sᶜ₀ + horizon * reference.e * s
        integrand = Base.Fix2(committedoption, (model.household.r, model.clean.ξ, increase, s, horizon))
        option, _ = QuadGK.quadgk(integrand, 0., horizon * (1 - s); atol = 1e-12)
        _, _, ∂g, _, _, _, ∂sᶜ = cumulativetail(parameters, reference.xᶜ, reference.vᵈ, reference.q, sᶜ)
        λvᵈ = s * ∂g[2]
        λvᶜ = ratio * λvᵈ
        cumulativecommittedstate(; xᶜ, q, vᵈ = reference.vᵈ, vᶜ = q * xᶜ + option, sᶜ, λxᶜ = ∂g[1] - q * λvᶜ, λq = s * ∂g[3] - xᶜ * λvᶜ, λvᵈ, λvᶜ, λsᶜ = ∂sᶜ)
    end
end

"Keep the earlier calendar path and stretch its final half smoothly, rather than seeding an interval exactly at q=c."
function committedguess(s, (solution, scale, horizon), parameters::CumulativeCommittedParameters)
    previous = solution.prob.p.horizon
    t, anchor = s * horizon, previous / 2
    if t <= anchor
        return SA.SVector{10}(solution(t / previous)) .* scale
    end
    span, distance = horizon - anchor, previous - anchor
    weight = (t - anchor) / span
    mapped = anchor + span * weight + 2 * (distance - span) * weight^2 + (span - distance) * weight^3
    speed = 1 + 4 * (distance / span - 1) * weight + 3 * (1 - distance / span) * weight^2
    u = SA.SVector{10}(solution(mapped / previous)) .* scale
    state = committedstate(u)
    terminal = SA.SVector{10}(solution(1.)) .* scale
    tail = committedtailallocation(terminal, parameters)
    carbon = state.sᶜ + tail.e * (t - mapped)
    q = state.q > parameters.model.clean.c ? parameters.model.clean.c + speed * (state.q - parameters.model.clean.c) : state.q
    oldintegral = carboncontinuation(state.sᶜ, tail.e, parameters.model.household.r, parameters.model.climate, parameters.nodes, parameters.weights)
    integral = carboncontinuation(carbon, tail.e, parameters.model.household.r, parameters.model.climate, parameters.nodes, parameters.weights)
    λsᶜ = state.λsᶜ + weight * tail.y * (integral[2] - oldintegral[2])
    cumulativecommittedstate(; xᶜ = state.xᶜ, q, vᵈ = state.vᵈ, vᶜ = state.vᶜ, sᶜ = carbon, λxᶜ = state.λxᶜ, λq = state.λq, λvᵈ = state.λvᵈ, λvᶜ = state.λvᶜ, λsᶜ)
end

function savecommittedtail!(file, terminal, parameters::CumulativeCommittedParameters)
    state = committedstate(terminal)
    file["problem/tail"] = "Constant private allocation and issuance; cumulative carbon and damages continue to evolve"
    file["problem/boundary"] = "Predetermined initial capacity and carbon; stationary private values; complementary investment and issuance bounds; carbon continuation derivative"
    file["problem/climatemodel"] = "Dietz–Venmans without temperature delay; welfare damages only"
    file["problem/sᶜ₀"] = parameters.model.climate.sᶜ₀
    file["problem/tailquadrature/nodes"] = parameters.nodes
    file["problem/tailquadrature/weights"] = parameters.weights
    file["solution/order"] = ["xᶜ", "q", "vᵈ", "vᶜ", "sᶜ", "λxᶜ", "λq", "λvᵈ", "λvᶜ", "λsᶜ"]
    file["solution/tail/value"] = terminalvalue(terminal, parameters)
    file["solution/tail/sᶜ"] = state.sᶜ
    file["solution/tail/λsᶜ"] = state.λsᶜ
    nothing
end

function committedtailallocation(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters)
    state = committedstate(u)
    first(committedtail(parameters.model, state.xᶜ, state.vᵈ, state.q, state.sᶜ))
end

function terminalvalue(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters)
    state = committedstate(u)
    cumulativetail(parameters, state.xᶜ, state.vᵈ, state.q, state.sᶜ)[6]
end

function solvecommitted(parameters::CumulativeCommittedParameters, reference::CommittedAllocation, horizon; kwargs...)
    solvecommitted(parameters, committedguess(parameters, reference, horizon), committedscale(parameters, reference), horizon; kwargs...)
end

function solvecommitted(parameters::CumulativeCommittedParameters, reference::CommittedAllocation, horizon, step; kwargs...)
    solvecommitted(parameters, committedguess(parameters, reference, horizon), committedscale(parameters, reference), horizon, step; kwargs...)
end

carbonindices(::CumulativeCommittedParameters) = (5, 10)
carbonindices(::AbstractCollateralCommittedParameters) = (4, 8)

function committedcarbonflows(s, (solution, scale, parameters))
    horizon, r = solution.prob.p.horizon, parameters.model.household.r
    stock, _ = carbonindices(parameters)
    u = SA.SVector{length(scale)}(solution(s)) .* scale
    allocation = first(committedpolicy(parameters, u))
    marginal = allocation.y * last(damages(allocation.e, u[stock], parameters.model.climate))
    horizon * SA.SVector(allocation.e, exp(-r * horizon * s) * marginal)
end

"Independent cumulative-emissions balance and discounted marginal-damage valuation of the carbon costate."
function committedcarbonbalance(solution, scale, parameters::Union{CumulativeCommittedParameters,AbstractCollateralCommittedParameters}; tolerance = 1e-7, maxevals = 10_000)
    integrand = Base.Fix2(committedcarbonflows, (solution, scale, parameters))
    integral = SA.SVector(0., 0.)
    for j in 1:(length(solution.t) - 1)
        value, quadratureerror = QuadGK.quadgk(integrand, solution.t[j], solution.t[j + 1]; atol = tolerance, rtol = tolerance, maxevals)
        if quadratureerror > max(tolerance, tolerance * LA.norm(value))
            error("Carbon cash-flow quadrature failed on interval $(j).")
        end
        integral += value
    end
    stock, costate = carbonindices(parameters)
    initial = SA.SVector{length(scale)}(solution(0.)) .* scale
    terminal = SA.SVector{length(scale)}(solution(1.)) .* scale
    discount = exp(-parameters.model.household.r * solution.prob.p.horizon)
    SA.SVector((terminal[stock] - initial[stock] - integral[1]) / scale[stock], (initial[costate] - discount * terminal[costate] + integral[2]) / scale[costate])
end

const CollateralState{T} = SA.SVector{8, T}

function collateralallocation(model, xᶜ, q, b, sᶜ, a)
    production, xᵈ, τ = clearenergy(model, xᶜ, b, pᵈ -> permitprice(a, pᵈ, model.dirty))
    h = dirtyabatement(τ, xᵈ, model.dirty)
    collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, a, cleaninvestment(q, model.clean), h, sᶜ)
end

function collateralallocation(model::GeneralEquilibriumModel{H,F,E,D}, xᶜ, q, b, sᶜ, a) where {H,F,E,D<:UnabatedDirtyEnergy}
    if iszero(a)
        production = energyallocation(model, 0., xᶜ, b)
        pᵈ = production.p * first(energymarginals(0., xᶜ, model.energy))
        return collateralallocationat(model, xᶜ, b, q, production, 0., permitprice(a, pᵈ, model.dirty), a, cleaninvestment(q, model.clean), 0., sᶜ)
    end
    production, xᵈ, τ = clearenergy(model, xᶜ, b, pᵈ -> permitprice(a, pᵈ, model.dirty))
    collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, a, cleaninvestment(q, model.clean), 0., sᶜ)
end

issuancelower(energy, dirty, upper) = zero(upper)
issuancelower(::CESEnergy, ::UnabatedDirtyEnergy, upper) = sqrt(eps(one(upper))) * upper

function collateralprofit(model, allocation)
    wd, wc = collateralweights(model.bank)
    wd * allocation.profit + wc * cleanprofit(allocation.pᶜ, allocation.xᶜ, allocation.investment, model.clean)
end

function collateraldrift(model, a)
    r = model.household.r
    SA.SVector(a.investment, r * a.q - a.pᶜ, r * a.b - collateralprofit(model, a))
end

function collateralprofitgradient(model, allocation, ∂p, ∂π)
    wd, wc = collateralweights(model.bank)
    wd * ∂π + wc * (allocation.xᶜ * ∂p + SA.SVector(allocation.pᶜ, 0., 0.))
end

function collateralhamiltonian(model, allocation, u::CollateralState)
    allocation.payoff - u[6] * allocation.pᶜ - u[7] * collateralprofit(model, allocation) + u[8] * allocation.e
end

"Sample issuance and refine sampled local peaks to diagnose gains across regimes."
function collateralpolicygain(model, u::CollateralState, allocation, points)
    xᶜ, q, b, sᶜ = u
    untaxed = untaxedcollateralallocation(model, xᶜ, q, b, sᶜ)
    upper = model.dirty.η * untaxed.xᵈ
    objective = a -> -collateralhamiltonian(model, collateralallocation(model, xᶜ, q, b, sᶜ, a), u)
    grid = range(0., upper; length=points)
    values = map(objective, grid)
    best = min(minimum(values), -collateralhamiltonian(model, untaxed, u))
    for j in 2:(points - 1)
        if values[j] <= min(values[j - 1], values[j + 1])
            candidate = Optim.optimize(objective, grid[j - 1], grid[j + 1], Optim.Brent())
            best = min(best, Optim.minimum(candidate))
        end
    end
    max(0., -best - collateralhamiltonian(model, allocation, u))
end

function collateralissuancederivative(a, (model, u))
    xᶜ, q, b, sᶜ, λxᶜ, λq, λb, λsᶜ = u
    allocation = collateralallocation(model, xᶜ, q, b, sᶜ, a)
    ∂g, ∂p, ∂π, ∂e = collateralderivatives(model, allocation, sᶜ)
    wd, wc = collateralweights(model.bank)
    ∂g[3] - λq * ∂p[3] - λb * (wd * ∂π[3] + wc * xᶜ * ∂p[3]) + λsᶜ * ∂e[3]
end

function collateralpolicy(model, u::CollateralState)
    xᶜ, q, b, sᶜ = u
    untaxed = untaxedcollateralallocation(model, xᶜ, q, b, sᶜ)
    upper = model.dirty.η * untaxed.xᵈ
    derivative = Base.Fix2(collateralissuancederivative, (model, u))
    a = issuanceroot(derivative, issuancelower(model.energy, model.dirty, upper), upper)
    allocation = collateralallocation(model, xᶜ, q, b, sᶜ, a)
    abated = collateralallocation(model, xᶜ, q, b, sᶜ, 0.)
    if collateralhamiltonian(model, abated, u) > collateralhamiltonian(model, allocation, u)
        allocation = abated
    end
    if collateralhamiltonian(model, untaxed, u) >= collateralhamiltonian(model, allocation, u)
        allocation = untaxed
    end
    allocation, collateralderivatives(model, allocation, sᶜ)...
end

committedpolicy(parameters::AbstractCollateralCommittedParameters, u::CollateralState) = collateralpolicy(parameters.model, u)

"Physical order: (xᶜ,q,b,sᶜ,λxᶜ,λq,λb,λsᶜ)."
function dynamics(u::CollateralState, parameters::AbstractCollateralCommittedParameters, t)
    model = parameters.model
    r, clean = model.household.r, model.clean
    xᶜ, q, b, sᶜ, λxᶜ, λq, λb, λsᶜ = u
    allocation, ∂g, ∂p, ∂π, ∂e = collateralpolicy(model, u)
    _, wc = collateralweights(model.bank)
    ∂Π = collateralprofitgradient(model, allocation, ∂p, ∂π)
    ∂H = ∂g - λq * ∂p - λb * ∂Π + λsᶜ * ∂e
    λ̇q = q > clean.c ? ((1 - wc * λb) * q - λxᶜ) / clean.ξ : 0.
    λ̇sᶜ = r * λsᶜ + allocation.y * last(damages(allocation.e, sᶜ, model.climate))
    SA.SVector(collateraldrift(model, allocation)..., allocation.e, r * λxᶜ - ∂H[1], λ̇q, -∂H[2], λ̇sᶜ)
end

function initialboundary(u::CollateralState, parameters::AbstractCollateralCommittedParameters)
    SA.SVector(u[1] - parameters.xᶜ₀, u[4] - parameters.model.climate.sᶜ₀, u[6], u[7])
end

function collateraltail(parameters::CollateralCommittedParameters, u::CollateralState, ::FreeIssuanceTail)
    model = parameters.model
    xᶜ, q, b, sᶜ = u
    allocation, ∂pᵈ, _, ∂y, ∂g, ∂τ, ∂e = stationarytail(model, xᶜ, b, q, sᶜ)
    r = model.household.r
    integral, ∂s, ∂emissions = carboncontinuation(sᶜ, allocation.e, r, model.climate, parameters.nodes, parameters.weights)
    retained = 1 - d(sᶜ, model.climate)
    value = allocation.payoff / r + allocation.y * (integral - retained / r)
    ∂value = ∂g / r + (integral - retained / r) * ∂y + allocation.y * ∂emissions * ∂e
    wd, wc = collateralweights(model.bank)
    ∂πᵈ = allocation.xᵈ * ∂pᵈ - allocation.e * ∂τ
    ∂πᶜ = r * SA.SVector(q, 0., xᶜ)
    constraint = b - collateralprofit(model, allocation) / r
    ∂constraint = SA.SVector(0., 1., 0.) - (wd * ∂πᵈ + wc * ∂πᶜ) / r
    allocation, value, allocation.y * ∂s, constraint, ∂constraint, ∂value, ∂τ, ∂e
end

function collateraltail(parameters::CollateralCommittedParameters, u::CollateralState, ::ZeroIssuanceTail)
    model = parameters.model
    xᶜ, q, b, sᶜ = u
    allocation = collateralallocation(model, xᶜ, min(q, model.clean.c), b, sᶜ, 0.)
    isfinite(allocation.τ) || error("Zero issuance requires a finite levy in the stationary continuation. Enable direct abatement or use free terminal issuance.")
    ∂g, ∂p, ∂π, _ = collateralderivatives(model, allocation, sᶜ)
    r = model.household.r
    ∂Π = collateralprofitgradient(model, allocation, ∂p, ∂π)
    constraint = b - collateralprofit(model, allocation) / r
    ∂constraint = SA.SVector(-∂Π[1] / r, 1 - ∂Π[2] / r, 0.)
    ∂price = SA.SVector(∂p[1], ∂p[2], -r)
    ∂value = SA.SVector(∂g[1], ∂g[2], 0.) / r
    ∂s = -allocation.y * last(damages(allocation.e, sᶜ, model.climate)) / r
    allocation, allocation.payoff / r, ∂s, constraint, ∂constraint, ∂value, ∂price
end

collateraltail(parameters::CollateralCommittedParameters, u::CollateralState) = collateraltail(parameters, u, parameters.tail)

function terminalboundary(u::CollateralState, parameters::CollateralCommittedParameters, scale::AbstractVector)
    terminalboundary(u, parameters, scale, parameters.tail)
end

function terminalboundary(u::CollateralState, parameters::CollateralCommittedParameters, scale, ::FreeIssuanceTail)
    allocation, _, ∂s, constraint, ∂constraint, ∂value, ∂τ, ∂a = collateraltail(parameters, u)
    policy = committedterminalpolicy(parameters.model, allocation, ∂τ, ∂a)
    λ = SA.SVector(u[5], u[7], u[6])
    multipliers = hcat(∂constraint, policy.gradient, SA.SVector(0., 0., -1.)) \ (λ - ∂value)
    investmentgap = (parameters.model.clean.c - u[2]) / scale[2]
    policygap = policy.gap / policy.scale
    ψi = multipliers[3] / scale[6]
    ψa = multipliers[2] * policy.scale / (scale[1] * scale[5])
    SA.SVector(constraint / scale[3], hypot(investmentgap, ψi) - investmentgap - ψi, hypot(policygap, ψa) - policygap - ψa, (u[8] - ∂s) / scale[8])
end

function terminalboundary(u::CollateralState, parameters::CollateralCommittedParameters, scale, ::ZeroIssuanceTail)
    allocation, _, ∂s, constraint, ∂constraint, ∂value, ∂price = collateraltail(parameters, u)
    λ = SA.SVector(u[5], u[7], u[6])
    multipliers = hcat(∂constraint, ∂price, SA.SVector(0., 0., -1.)) \ (λ - ∂value)
    r = parameters.model.household.r
    gap, ψi = (parameters.model.clean.c - u[2]) / scale[2], multipliers[3] / scale[6]
    SA.SVector(constraint / scale[3], (allocation.pᶜ - r * u[2]) / (r * scale[2]), hypot(gap, ψi) - gap - ψi, (u[8] - ∂s) / scale[8])
end

terminalboundary(u::CollateralState, parameters::AbstractCollateralCommittedParameters) = terminalboundary(u, parameters, one.(u))

function committedscale(parameters::AbstractCollateralCommittedParameters, reference::CommittedAllocation)
    model = parameters.model
    r = model.household.r
    x = max(parameters.xᶜ₀, model.dirty.kᵈ)
    q = model.clean.c
    wd, wc = collateralweights(model.bank)
    b = max(model.bank.k̄, wd * model.dirty.γᵈ * model.dirty.kᵈ^2 / (2r) + wc * q * x)
    sᶜ = max(model.climate.sᶜ₀, inv(model.climate.β))
    value = reference.y / r
    SA.SVector(x, q, b, sᶜ, value / x, value / q, value / b, value / sᶜ)
end

function committedguess(parameters::CollateralCommittedParameters, reference::CommittedAllocation, horizon)
    model = parameters.model
    xᶜ₀, sᶜ₀ = parameters.xᶜ₀, model.climate.sᶜ₀
    b = collateral(model.bank, reference.vᵈ, reference.vᶜ)
    r = model.household.r
    funding = b₀ -> r * b₀ - collateralprofit(model, untaxedcollateralallocation(model, xᶜ₀, 0., b₀, sᶜ₀))
    b₀ = iszero(b) ? b : committedroot(funding, b)
    inherited = untaxedcollateralallocation(model, xᶜ₀, 0., b₀, sᶜ₀)
    q₀ = inherited.pᶜ / r
    increase = max(reference.xᶜ - xᶜ₀, 0.)
    qtail = min(q₀, model.clean.c)
    ∂g = first(collateralderivatives(model, inherited, sᶜ₀))
    @closure s -> begin
        sᶜ = sᶜ₀ + horizon * inherited.e * s
        _, ∂s, _ = carboncontinuation(sᶜ, inherited.e, r, model.climate, parameters.nodes, parameters.weights)
        SA.SVector(xᶜ₀ + increase * s * (2 - s), qtail + 2 * model.clean.ξ * increase * (1 - s) / horizon, b₀ + (b - b₀) * s, sᶜ, ∂g[1] / r, 0., s * ∂g[2] / r, inherited.y * ∂s)
    end
end

function committedguess(s, (solution, scale, horizon), parameters::CollateralCommittedParameters)
    previous = solution.prob.p.horizon
    t, anchor = s * horizon, previous / 2
    (horizon == previous || t <= anchor) && return SA.SVector{8}(solution(t / previous)) .* scale
    # Stretch the investing path smoothly to the new horizon instead of seeding a flat segment at q=c.
    span, distance = horizon - anchor, previous - anchor
    fraction = (t - anchor) / span
    mapped = anchor + distance * fraction + (span - distance) * fraction * (1 - fraction)^2
    speed = (distance + (span - distance) * (1 - fraction) * (1 - 3fraction)) / span
    u = SA.SVector{8}(solution(mapped / previous)) .* scale
    terminal = SA.SVector{8}(solution(1.)) .* scale
    tail = committedtailallocation(terminal, parameters)
    r, climate, c = parameters.model.household.r, parameters.model.climate, parameters.model.clean.c
    sᶜ = u[4] + tail.e * (t - mapped)
    _, ∂before, _ = carboncontinuation(u[4], tail.e, r, climate, parameters.nodes, parameters.weights)
    _, ∂after, _ = carboncontinuation(sᶜ, tail.e, r, climate, parameters.nodes, parameters.weights)
    q = u[2] > c ? c + speed * (u[2] - c) : u[2]
    SA.SVector(u[1], q, u[3], sᶜ, u[5], u[6], u[7], u[8] + tail.y * (∂after - ∂before))
end

committedtailallocation(u::CollateralState, parameters::AbstractCollateralCommittedParameters) = first(collateraltail(parameters, u))
terminalvalue(u::CollateralState, parameters::AbstractCollateralCommittedParameters) = collateraltail(parameters, u)[2]
convergencevariables(::AbstractCollateralCommittedParameters) = (1, 2, 3, 4, 8)
privatedriftvariables(::AbstractCollateralCommittedParameters) = 1:3
horizonconverged(::CollateralCommittedParameters, change, drift, tolerance) = change <= tolerance

taillabel(::FreeIssuanceTail) = "Optimised constant issuance"
taillabel(::ZeroIssuanceTail) = "Zero issuance imposed"

function savecommittedtail!(file, terminal, parameters::CollateralCommittedParameters)
    file["problem/tailquadrature/nodes"] = parameters.nodes
    file["problem/tailquadrature/weights"] = parameters.weights
    savecollateraltail!(file, terminal, parameters)
end

function savecollateraltail!(file, terminal, parameters)
    file["problem/tail"] = taillabel(parameters.tail)
    file["problem/boundary"] = "Inherited capacity and carbon; free initial private valuations; terminal matching to the specified continuation"
    file["problem/collateral"] = "b=(1-κd)θvd+(1-κc)θcvc"
    file["solution/order"] = ["xᶜ", "q", "b", "sᶜ", "λxᶜ", "λq", "λb", "λsᶜ"]
    file["solution/tail/value"] = terminalvalue(terminal, parameters)
    file["solution/tail/sᶜ"] = terminal[4]
    file["solution/tail/λsᶜ"] = terminal[8]
    nothing
end

function collateralvaluationflows(s, (solution, scale, parameters))
    horizon = solution.prob.p.horizon
    r = parameters.model.household.r
    u = SA.SVector{8}(solution(s)) .* scale
    allocation = first(committedpolicy(parameters, u))
    horizon * exp(-r * horizon * s) * SA.SVector(allocation.pᶜ, collateralprofit(parameters.model, allocation), allocation.payoff)
end

function committedterminalvaluations(terminal, parameters::CollateralCommittedParameters)
    r = parameters.model.household.r
    tail = committedtailallocation(terminal, parameters)
    SA.SVector(tail.pᶜ / r, collateralprofit(parameters.model, tail) / r, terminalvalue(terminal, parameters))
end

function committedvaluation(solution, scale, parameters::AbstractCollateralCommittedParameters; tolerance = 1e-7, maxevals = 10_000)
    horizon = solution.prob.p.horizon
    r = parameters.model.household.r
    integrand = Base.Fix2(collateralvaluationflows, (solution, scale, parameters))
    integral = SA.SVector(0., 0., 0.)
    for j in 1:(length(solution.t) - 1)
        value, quadratureerror = QuadGK.quadgk(integrand, solution.t[j], solution.t[j + 1]; atol = tolerance, rtol = tolerance, maxevals)
        if quadratureerror > max(tolerance, tolerance * LA.norm(value))
            error("Collateral cash-flow quadrature failed on interval $(j).")
        end
        integral += value
    end
    initial = SA.SVector{8}(solution(0.)) .* scale
    terminal = SA.SVector{8}(solution(1.)) .* scale
    continuation = committedterminalvaluations(terminal, parameters)
    values = integral + exp(-r * horizon) * continuation
    residuals = (values[1:2] - SA.SVector(initial[2], initial[3])) ./ SA.SVector(scale[2], scale[3])
    values, residuals
end
