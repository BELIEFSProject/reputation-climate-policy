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
    r, clean = model.household.r, model.clean
    xᶜ, q, vᵈ, vᶜ, sᶜ, λxᶜ, λq, λvᵈ, λvᶜ, λsᶜ = u
    allocation, ∂w, ∂p, ∂π, ∂e = committedpolicy(model, u)
    investment = allocation.investment
    ∂πᶜ = xᶜ * ∂p + SA.SVector(allocation.pᶜ, 0., 0., 0.)
    ẋᶜ = investment
    q̇ = r * q - allocation.pᶜ
    v̇ᵈ = r * vᵈ - allocation.profit
    v̇ᶜ = r * vᶜ - cleanprofit(allocation.pᶜ, xᶜ, investment, clean)
    λ̇xᶜ = r * λxᶜ - ∂w[1] + λq * ∂p[1] + λvᵈ * ∂π[1] + λvᶜ * ∂πᶜ[1] - λsᶜ * ∂e[1]
    λ̇q = q > clean.c ? ((1 - λvᶜ) * q - λxᶜ) / clean.ξ : 0.
    λ̇vᵈ = -∂w[2] + λq * ∂p[2] + λvᵈ * ∂π[2] + λvᶜ * ∂πᶜ[2] - λsᶜ * ∂e[2]
    λ̇vᶜ = -∂w[3] + λq * ∂p[3] + λvᵈ * ∂π[3] + λvᶜ * ∂πᶜ[3] - λsᶜ * ∂e[3]
    λ̇sᶜ = r * λsᶜ + allocation.y * last(damages(allocation.e, sᶜ, model.climate))
    SA.SVector(ẋᶜ, q̇, v̇ᵈ, v̇ᶜ, allocation.e, λ̇xᶜ, λ̇q, λ̇vᵈ, λ̇vᶜ, λ̇sᶜ)
end

initialboundary(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters) = SA.SVector(u[1] - parameters.xᶜ₀, u[5] - parameters.model.climate.sᶜ₀, u[7], u[8], u[9])

"Match the continuation derivatives, including the free terminal carbon stock, with the private stationarity constraints."
function terminalboundary(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters, scale::AbstractVector)
    model = parameters.model
    xᶜ, q, vᵈ, vᶜ, sᶜ, λxᶜ, λq, λvᵈ, λvᶜ, λsᶜ = u
    allocation, ∂f, ∂g, ∂τ, ∂a, value, ∂sᶜ = cumulativetail(parameters, xᶜ, vᵈ, q, sᶜ)
    full = allocation.a < allocation.h
    normal = full ? ∂a : ∂τ
    policyscale = full ? model.dirty.η * model.dirty.kᵈ : model.dirty.γᵈ * model.dirty.kᵈ / model.dirty.η
    λ = SA.SVector(λxᶜ + q * λvᶜ, λvᵈ, λq + xᶜ * λvᶜ)
    ψ = hcat(∂f, normal, SA.SVector(0., 0., -1.)) \ (λ - ∂g)
    gap, ψᵢ = (model.clean.c - q) / scale[2], ψ[3] / scale[7]
    policygap = (full ? allocation.a : allocation.τ) / policyscale
    ψa = ψ[2] * policyscale / (scale[6] * scale[1])
    SA.SVector(hypot(gap, ψᵢ) - gap - ψᵢ, (vᵈ - allocation.profit / model.household.r) / scale[3], (vᶜ - q * xᶜ) / scale[4], hypot(policygap, ψa) - policygap - ψa, (λsᶜ - ∂sᶜ) / scale[10])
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
        option, _ = QuadGK.quadgk(integrand, 0., horizon * (1 - s); atol=1e-12)
        _, _, ∂g, _, _, _, ∂sᶜ = cumulativetail(parameters, reference.xᶜ, reference.vᵈ, reference.q, sᶜ)
        λvᵈ = s * ∂g[2]
        λvᶜ = ratio * λvᵈ
        SA.SVector(xᶜ, q, reference.vᵈ, q * xᶜ + option, sᶜ, ∂g[1] - q * λvᶜ, s * ∂g[3] - xᶜ * λvᶜ, λvᵈ, λvᶜ, ∂sᶜ)
    end
end

function committedextension(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters, elapsed)
    allocation = committedtailallocation(u, parameters)
    carbon = u[5] + elapsed * allocation.e
    integral = carboncontinuation(carbon, allocation.e, parameters.model.household.r, parameters.model.climate, parameters.nodes, parameters.weights)
    Base.setindex(Base.setindex(u, carbon, 5), allocation.y * integral[2], 10)
end

"Keep the earlier calendar path and stretch its final half smoothly, rather than seeding an interval exactly at q=c."
function committedguess(s, (solution, scale, horizon), parameters::CumulativeCommittedParameters)
    previous = solution.prob.p.horizon
    t, anchor = s * horizon, previous / 2
    t <= anchor && return SA.SVector{10}(solution(t / previous)) .* scale
    span, distance = horizon - anchor, previous - anchor
    weight = (t - anchor) / span
    mapped = anchor + span * weight + 2 * (distance - span) * weight^2 + (span - distance) * weight^3
    speed = 1 + 4 * (distance / span - 1) * weight + 3 * (1 - distance / span) * weight^2
    u = SA.SVector{10}(solution(mapped / previous)) .* scale
    terminal = SA.SVector{10}(solution(1.)) .* scale
    tail = committedtailallocation(terminal, parameters)
    carbon = u[5] + tail.e * (t - mapped)
    q = u[2] > parameters.model.clean.c ? parameters.model.clean.c + speed * (u[2] - parameters.model.clean.c) : u[2]
    oldintegral = carboncontinuation(u[5], tail.e, parameters.model.household.r, parameters.model.climate, parameters.nodes, parameters.weights)
    integral = carboncontinuation(carbon, tail.e, parameters.model.household.r, parameters.model.climate, parameters.nodes, parameters.weights)
    λsᶜ = u[10] + weight * tail.y * (integral[2] - oldintegral[2])
    SA.SVector(u[1], q, u[3], u[4], carbon, u[6], u[7], u[8], u[9], λsᶜ)
end

function savecommittedtail!(file, terminal, parameters::CumulativeCommittedParameters)
    file["problem/tail"] = "Constant private allocation and issuance; cumulative carbon and damages continue to evolve"
    file["problem/boundary"] = "Stationary private values; complementary investment and issuance bounds; carbon continuation derivative"
    file["problem/climatemodel"] = "Dietz–Venmans without temperature delay; welfare damages only"
    file["problem/sᶜ₀"] = parameters.model.climate.sᶜ₀
    file["problem/tailquadrature/nodes"] = parameters.nodes
    file["problem/tailquadrature/weights"] = parameters.weights
    file["solution/order"] = ["xᶜ", "q", "vᵈ", "vᶜ", "sᶜ", "λxᶜ", "λq", "λvᵈ", "λvᶜ", "λsᶜ"]
    file["solution/tail/value"] = terminalvalue(terminal, parameters)
    file["solution/tail/sᶜ"] = terminal[5]
    file["solution/tail/λsᶜ"] = terminal[10]
    nothing
end

committedtailallocation(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters) = first(committedtail(parameters.model, u[1], u[3], u[2], u[5]))
terminalvalue(u::SA.StaticVector{10}, parameters::CumulativeCommittedParameters) = cumulativetail(parameters, u[1], u[3], u[2], u[5])[6]

function solvecommitted(parameters::CumulativeCommittedParameters, reference::CommittedAllocation, horizon; kwargs...)
    solvecommitted(parameters, committedguess(parameters, reference, horizon), committedscale(parameters, reference), horizon; kwargs...)
end

function solvecommitted(parameters::CumulativeCommittedParameters, reference::CommittedAllocation, horizon, step; kwargs...)
    solvecommitted(parameters, committedguess(parameters, reference, horizon), committedscale(parameters, reference), horizon, step; kwargs...)
end

function committedcarbonflows(s, (solution, scale, parameters))
    horizon, r = solution.prob.p.horizon, parameters.model.household.r
    u = SA.SVector{10}(solution(s)) .* scale
    allocation = first(committedpolicy(parameters.model, u))
    marginal = allocation.y * last(damages(allocation.e, u[5], parameters.model.climate))
    horizon * SA.SVector(allocation.e, exp(-r * horizon * s) * marginal)
end

"Independent cumulative-emissions balance and discounted marginal-damage valuation of the carbon costate."
function committedcarbonbalance(solution, scale, parameters::CumulativeCommittedParameters; tolerance=1e-7, maxevals=10_000)
    integrand = Base.Fix2(committedcarbonflows, (solution, scale, parameters))
    integral = SA.SVector(0., 0.)
    for j in 1:(length(solution.t) - 1)
        value, quadratureerror = QuadGK.quadgk(integrand, solution.t[j], solution.t[j + 1]; atol=tolerance, rtol=tolerance, maxevals)
        quadratureerror <= max(tolerance, tolerance * LA.norm(value)) || error("Carbon cash-flow quadrature failed on interval $(j).")
        integral += value
    end
    initial = SA.SVector{10}(solution(0.)) .* scale
    terminal = SA.SVector{10}(solution(1.)) .* scale
    discount = exp(-parameters.model.household.r * solution.prob.p.horizon)
    SA.SVector((terminal[5] - initial[5] - integral[1]) / scale[5], (initial[10] - discount * terminal[10] + integral[2]) / scale[10])
end
