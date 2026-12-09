abstract type AbstractCommittedParameters end

committedpolicy(parameters::AbstractCommittedParameters, u) = committedpolicy(parameters.model, u)

"Physical states and current-value costates, ordered as (xᶜ,q,vᵈ,vᶜ,λxᶜ,λq,λvᵈ,λvᶜ)."
struct CommittedParameters{M, T} <: AbstractCommittedParameters
    model::M
    xᶜ₀::T
end

struct FreeIssuanceTail end
struct ZeroIssuanceTail end

abstract type AbstractCollateralCommittedParameters <: AbstractCommittedParameters end

"Cumulative-carbon commitment with one forward-looking bank valuation."
struct CollateralCommittedParameters{M, T, Q, W, E} <: AbstractCollateralCommittedParameters
    model::M
    xᶜ₀::T
    nodes::Q
    weights::W
    tail::E
end

function dynamics(u::SA.StaticVector{8}, parameters::CommittedParameters, t)
    model = parameters.model
    state = committedstate(u)
    allocation, ∂w, ∂p, ∂π = committedpolicy(model, u)
    committedprivatedynamics(model, state, allocation, ∂w, ∂p, ∂π)
end

# Clean capacity is inherited. The private valuations are free at the initial date.
function initialboundary(u::SA.StaticVector{8}, parameters::CommittedParameters)
    state = committedstate(u)
    SA.SVector(state.xᶜ - parameters.xᶜ₀, state.λq, state.λvᵈ, state.λvᶜ)
end

committedcleanprofitgradient(xᶜ, pᶜ, ∂p) = xᶜ * ∂p + SA.SVector(pᶜ, 0., 0., 0.)

function committedprivatedynamics(model, state, allocation, ∂w, ∂p, ∂π, ∂e = zero(∂p), λsᶜ = zero(state.λq))
    r, clean = model.household.r, model.clean
    (; xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ) = state
    investment = allocation.investment
    ∂πᶜ = committedcleanprofitgradient(xᶜ, allocation.pᶜ, ∂p)
    ẋᶜ = investment
    q̇ = r * q - allocation.pᶜ
    v̇ᵈ = r * vᵈ - allocation.profit
    v̇ᶜ = r * vᶜ - cleanprofit(allocation.pᶜ, xᶜ, investment, clean)
    λ̇xᶜ = r * λxᶜ - ∂w[1] + λq * ∂p[1] + λvᵈ * ∂π[1] + λvᶜ * ∂πᶜ[1] - λsᶜ * ∂e[1]
    λ̇q = q > clean.c ? ((1 - λvᶜ) * q - λxᶜ) / clean.ξ : 0.
    λ̇vᵈ = -∂w[2] + λq * ∂p[2] + λvᵈ * ∂π[2] + λvᶜ * ∂πᶜ[2] - λsᶜ * ∂e[2]
    λ̇vᶜ = -∂w[3] + λq * ∂p[3] + λvᵈ * ∂π[3] + λvᶜ * ∂πᶜ[3] - λsᶜ * ∂e[3]
    flowcommittedstate(; xᶜ = ẋᶜ, q = q̇, vᵈ = v̇ᵈ, vᶜ = v̇ᶜ, λxᶜ = λ̇xᶜ, λq = λ̇q, λvᵈ = λ̇vᵈ, λvᶜ = λ̇vᶜ)
end

function committedterminalcomplementarity(model, state, allocation, ∂f, ∂g, policy; qscale, dirtyvaluescale, cleanvaluescale, qmultiplierscale, valuationcostatescale)
    λ = SA.SVector(state.λxᶜ + state.q * state.λvᶜ, state.λvᵈ, state.λq + state.xᶜ * state.λvᶜ)
    multipliers = hcat(∂f, policy.gradient, SA.SVector(0., 0., -1.)) \ (λ - ∂g)
    investmentmultiplier = multipliers[3] / qmultiplierscale
    investmentgap = (model.clean.c - state.q) / qscale
    policygap = policy.gap / policy.scale
    policymultiplier = multipliers[2] * policy.scale / valuationcostatescale
    SA.SVector(hypot(investmentgap, investmentmultiplier) - investmentgap - investmentmultiplier, (state.vᵈ - allocation.profit / model.household.r) / dirtyvaluescale, (state.vᶜ - state.q * state.xᶜ) / cleanvaluescale, hypot(policygap, policymultiplier) - policygap - policymultiplier)
end

function committedterminalpolicy(model, allocation, ∂τ, ∂a)
    fullabatementbound = allocation.a < allocation.h
    gradient = fullabatementbound ? ∂a : ∂τ
    scale = fullabatementbound ? model.dirty.η * model.dirty.kᵈ : model.dirty.γᵈ * model.dirty.kᵈ / model.dirty.η
    gap = fullabatementbound ? allocation.a : allocation.τ
    (; gradient, scale, gap)
end

function committedterminalscales(u::SA.StaticVector{8}, scale::AbstractVector)
    (; q = scale[2], dirtyvalue = scale[3], cleanvalue = scale[4], qmultiplier = scale[6], valuationcostate = scale[5] * scale[1])
end

function committedterminalscales(u::SA.StaticVector{10}, scale::AbstractVector)
    (; q = scale[2], dirtyvalue = scale[3], cleanvalue = scale[4], qmultiplier = scale[7], valuationcostate = scale[6] * scale[1])
end

"Stationary continuation with zero investment and complementary q≤c."
function terminalboundary(u::SA.StaticVector{8}, parameters::CommittedParameters, scale::AbstractVector)
    model = parameters.model
    state = committedstate(u)
    allocation, ∂f, ∂g, ∂τ, ∂a = committedtail(model, state.xᶜ, state.vᵈ, state.q)
    policy = committedterminalpolicy(model, allocation, ∂τ, ∂a)
    scales = committedterminalscales(u, scale)
    committedterminalcomplementarity(model, state, allocation, ∂f, ∂g, policy; qscale = scales.q, dirtyvaluescale = scales.dirtyvalue, cleanvaluescale = scales.cleanvalue, qmultiplierscale = scales.qmultiplier, valuationcostatescale = scales.valuationcostate)
end

terminalboundary(u::SA.StaticVector{8}, parameters::CommittedParameters) = terminalboundary(u, parameters, SA.SVector(1., 1., 1., 1., 1., 1., 1., 1.))
