## Physical states and calendar time

abstract type AbstractCommittedBoundary end
struct ComplementarityBoundary <: AbstractCommittedBoundary end

abstract type AbstractAbatementBoundary end
struct FullAbatement <: AbstractAbatementBoundary end
struct PartialAbatement <: AbstractAbatementBoundary end
struct NoAbatement <: AbstractAbatementBoundary end

abstract type AbstractInvestmentBoundary end
struct InvestmentBoundary <: AbstractInvestmentBoundary end
struct ExcessCapacity <: AbstractInvestmentBoundary end

abstract type AbstractCommittedInvestment end
struct InvestingPath <: AbstractCommittedInvestment end
struct SwitchingInvestment <: AbstractCommittedInvestment end

struct CommittedBoundary{A <: AbstractAbatementBoundary, I <: AbstractInvestmentBoundary, P <: AbstractCommittedInvestment} <: AbstractCommittedBoundary
    abatement::A
    investment::I
    path::P
end

struct CommittedParameters{M <: AbstractModel, T, B <: AbstractCommittedBoundary}
    model::M
    xᶜ₀::T
    zguess::T
    boundary::B
end

"Physical state–costate RHS, ordered as (xᶜ,q,vᵈ,vᶜ,λxᶜ,λq,λvᵈ,λvᶜ)."
function dynamics(u::TU, p::CommittedParameters, t) where TU <: SA.StaticVector{8}
    model = p.model
    r = model.household.r
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    a, ∂w, ∂p, ∂π = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ; zguess=p.zguess)
    ∂πᶜ = xᶜ * ∂p + SA.SVector(a.pᶜ, 0, 0, 0)
    investment = committedinvestment(q, model.clean, p.boundary)
    ẋᶜ = investment
    q̇ = r * q - a.pᶜ
    v̇ᵈ = r * vᵈ - a.profit
    v̇ᶜ = r * vᶜ - cleanprofit(a.pᶜ, xᶜ, investment, model.clean)
    λ̇xᶜ = r * λxᶜ - ∂w[1] + λq * ∂p[1] + λvᵈ * ∂π[1] + λvᶜ * ∂πᶜ[1]
    # Green investment spending reduces both welfare and green equity cash flows.
    λ̇q = ((1 - λvᶜ) * (model.clean.c + model.clean.ξ * investment) - λxᶜ) * investmentderivative(q, model.clean, p.boundary)
    λ̇vᵈ = -∂w[2] + λq * ∂p[2] + λvᵈ * ∂π[2] + λvᶜ * ∂πᶜ[2]
    λ̇vᶜ = -∂w[3] + λq * ∂p[3] + λvᵈ * ∂π[3] + λvᶜ * ∂πᶜ[3]

    SA.SVector(ẋᶜ, q̇, v̇ᵈ, v̇ᶜ, λ̇xᶜ, λ̇q, λ̇vᵈ, λ̇vᶜ)
end

committedinvestment(q, clean, ::ComplementarityBoundary) = cleaninvestment(q, clean)
committedinvestment(q, clean, b::CommittedBoundary) = committedinvestment(q, clean, b.path)
committedinvestment(q, clean, ::InvestingPath) = (q - clean.c) / clean.ξ
committedinvestment(q, clean, ::SwitchingInvestment) = cleaninvestment(q, clean)

investmentderivative(q, clean, ::ComplementarityBoundary) = q >= clean.c * (1 - sqrt(eps(one(clean.c)))) ? inv(clean.ξ) : zero(q)
investmentderivative(q, clean, b::CommittedBoundary) = investmentderivative(q, clean, b.path)
investmentderivative(q, clean, ::InvestingPath) = inv(clean.ξ)
investmentderivative(q, clean, ::SwitchingInvestment) = investmentderivative(q, clean, ComplementarityBoundary())

function initialboundary(u::TU, p::CommittedParameters) where TU <: SA.StaticVector{8}
    SA.SVector(u[1] - p.xᶜ₀, u[6], initialvaluation(u, p.boundary), u[8])
end

initialvaluation(u, ::ComplementarityBoundary) = committedcomplementarity(-u[7], u[3])
initialvaluation(u, ::CommittedBoundary) = u[7] # This branch requires positive initial dirty equity.

terminalq(q, c, ::ComplementarityBoundary) = clamp(q, eps(one(float(q))), c)
terminalq(q, c, ::CommittedBoundary) = max(q, eps(one(float(q))))

"Endpoint multipliers on bounded issuance and zero investment."
function committedterminal(u::SA.StaticVector{8}, p::CommittedParameters)
    model = p.model
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    # Fixed regimes extend the stationary chart through q=c; admissibility is checked after solving.
    tailq = terminalq(q, model.clean.c, p.boundary)
    a, ∂f, ∂g, ∂τ, ∂a = committedtail(model, xᶜ, vᵈ, tailq)
    wedge = ∂g - SA.SVector(λxᶜ + q * λvᶜ, λvᵈ, λq + xᶜ * λvᶜ)
    # Either normal gives the same interior stationarity condition. Near a bound use its own normal.
    if lowerissuance(a, p.boundary, model.dirty)
        normal = SA.SMatrix{3, 3}(hcat(-∂f, -∂a, SA.SVector(zero(q), zero(q), one(q))))
        multipliers = normal \ wedge
        return a, multipliers[2], multipliers[3], a.a
    end
    issuancemultiplier, investmentmultiplier = terminalmultipliers(model.energy, model, a, wedge, ∂f, ∂τ)
    a, issuancemultiplier, investmentmultiplier, taxgap(a.τ, model.dirty)
end

lowerissuance(a, ::ComplementarityBoundary) = a.a <= a.h
lowerissuance(a, boundary::CommittedBoundary) = lowerissuance(a, boundary.abatement)
lowerissuance(a, ::FullAbatement) = true
lowerissuance(a, ::PartialAbatement) = true
lowerissuance(a, ::NoAbatement) = false
lowerissuance(a, ::ComplementarityBoundary, dirty) = a.a <= taxgap(a.τ, dirty)
lowerissuance(a, boundary::CommittedBoundary, dirty) = lowerissuance(a, boundary)

issuanceboundary(a, multiplier, gap, ::ComplementarityBoundary) = committedcomplementarity(multiplier, gap)
issuanceboundary(a, multiplier, gap, boundary::CommittedBoundary) = issuanceboundary(a, multiplier, gap, boundary.abatement)
issuanceboundary(a, multiplier, gap, ::FullAbatement) = a.a
issuanceboundary(a, multiplier, gap, ::PartialAbatement) = multiplier
issuanceboundary(a, multiplier, gap, ::NoAbatement) = gap

investmentboundary(q, c, multiplier, ::ComplementarityBoundary) = committedcomplementarity(multiplier, c - q)
investmentboundary(q, c, multiplier, boundary::CommittedBoundary) = investmentboundary(q, c, multiplier, boundary.investment)
investmentboundary(q, c, multiplier, ::InvestmentBoundary) = c - q
investmentboundary(q, c, multiplier, ::ExcessCapacity) = multiplier

function terminalmultipliers(energy::CESEnergy, model, a, wedge, ∂f, ∂τ)
    q = a.q
    normal = SA.SMatrix{3, 3}(hcat(-∂f, -taxgap(∂τ, model.dirty), SA.SVector(zero(q), zero(q), one(q))))
    multipliers = normal \ wedge
    multipliers[2], multipliers[3]
end

function terminalmultipliers(energy::AdditiveEnergy, model, a, wedge, ∂f, ∂τ)
    if iszero(∂τ[1])
        throw(DomainError(∂τ[1], "The stationary endpoint price chart is singular."))
    end
    # The profit envelope gives ∂f=ev-xᵈ*eq+(e/r)∂τ; cancel these terms analytically.
    valuationmultiplier = -wedge[2] + wedge[1] * ∂τ[2] / ∂τ[1]
    issuancemultiplier = -(wedge[1] / ∂τ[1] + a.e * valuationmultiplier / model.household.r) / taxgap(one(q), model.dirty)
    investmentmultiplier = wedge[3] - a.xᵈ * valuationmultiplier - wedge[1] * ∂τ[3] / ∂τ[1]

    issuancemultiplier, investmentmultiplier
end

"Terminal valuation and KKT conditions allowing partial or full abatement."
function terminalboundary(u::TU, p::CommittedParameters) where TU <: SA.StaticVector{8}
    a, issuancemultiplier, investmentmultiplier, issuancegap = committedterminal(u, p)

    SA.SVector(u[3] - a.profit / p.model.household.r, u[4] - u[2] * u[1], issuanceboundary(a, issuancemultiplier, issuancegap, p.boundary), investmentboundary(u[2], p.model.clean.c, investmentmultiplier, p.boundary))
end
