## Physical states and calendar time

struct CommittedParameters{M <: AbstractModel, T}
    model::M
    xᶜ₀::T
    zguess::T
end

"Physical state–costate RHS, ordered as (xᶜ,q,vᵈ,vᶜ,λxᶜ,λq,λvᵈ,λvᶜ)."
function dynamics(u::TU, p::CommittedParameters, t) where TU <: SA.StaticVector{8}
    model = p.model
    r = model.household.r
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    a, ∂w, ∂p, ∂π = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ; zguess=p.zguess)
    ∂πᶜ = xᶜ * ∂p + SA.SVector(a.pᶜ, 0, 0, 0)
    ẋᶜ = a.investment
    q̇ = r * q - a.pᶜ
    v̇ᵈ = r * vᵈ - a.profit
    v̇ᶜ = r * vᶜ - cleanprofit(a.pᶜ, xᶜ, a.investment, model.clean)
    λ̇xᶜ = r * λxᶜ - ∂w[1] + λq * ∂p[1] + λvᵈ * ∂π[1] + λvᶜ * ∂πᶜ[1]
    # Green investment spending reduces both welfare and green equity cash flows.
    # At q=c use the inactive limiting derivative.
    λ̇q = q > model.clean.c ? ((1 - λvᶜ) * q - λxᶜ) / model.clean.ξ : zero(q)
    λ̇vᵈ = -∂w[2] + λq * ∂p[2] + λvᵈ * ∂π[2] + λvᶜ * ∂πᶜ[2]
    λ̇vᶜ = -∂w[3] + λq * ∂p[3] + λvᵈ * ∂π[3] + λvᶜ * ∂πᶜ[3]

    SA.SVector(ẋᶜ, q̇, v̇ᵈ, v̇ᶜ, λ̇xᶜ, λ̇q, λ̇vᵈ, λ̇vᶜ)
end

function initialboundary(u::TU, p::CommittedParameters) where TU <: SA.StaticVector{8}
    SA.SVector(u[1] - p.xᶜ₀, u[6], committedcomplementarity(-u[7], u[3]), u[8])
end

"Endpoint multipliers on the issuance ceiling a≤ηxᵈ and zero investment; the interior-tail chart retains τ derivatives."
function committedterminal(u::SA.StaticVector{8}, p::CommittedParameters)
    model = p.model
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    # Extend boundary residuals outside q≤c using the admissible tail chart.
    # The investment complementarity below still uses the unprojected q.
    tailq = clamp(q, eps(one(float(q))), model.clean.c)
    a, ∂f, ∂g, ∂τ = committedtail(model, xᶜ, vᵈ, tailq)
    wedge = ∂g - SA.SVector(λxᶜ + q * λvᶜ, λvᵈ, λq + xᶜ * λvᶜ)
    issuancemultiplier, investmentmultiplier = terminalmultipliers(model.energy, model, a, wedge, ∂f, ∂τ)
    a, issuancemultiplier, investmentmultiplier
end

function terminalmultipliers(energy::CESEnergy, model, a, wedge, ∂f, ∂τ)
    q = a.q
    normal = SA.SMatrix{3, 3}(hcat(-∂f, -∂τ / model.dirty.ζ, SA.SVector(zero(q), zero(q), one(q))))
    multipliers = normal \ wedge
    multipliers[2], multipliers[3]
end

function terminalmultipliers(energy::AdditiveEnergy, model, a, wedge, ∂f, ∂τ)
    if iszero(∂τ[1])
        throw(DomainError(∂τ[1], "The stationary endpoint price chart is singular."))
    end
    # The profit envelope gives ∂f=ev-xᵈ*eq+(e/r)∂τ; cancel these terms analytically.
    valuationmultiplier = -wedge[2] + wedge[1] * ∂τ[2] / ∂τ[1]
    issuancemultiplier = -model.dirty.ζ * (wedge[1] / ∂τ[1] + a.e * valuationmultiplier / model.household.r)
    investmentmultiplier = wedge[3] - a.xᵈ * valuationmultiplier - wedge[1] * ∂τ[3] / ∂τ[1]

    issuancemultiplier, investmentmultiplier
end

"Terminal valuation and KKT conditions for a stationary tail with partial compliance."
function terminalboundary(u::TU, p::CommittedParameters) where TU <: SA.StaticVector{8}
    a, issuancemultiplier, investmentmultiplier = committedterminal(u, p)

    SA.SVector(u[3] - a.profit / p.model.household.r, u[4] - u[2] * u[1], committedcomplementarity(issuancemultiplier, p.model.dirty.η * a.xᵈ - a.a), committedcomplementarity(investmentmultiplier, p.model.clean.c - u[2]))
end
