abstract type AbstractCommittedParameters end

"Physical states and current-value costates, ordered as (xᶜ,q,vᵈ,vᶜ,λxᶜ,λq,λvᵈ,λvᶜ)."
struct CommittedParameters{M, T} <: AbstractCommittedParameters
    model::M
    xᶜ₀::T
end

function dynamics(u::SA.StaticVector{8}, parameters::CommittedParameters, t)
    model = parameters.model
    r, clean = model.household.r, model.clean
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    allocation, ∂w, ∂p, ∂π = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
    investment = cleaninvestment(q, clean)
    ∂πᶜ = xᶜ * ∂p + SA.SVector(allocation.pᶜ, 0., 0., 0.)
    ẋᶜ = investment
    q̇ = r * q - allocation.pᶜ
    v̇ᵈ = r * vᵈ - allocation.profit
    v̇ᶜ = r * vᶜ - cleanprofit(allocation.pᶜ, xᶜ, investment, clean)
    λ̇xᶜ = r * λxᶜ - ∂w[1] + λq * ∂p[1] + λvᵈ * ∂π[1] + λvᶜ * ∂πᶜ[1]
    λ̇q = q > clean.c ? ((1 - λvᶜ) * q - λxᶜ) / clean.ξ : 0.
    λ̇vᵈ = -∂w[2] + λq * ∂p[2] + λvᵈ * ∂π[2] + λvᶜ * ∂πᶜ[2]
    λ̇vᶜ = -∂w[3] + λq * ∂p[3] + λvᵈ * ∂π[3] + λvᶜ * ∂πᶜ[3]
    SA.SVector(ẋᶜ, q̇, v̇ᵈ, v̇ᶜ, λ̇xᶜ, λ̇q, λ̇vᵈ, λ̇vᶜ)
end

# Clean capacity is predetermined; positive initial private valuations are free.
initialboundary(u::SA.StaticVector{8}, parameters::CommittedParameters) = SA.SVector(u[1] - parameters.xᶜ₀, u[6], u[7], u[8])

"Stationary continuation with zero investment and complementary q≤c."
function terminalboundary(u::SA.StaticVector{8}, parameters::CommittedParameters, scale::AbstractVector)
    model = parameters.model
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    allocation, ∂f, ∂g, ∂τ, ∂a = committedtail(model, xᶜ, vᵈ, q)
    # Only one issuance bound can bind when dirty output is positive.
    full = allocation.a < allocation.h
    normal = full ? ∂a : ∂τ
    policyscale = full ? model.dirty.η * model.dirty.kᵈ : model.dirty.γᵈ * model.dirty.kᵈ / model.dirty.η
    λ = SA.SVector(λxᶜ + q * λvᶜ, λvᵈ, λq + xᶜ * λvᶜ)
    # Match λ=∂g+ψ[1]∂f+ψ[2]normal-ψ[3]∂q before imposing complementarity.
    ψ = hcat(∂f, normal, SA.SVector(0., 0., -1.)) \ (λ - ∂g)
    ψᵢ = ψ[3] / scale[6]
    gap = (model.clean.c - q) / scale[2]
    policygap = (full ? allocation.a : allocation.τ) / policyscale
    ψa = ψ[2] * policyscale / (scale[5] * scale[1])
    SA.SVector(hypot(gap, ψᵢ) - gap - ψᵢ, (vᵈ - allocation.profit / model.household.r) / scale[3], (vᶜ - q * xᶜ) / scale[4], hypot(policygap, ψa) - policygap - ψa)
end

terminalboundary(u::SA.StaticVector{8}, parameters::CommittedParameters) = terminalboundary(u, parameters, SA.SVector(1., 1., 1., 1., 1., 1., 1., 1.))
