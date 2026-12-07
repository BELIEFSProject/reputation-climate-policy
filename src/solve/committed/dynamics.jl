"Physical states and current-value costates, ordered as (xᶜ,q,vᵈ,vᶜ,λxᶜ,λq,λvᵈ,λvᶜ)."
struct CommittedParameters{M, T}
    model::M
    xᶜ₀::T
end

function dynamics(u::SA.StaticVector{8}, parameters::CommittedParameters, t)
    model = parameters.model
    r, clean = model.household.r, model.clean
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    allocation, ∂w, ∂p, ∂π = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
    investment = (q - clean.c) / clean.ξ
    ∂πᶜ = xᶜ * ∂p + SA.SVector(allocation.pᶜ, 0., 0., 0.)
    ẋᶜ = investment
    q̇ = r * q - allocation.pᶜ
    v̇ᵈ = r * vᵈ - allocation.profit
    v̇ᶜ = r * vᶜ - cleanprofit(allocation.pᶜ, xᶜ, investment, clean)
    λ̇xᶜ = r * λxᶜ - ∂w[1] + λq * ∂p[1] + λvᵈ * ∂π[1] + λvᶜ * ∂πᶜ[1]
    λ̇q = ((1 - λvᶜ) * q - λxᶜ) / clean.ξ
    λ̇vᵈ = -∂w[2] + λq * ∂p[2] + λvᵈ * ∂π[2] + λvᶜ * ∂πᶜ[2]
    λ̇vᶜ = -∂w[3] + λq * ∂p[3] + λvᵈ * ∂π[3] + λvᶜ * ∂πᶜ[3]
    SA.SVector(ẋᶜ, q̇, v̇ᵈ, v̇ᶜ, λ̇xᶜ, λ̇q, λ̇vᵈ, λ̇vᶜ)
end

# Clean capacity is predetermined; positive initial private valuations are free.
initialboundary(u::SA.StaticVector{8}, parameters::CommittedParameters) = SA.SVector(u[1] - parameters.xᶜ₀, u[6], u[7], u[8])

"Stationary continuation at q=c; match the terminal-value derivative along the stationary family."
function terminalboundary(u::SA.StaticVector{8}, parameters::CommittedParameters)
    model = parameters.model
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    allocation, ∂f, ∂g = committedtail(model, xᶜ, vᵈ, q)
    stationarity = (∂g[1] - λxᶜ - q * λvᶜ) * ∂f[2] - (∂g[2] - λvᵈ) * ∂f[1]
    SA.SVector(q - model.clean.c, vᵈ - allocation.profit / model.household.r, vᶜ - q * xᶜ, stationarity)
end
