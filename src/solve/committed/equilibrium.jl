"Labour, energy demand and output at a given energy–labour ratio, with collateral derivatives."
struct ProductionAllocation{T}
    z::T
    n::T
    p::T
    x::T
    y::T
    nz::T
    nv::T
    pz::T
    pv::T
    xz::T
    xv::T
    yz::T
    yv::T
    nvᶜ::T
    pvᶜ::T
    xvᶜ::T
    yvᶜ::T
end

struct CommittedAllocation{T}
    z::T
    n::T
    ω::T
    p::T
    pᵈ::T
    pᶜ::T
    x::T
    xᵈ::T
    xᶜ::T
    y::T
    L::T
    L̄::T
    μ::T
    vᵈ::T
    vᶜ::T
    q::T
    a::T
    τ::T
    h::T
    e::T
    investment::T
    welfare::T
    payoff::T
    profit::T
end

"Solve a positive scalar market-clearing equation using log coordinates."
function committedroot(residual, initial)
    problem = Roots.ZeroProblem(z -> residual(exp(z)), log(initial))
    exp(Roots.solve!(Roots.init(problem, Roots.Order1(), Roots.Bisection())))
end

function productionallocation(model, z, vᵈ, vᶜ)
    @unpack household, firm, bank = model
    ϕ = inversefrisch(household)
    L̄ = lendinglimit(vᵈ, vᶜ, bank)
    constrained = constrainedlabour(z, L̄, household, firm, bank.δᴸ)
    unconstrained = unconstrainedlabour(z, household, firm, household.r, bank.δᴸ)
    n = min(constrained, unconstrained)
    share = firm.α * z^firm.ρ / f(z, firm)
    if constrained < unconstrained
        nz = -firm.ρ * share * n / ((1 + ϕ) * z)
        nv = n * (1 - bank.κᵈ) * bank.θ / ((1 + ϕ) * bank.κₗ * L̄)
        nvᶜ = n * (1 - bank.κᶜ) * bank.θᶜ / ((1 + ϕ) * bank.κₗ * L̄)
    else
        nz = (1 - firm.ρ) * share * n / (ϕ * z)
        nv, nvᶜ = 0., 0.
    end
    p = energyprice(z, n, household, firm)
    output = y(n, z, firm)
    pz, pv, pvᶜ = p * (ϕ * nz / n + (firm.ρ - 1) / z), p * ϕ * nv / n, p * ϕ * nvᶜ / n
    xz, xv, xvᶜ = n + z * nz, z * nv, z * nvᶜ
    yz, yv, yvᶜ = output * (nz / n + share / z), output * nv / n, output * nvᶜ / n
    ProductionAllocation(promote(z, n, p, z * n, output, nz, nv, pz, pv, xz, xv, yz, yv, nvᶜ, pvᶜ, xvᶜ, yvᶜ)...)
end

committedallocationat(model::FlowModel, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a) = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, 0.)

committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a, sᶜ) = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, cleaninvestment(q, model.clean), dirtyabatement(τ, xᵈ, model.dirty), sᶜ)

committedallocationat(model::FlowModel, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a, investment, h) = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, investment, h, 0.)

function committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a, investment, h, sᶜ)
    @unpack household, firm, bank, dirty, clean = model
    @unpack z, n, p, x, y = production
    welfare = w(n, xᵈ, h, investment, xᶜ, y, household, dirty, clean, model.government, model.climate, sᶜ)
    pᵈ, pᶜ = p .* energymarginals(xᵈ, xᶜ, model.energy)
    profit = dirtyprofit(pᵈ, τ, xᵈ, h, dirty)
    payoff = governmentpayoff(welfare, τ, model.government)
    ω = wage(z, n, household)
    L = liquidity(z, n, household, firm, bank.δᴸ)
    μ = max(shadowcost(z, n, household, firm, bank.δᴸ, household.r), 0.)
    CommittedAllocation(promote(z, n, ω, p, pᵈ, pᶜ, x, xᵈ, xᶜ, y, L, lendinglimit(vᵈ, vᶜ, bank), μ, vᵈ, vᶜ, q, a, τ, h, dirty.η * xᵈ - h, investment, welfare, payoff, profit)...)
end

"Payoff, clean price and dirty profit derivatives with respect to (xᶜ,vᵈ,vᶜ,a)."
function committedderivatives(model::FlowModel, allocation)
    ∂w, ∂p, ∂π, ∂e = committedderivatives(model, allocation, 0.)
    ∂w, ∂p, ∂π
end

function committedderivatives(model, allocation, sᶜ::Real)
    active = allocation.τ > 0. || allocation.a <= allocation.e
    capacity = allocation.xᵈ >= model.dirty.kᵈ
    committedderivatives(model, allocation, dirtyresponses(model.dirty, active, capacity), sᶜ)
end

function committedderivatives(model::FlowModel, allocation, responses::Tuple)
    ∂w, ∂p, ∂π, ∂e = committedderivatives(model, allocation, responses, 0.)
    ∂w, ∂p, ∂π
end

function committedderivatives(model, allocation, responses::Tuple, sᶜ)
    @unpack household, dirty = model
    production = productionallocation(model, allocation.z, allocation.vᵈ, allocation.vᶜ)
    χ, issuancesupply, τp, τa = responses
    gᵈ, gᶜ = energymarginals(allocation.xᵈ, allocation.xᶜ, model.energy)
    hessian = energyhessian(allocation.xᵈ, allocation.xᶜ, model.energy)
    jacobian = SA.SMatrix{2, 2}(production.xz, -χ * gᵈ * production.pz, -gᵈ, 1. - χ * production.p * hessian[1, 1])
    forcing = SA.SMatrix{2, 4}(gᶜ, χ * production.p * hessian[1, 2], -production.xv, χ * gᵈ * production.pv, -production.xvᶜ, χ * gᵈ * production.pvᶜ, 0., issuancesupply)
    derivatives = jacobian \ forcing
    ∂z, ∂xᵈ = SA.SVector{4}(derivatives[1, :]), SA.SVector{4}(derivatives[2, :])
    ∂n = production.nz * ∂z + SA.SVector(0., production.nv, production.nvᶜ, 0.)
    ∂p = production.pz * ∂z + SA.SVector(0., production.pv, production.pvᶜ, 0.)
    ∂pᵈ = gᵈ * ∂p + production.p * (hessian[1, 1] * ∂xᵈ + hessian[1, 2] * SA.SVector(1., 0., 0., 0.))
    ∂pᶜ = gᶜ * ∂p + production.p * (hessian[2, 1] * ∂xᵈ + hessian[2, 2] * SA.SVector(1., 0., 0., 0.))
    ∂τ = τp * ∂pᵈ + τa * SA.SVector(0., 0., 0., 1.)
    ∂h = abatementresponse(∂τ, dirty)
    ∂e = dirty.η * ∂xᵈ - ∂h
    ∂y = production.yz * ∂z + SA.SVector(0., production.yv, production.yvᶜ, 0.)
    damage, ∂ed, ∂sd = damages(allocation.e, sᶜ, model.climate)
    ∂w = (1 - damage) * ∂y - household.ν * allocation.n^inversefrisch(household) * ∂n - model.government.υ * allocation.xᵈ * ∂xᵈ - marginalabatementcost(allocation.h, dirty) * ∂h - ∂ed * allocation.y * ∂e - model.government.κτ * allocation.τ * ∂τ
    ∂π = allocation.xᵈ * ∂pᵈ - allocation.e * ∂τ
    ∂w, ∂pᶜ, ∂π, ∂e
end
