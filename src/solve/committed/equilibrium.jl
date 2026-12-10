"Labour, energy demand and output at a given energy–labour ratio, with collateral derivatives."
struct ProductionAllocation{T}
    z::T
    n::T
    p::T
    x::T
    y::T
    nz::T
    nb::T
    pz::T
    pb::T
    xz::T
    xb::T
    yz::T
    yb::T
end

struct CollateralAllocation{T}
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
    b::T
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

function ProductionAllocation(values::AbstractVector{T}) where T
    ProductionAllocation{T}(values...)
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

function CommittedAllocation(values::AbstractVector{T}) where T
    CommittedAllocation{T}(values...)
end

function committedwithissuance(allocation::CommittedAllocation, issuance)
    if allocation.a == issuance
        return allocation
    end
    CommittedAllocation(SA.SVector(allocation.z, allocation.n, allocation.ω, allocation.p, allocation.pᵈ, allocation.pᶜ, allocation.x, allocation.xᵈ, allocation.xᶜ, allocation.y, allocation.L, allocation.L̄, allocation.μ, allocation.vᵈ, allocation.vᶜ, allocation.q, issuance, allocation.τ, allocation.h, allocation.e, allocation.investment, allocation.welfare, allocation.payoff, allocation.profit))
end

@inline function committedstate(u::SA.StaticVector{8})
    xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = u
    (; xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ)
end

@inline function committedstate(u::SA.StaticVector{10})
    xᶜ, q, vᵈ, vᶜ, sᶜ, λxᶜ, λq, λvᵈ, λvᶜ, λsᶜ = u
    (; xᶜ, q, vᵈ, vᶜ, sᶜ, λxᶜ, λq, λvᵈ, λvᶜ, λsᶜ)
end

@inline function cumulativecommittedstate(; xᶜ, q, vᵈ, vᶜ, sᶜ, λxᶜ, λq, λvᵈ, λvᶜ, λsᶜ)
    SA.SVector(xᶜ, q, vᵈ, vᶜ, sᶜ, λxᶜ, λq, λvᵈ, λvᶜ, λsᶜ)
end

@inline function flowcommittedstate(; xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ)
    SA.SVector(xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ)
end

"Solve a positive scalar market-clearing equation using log coordinates."
function committedroot(residual, initial)
    problem = Roots.ZeroProblem(z -> residual(exp(z)), log(initial))
    exp(Roots.solve!(Roots.init(problem, Roots.Order1(), Roots.Bisection())))
end

productionallocation(model, z, vᵈ, vᶜ) = productionallocation(model, z, collateral(model.bank, vᵈ, vᶜ))

productionallocation(model, z, b) = collateralproduction(model, z, b, 0.)

function collateralproduction(model, z, b, smoothing)
    @unpack household, firm, bank = model
    ϕ = inversefrisch(household)
    L̄ = lendinglimit(b, bank)
    constrained = constrainedlabour(z, L̄, household, firm, bank.δᴸ)
    unconstrained = unconstrainedlabour(z, household, firm, household.r, bank.δᴸ)
    share = firm.α * z^firm.ρ / f(z, firm)
    constrainedz = -firm.ρ * share * constrained / ((1 + ϕ) * z)
    unconstrainedz = (1 - firm.ρ) * share * unconstrained / (ϕ * z)
    constrainedb = constrained / ((1 + ϕ) * bank.κₗ * L̄)
    gap = unconstrained - constrained
    if abs(gap) < smoothing
        # A smooth minimum near credit clearing. Outside this interval the allocation is exact.
        n = (constrained + unconstrained - (gap^2 + smoothing^2) / (2smoothing)) / 2
        weight = (1 + gap / smoothing) / 2
        nz, nb = weight * constrainedz + (1 - weight) * unconstrainedz, weight * constrainedb
    elseif gap > 0.
        n, nz, nb = constrained, constrainedz, constrainedb
    else
        n, nz, nb = unconstrained, unconstrainedz, zero(unconstrained)
    end
    p = energyprice(z, n, household, firm)
    output = y(n, z, firm)
    pz, pb = p * (ϕ * nz / n + (firm.ρ - 1) / z), p * ϕ * nb / n
    xz, xb = n + z * nz, z * nb
    yz, yb = output * (nz / n + share / z), output * nb / n
    ProductionAllocation(SA.SVector(z, n, p, z * n, output, nz, nb, pz, pb, xz, xb, yz, yb))
end

committedallocationat(model::FlowModel, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a) = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, 0.)

committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a, sᶜ) = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, cleaninvestment(q, model.clean), dirtyabatement(τ, xᵈ, model.dirty), sᶜ)

committedallocationat(model::FlowModel, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a, investment, h) = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, investment, h, 0.)

function committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production::ProductionAllocation, xᵈ, τ, a, investment, h, sᶜ)
    b = collateral(model.bank, vᵈ, vᶜ)
    CommittedAllocation(SA.SVector(allocationvalues(model, xᶜ, b, q, production, xᵈ, τ, a, investment, h, sᶜ, (vᵈ, vᶜ))...))
end

function collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, a, investment, h, sᶜ)
    CollateralAllocation(promote(allocationvalues(model, xᶜ, b, q, production, xᵈ, τ, a, investment, h, sᶜ, (b,))...)...)
end

function allocationvalues(model, xᶜ, b, q, production, xᵈ, τ, a, investment, h, sᶜ, values::Tuple)
    @unpack household, firm, bank, dirty, clean = model
    @unpack z, n, p, x, y = production
    welfare = w(n, xᵈ, h, investment, xᶜ, y, household, dirty, clean, model.government, model.climate, sᶜ)
    pᵈ, pᶜ = p .* energymarginals(xᵈ, xᶜ, model.energy)
    profit = dirtyprofit(pᵈ, τ, xᵈ, h, dirty)
    payoff = governmentpayoff(welfare, τ, model.government)
    ω = wage(z, n, household)
    L = liquidity(z, n, household, firm, bank.δᴸ)
    μ = max(shadowcost(z, n, household, firm, bank.δᴸ, household.r), 0.)
    (z, n, ω, p, pᵈ, pᶜ, x, xᵈ, xᶜ, y, L, lendinglimit(b, bank), μ, values..., q, a, τ, h, dirty.η * xᵈ - h, investment, welfare, payoff, profit)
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
    wd, wc = collateralweights(model.bank)
    b = collateral(model.bank, allocation.vᵈ, allocation.vᶜ)
    map(collateralderivatives(model, allocation, b, responses, sᶜ)) do gradient
        SA.SVector(gradient[1], wd * gradient[2], wc * gradient[2], gradient[3])
    end
end

function collateralderivatives(model, allocation::CollateralAllocation, sᶜ)
    active = allocation.τ > 0. || allocation.a <= allocation.e
    capacity = allocation.xᵈ >= model.dirty.kᵈ
    collateralderivatives(model, allocation, allocation.b, dirtyresponses(model.dirty, active, capacity), sᶜ)
end

"Payoff, clean price, dirty profit and emissions derivatives in (xᶜ,b,a)."
function collateralderivatives(model, allocation, b, responses::Tuple, sᶜ, smoothing=0.)
    @unpack household, dirty = model
    production = collateralproduction(model, allocation.z, b, smoothing)
    χ, issuancesupply, τp, τa = responses
    gᵈ, gᶜ = energymarginals(allocation.xᵈ, allocation.xᶜ, model.energy)
    hessian = energyhessian(allocation.xᵈ, allocation.xᶜ, model.energy)
    jacobian = SA.SMatrix{2, 2}(production.xz, -χ * gᵈ * production.pz, -gᵈ, 1. - χ * production.p * hessian[1, 1])
    forcing = SA.SMatrix{2, 3}(gᶜ, χ * production.p * hessian[1, 2], -production.xb, χ * gᵈ * production.pb, 0., issuancesupply)
    derivatives = jacobian \ forcing
    ∂z, ∂xᵈ = SA.SVector{3}(derivatives[1, :]), SA.SVector{3}(derivatives[2, :])
    ∂n = production.nz * ∂z + SA.SVector(0., production.nb, 0.)
    ∂p = production.pz * ∂z + SA.SVector(0., production.pb, 0.)
    ∂pᵈ = gᵈ * ∂p + production.p * (hessian[1, 1] * ∂xᵈ + hessian[1, 2] * SA.SVector(1., 0., 0.))
    ∂pᶜ = gᶜ * ∂p + production.p * (hessian[2, 1] * ∂xᵈ + hessian[2, 2] * SA.SVector(1., 0., 0.))
    ∂τ = τp * ∂pᵈ + τa * SA.SVector(0., 0., 1.)
    ∂h = abatementresponse(∂τ, dirty)
    ∂e = dirty.η * ∂xᵈ - ∂h
    ∂y = production.yz * ∂z + SA.SVector(0., production.yb, 0.)
    damage, ∂ed, _ = damages(allocation.e, sᶜ, model.climate)
    ∂w = (1 - damage) * ∂y - household.ν * allocation.n^inversefrisch(household) * ∂n - model.government.υ * allocation.xᵈ * ∂xᵈ - marginalabatementcost(allocation.h, dirty) * ∂h - ∂ed * allocation.y * ∂e - model.government.κτ * allocation.τ * ∂τ
    ∂π = allocation.xᵈ * ∂pᵈ - allocation.e * ∂τ
    ∂w, ∂pᶜ, ∂π, ∂e
end
