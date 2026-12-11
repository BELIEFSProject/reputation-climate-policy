function energyresidual(z, (model, xᵈ, xᶜ, b))
    productionallocation(model, z, b).x - energyaggregate(xᵈ, xᶜ, model.energy)
end

"Clear labour and composite-energy demand for supplied dirty and clean quantities."
energyallocation(model, xᵈ, xᶜ, vᵈ, vᶜ) = energyallocation(model, xᵈ, xᶜ, collateral(model.bank, vᵈ, vᶜ))

function energyallocation(model, xᵈ, xᶜ, b)
    residual = Base.Fix2(energyresidual, (model, xᵈ, xᶜ, b))
    z = positivezero(residual, 1.)
    productionallocation(model, z, b)
end

"A supplied dirty price determines dirty supply, composite energy and the energy–labour ratio directly."
function priceinputs(pᵈ, (model, xᶜ, _, taxrule))
    τ = taxrule(pᵈ)
    xᵈ = dirtyoutput(pᵈ, τ, model.dirty)

    x = energyaggregate(xᵈ, xᶜ, model.energy)
    p = pᵈ / first(energymarginals(xᵈ, xᶜ, model.energy))

    inputratio(p, x, model), x, xᵈ, τ
end

function priceallocation(pᵈ, parameters, smoothing=0.)
    model, _, b, _ = parameters
    z, _, xᵈ, τ = priceinputs(pᵈ, parameters)
    collateralproduction(model, z, b, smoothing), xᵈ, τ
end

function dirtypriceresidual(pᵈ, parameters, smoothing=0.)
    model, _, b, _ = parameters
    @unpack household, firm, bank = model
    z, x, _, _ = priceinputs(pᵈ, parameters)
    constrained = constrainedlabour(z, lendinglimit(b, bank), household, firm, bank.δᴸ)
    unconstrained = unconstrainedlabour(z, household, firm, household.r, bank.δᴸ)
    n = creditlabour(constrained, unconstrained, unconstrained - constrained, smoothing)
    z * n - x
end

"Clear dirty-energy supply against its sector price; taxrule gives the expected levy."
cesallocation(model::CumulativeModel, xᶜ, vᵈ, vᶜ, q, taxrule) = cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule, model.climate.m₀)

function cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule, m)
    production, xᵈ, τ = clearenergy(model, xᶜ, collateral(model.bank, vᵈ, vᶜ), taxrule)
    h = dirtyabatement(τ, xᵈ, model.dirty)
    a = τ == 0. ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - h
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, m)
end

function clearenergy(model, xᶜ, b, taxrule, smoothing=0.)
    parameters = (model, xᶜ, b, taxrule)
    pᵈ = positivezero(pᵈ -> dirtypriceresidual(pᵈ, parameters, smoothing), model.dirty.γᵈ * model.dirty.kᵈ)
    priceallocation(pᵈ, parameters, smoothing)
end

function untaxedcollateralallocation(model, xᶜ, q, b, m, smoothing=0.)
    production, xᵈ, τ = clearenergy(model, xᶜ, b, Base.Returns(zero(b)), smoothing)
    collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, model.dirty.η * model.dirty.kᵈ, cleaninvestment(q, model.clean), zero(xᵈ), m)
end

committedtaxallocation(model::CumulativeModel, xᶜ, vᵈ, vᶜ, q, τ) = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ, model.climate.m₀)
committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ, m) = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> τ, m)

committedallocation(model::CumulativeModel, xᶜ, vᵈ, vᶜ, q, a) = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, model.climate.m₀)

function committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, m)
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty), m)
    committedwithissuance(allocation, a)
end

function committedallocation(model::GeneralEquilibriumModel{H, F, E, D}, xᶜ, vᵈ, vᶜ, q, a, m) where {H, F, E, D <: UnabatedDirtyEnergy}
    # Without direct abatement, zero issuance shuts dirty production down.
    if a == 0.
        production = energyallocation(model, 0., xᶜ, vᵈ, vᶜ)
        return committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, 0., Inf, a, m)
    end
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty), m)
    committedwithissuance(allocation, a)
end

terminalallocation(ratio, parameters::Tuple) = terminalallocation(ratio, parameters...)
terminalallocation(ratio, model::CumulativeModel, τ, r, c) = terminalallocation(ratio, model, τ, r, c, model.climate.m₀)

terminalallocation(ratio, model::AbstractModel, τ::Real, r, c, m) = terminalallocation(ratio, model, Base.Returns(τ), r, c, m)

function terminalallocation(ratio, model::AbstractModel, taxrule, r, c, m)
    gᵈ, gᶜ = energymarginals(ratio, 1., model.energy)
    p = r * c / gᶜ
    τ = taxrule(p * gᵈ)
    xᵈ = dirtyoutput(p * gᵈ, τ, model.dirty)
    xᶜ = xᵈ / ratio
    vᵈ = dirtyprofit(p * gᵈ, τ, xᵈ, model.dirty) / r
    vᶜ = c * xᶜ

    x = energyaggregate(xᵈ, xᶜ, model.energy)
    z = inputratio(p, x, model)
    production = productionallocation(model, z, vᵈ, vᶜ)

    h = dirtyabatement(τ, xᵈ, model.dirty)
    a = τ > 0. ? model.dirty.η * xᵈ - h : model.dirty.η * model.dirty.kᵈ
    return committedallocationat(model, xᶜ, vᵈ, vᶜ, c, production, xᵈ, τ, a, m)
end

function stationaryresidual(ratio, parameters)
    allocation = terminalallocation(ratio, parameters)
    allocation.x - energyaggregate(allocation.xᵈ, allocation.xᶜ, first(parameters).energy)
end

"Stationary reference at pᶜ=rc, with dirty/clean input ratio as the scalar unknown."
function committedstationary(model::CumulativeModel, τ)
    committedstationary(model, τ, model.climate.m₀)
end
function committedstationary(model, τ, m)
    parameters = (model, τ, model.household.r, model.clean.c, m)
    residual = z -> stationaryresidual(exp(z), parameters)

    bracket = expandingbracket(residual, -5., 5., 5., 20)
    if isnothing(bracket)
        error("Could not bracket the stationary dirty/clean input ratio.")
    end

    ratio = exp(Roots.find_zero(residual, bracket, Roots.Bisection()))
    terminalallocation(ratio, parameters)
end

committedhamiltonian(allocation::CommittedAllocation, λq, λvᵈ, λvᶜ) = allocation.payoff - (λq + allocation.xᶜ * λvᶜ) * allocation.pᶜ - λvᵈ * allocation.profit
committedhamiltonian(allocation::CommittedAllocation, λq, λvᵈ, λvᶜ, λm) = committedhamiltonian(allocation, λq, λvᵈ, λvᶜ) + λm * allocation.e

function committedpolicy(model::CumulativeModel, u::SA.StaticVector{8})
    state = committedstate(u)
    committedpolicy(model, state.xᶜ, state.vᵈ, state.vᶜ, state.q, state.λq, state.λvᵈ, state.λvᶜ)
end

function committedpolicy(model::CumulativeModel, u::SA.StaticVector{10})
    state = committedstate(u)
    committedpolicy(model, state.xᶜ, state.vᵈ, state.vᶜ, state.q, state.λq, state.λvᵈ, state.λvᶜ, state.m, state.λm)
end

function committedhamiltonianderivative(a, (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, m, λm))
    allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, m)
    ∂w, ∂p, ∂π, ∂e = committedderivatives(model, allocation, m)
    ∂w[4] - (λq + xᶜ * λvᶜ) * ∂p[4] - λvᵈ * ∂π[4] + λm * ∂e[4]
end

function committedissuancefoc(parameters, upper)
    boundedstationarypoint(Base.Fix2(committedhamiltonianderivative, parameters), zero(upper), upper)
end

function committedpolicy(model::CumulativeModel, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
    allocation, ∂w, ∂p, ∂π, ∂e = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, model.climate.m₀, 0.)
    allocation, ∂w, ∂p, ∂π
end

"Maximise the concave Hamiltonian with a bracketed derivative root and explicit bound comparisons."
function committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, m, λm)
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, 0., m)
    upper = model.dirty.η * untaxed.xᵈ
    parameters = (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, m, λm)
    issuance = committedissuancefoc(parameters, upper)
    allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, issuance, m)
    value = committedhamiltonian(allocation, λq, λvᵈ, λvᶜ, λm)
    abated = committedallocation(model, xᶜ, vᵈ, vᶜ, q, 0., m)
    abatedvalue = committedhamiltonian(abated, λq, λvᵈ, λvᶜ, λm)
    if abatedvalue > value
        allocation, value = abated, abatedvalue
    end
    # All issuance above untaxed emissions gives the same allocation; retain unused permits at zero levy.
    if committedhamiltonian(untaxed, λq, λvᵈ, λvᶜ, λm) >= value
        allocation = untaxed
    end
    ∂w, ∂p, ∂π, ∂e = committedderivatives(model, allocation, m)
    allocation, ∂w, ∂p, ∂π, ∂e
end

function terminalpriceresidual(xᵈ, (model, xᶜ, b, q))
    production = energyallocation(model, xᵈ, xᶜ, b)
    production.p * last(energymarginals(xᵈ, xᶜ, model.energy)) - model.household.r * q
end

terminalvalue(allocation::CommittedAllocation, model::CumulativeModel) = allocation.payoff / model.household.r

function committedtail(model::CumulativeModel, xᶜ, vᵈ, q)
    allocation, ∂f, ∂g, ∂τ, ∂e, ∂y = committedtail(model, xᶜ, vᵈ, q, 0.)
    allocation, ∂f, ∂g, ∂τ, ∂e
end

"Stationary private allocation and current payoff derivatives in (xᶜ,vᵈ,q), holding carbon fixed."
function committedtail(model, xᶜ, vᵈ, q, m)
    r = model.household.r
    wd, wc = collateralweights(model.bank)
    vᶜ = q * xᶜ
    b = wd * vᵈ + wc * vᶜ
    tail, ∂pᵈ, _, ∂y, ∂w, ∂τ, ∂e = stationarytail(model, xᶜ, b, q, m)
    production = productionallocation(model, tail.z, b)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, tail.xᵈ, tail.τ, tail.a, 0., tail.h, m)
    jacobian = SA.SMatrix{3, 3}(1., wc * q, 0., 0., wd, 0., 0., wc * xᶜ, 1.)
    ∂f = SA.SVector(0., 1., 0.) - transpose(jacobian) * (tail.xᵈ * ∂pᵈ - tail.e * ∂τ) / r
    allocation, ∂f, transpose(jacobian) * ∂w / r, transpose(jacobian) * ∂τ, transpose(jacobian) * ∂e, transpose(jacobian) * ∂y
end

"Private stationary allocation from pᶜ=rq, extended smoothly outside the issuance bounds for terminal matching."
function stationarytail(model, xᶜ, b, q, m)
    r = model.household.r
    xᵈ = positivezero(Base.Fix2(terminalpriceresidual, (model, xᶜ, b, q)), model.dirty.kᵈ / 2)
    production = energyallocation(model, xᵈ, xᶜ, b)
    gᵈ, gᶜ = energymarginals(xᵈ, xᶜ, model.energy)
    hessian = energyhessian(xᵈ, xᶜ, model.energy)
    τ = (production.p * gᵈ - model.dirty.γᵈ * xᵈ) / model.dirty.η
    h = abatementresponse(τ, model.dirty)
    allocation = collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, model.dirty.η * xᵈ - h, 0., h, m)
    jacobian = SA.SMatrix{2, 2}(production.xz, production.pz * gᶜ, -gᵈ, production.p * hessian[2, 1])
    forcing = SA.SMatrix{2, 3}(gᶜ, -production.p * hessian[2, 2], -production.xb, -production.pb * gᶜ, 0., r)
    derivatives = jacobian \ forcing
    ∂z, ∂xᵈ = SA.SVector{3}(derivatives[1, :]), SA.SVector{3}(derivatives[2, :])
    ∂n = production.nz * ∂z + SA.SVector(0., production.nb, 0.)
    ∂p = production.pz * ∂z + SA.SVector(0., production.pb, 0.)
    ∂pᵈ = gᵈ * ∂p + production.p * (hessian[1, 1] * ∂xᵈ + hessian[1, 2] * SA.SVector(1., 0., 0.))
    ∂τ = (∂pᵈ - model.dirty.γᵈ * ∂xᵈ) / model.dirty.η
    ∂h = abatementresponse(∂τ, model.dirty)
    ∂e = model.dirty.η * ∂xᵈ - ∂h
    ∂y = production.yz * ∂z + SA.SVector(0., production.yb, 0.)
    ∂w = d(m, model.climate) * ∂y - model.household.ν * production.n^inversefrisch(model.household) * ∂n - model.government.υ * xᵈ * ∂xᵈ - marginalabatementcost(h, model.dirty) * ∂h - model.government.κτ * τ * ∂τ
    allocation, ∂pᵈ, ∂xᵈ, ∂y, ∂w, ∂τ, ∂e
end
