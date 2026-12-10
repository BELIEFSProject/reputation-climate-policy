function energyresidual(z, (model, xᵈ, xᶜ, b))
    productionallocation(model, z, b).x - energyaggregate(xᵈ, xᶜ, model.energy)
end

"Clear labour and composite-energy demand for supplied dirty and clean quantities."
energyallocation(model, xᵈ, xᶜ, vᵈ, vᶜ) = energyallocation(model, xᵈ, xᶜ, collateral(model.bank, vᵈ, vᶜ))

function energyallocation(model, xᵈ, xᶜ, b)
    residual = Base.Fix2(energyresidual, (model, xᵈ, xᶜ, b))
    z = committedroot(residual, 1.)
    productionallocation(model, z, b)
end

"A supplied dirty price determines dirty supply, composite energy and the energy–labour ratio directly."
function priceallocation(pᵈ, (model, xᶜ, b, taxrule), smoothing=0.)
    τ = taxrule(pᵈ)
    xᵈ = dirtyoutput(pᵈ, τ, model.dirty)
    x = energyaggregate(xᵈ, xᶜ, model.energy)
    p = pᵈ / first(energymarginals(xᵈ, xᶜ, model.energy))
    z = inputratio(p, x, model)
    collateralproduction(model, z, b, smoothing), xᵈ, τ
end

function dirtypriceresidual(pᵈ, parameters, smoothing=0.)
    model, xᶜ, _, _ = parameters
    production, xᵈ, _ = priceallocation(pᵈ, parameters, smoothing)
    production.x - energyaggregate(xᵈ, xᶜ, model.energy)
end

"Clear dirty-energy supply against its sector price; taxrule gives the expected levy."
cesallocation(model::FlowModel, xᶜ, vᵈ, vᶜ, q, taxrule) = cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule, 0.)

function cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule, sᶜ)
    production, xᵈ, τ = clearenergy(model, xᶜ, collateral(model.bank, vᵈ, vᶜ), taxrule)
    h = dirtyabatement(τ, xᵈ, model.dirty)
    a = τ == 0. ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - h
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, sᶜ)
end

function clearenergy(model, xᶜ, b, taxrule, smoothing=0.)
    parameters = (model, xᶜ, b, taxrule)
    pᵈ = committedroot(pᵈ -> dirtypriceresidual(pᵈ, parameters, smoothing), model.dirty.γᵈ * model.dirty.kᵈ)
    priceallocation(pᵈ, parameters, smoothing)
end

function untaxedcollateralallocation(model, xᶜ, q, b, sᶜ, smoothing=0.)
    production, xᵈ, τ = clearenergy(model, xᶜ, b, Base.Returns(zero(b)), smoothing)
    collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, model.dirty.η * model.dirty.kᵈ, cleaninvestment(q, model.clean), zero(xᵈ), sᶜ)
end

committedtaxallocation(model::FlowModel, xᶜ, vᵈ, vᶜ, q, τ) = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ, 0.)
committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ, sᶜ) = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> τ, sᶜ)

committedallocation(model::FlowModel, xᶜ, vᵈ, vᶜ, q, a) = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, 0.)

function committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, sᶜ)
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty), sᶜ)
    committedwithissuance(allocation, a)
end

function committedallocation(model::GeneralEquilibriumModel{H, F, E, D}, xᶜ, vᵈ, vᶜ, q, a, sᶜ) where {H, F, E, D <: UnabatedDirtyEnergy}
    # Without direct abatement, zero issuance shuts dirty production down.
    if a == 0.
        production = energyallocation(model, 0., xᶜ, vᵈ, vᶜ)
        return committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, 0., Inf, a, sᶜ)
    end
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty), sᶜ)
    committedwithissuance(allocation, a)
end

terminalallocation(ratio, parameters::Tuple) = terminalallocation(ratio, parameters...)
terminalallocation(ratio, model::FlowModel, τ, r, c) = terminalallocation(ratio, model, τ, r, c, 0.)

terminalallocation(ratio, model::AbstractModel, τ::Real, r, c, sᶜ) = terminalallocation(ratio, model, Base.Returns(τ), r, c, sᶜ)

function terminalallocation(ratio, model::AbstractModel, taxrule, r, c, sᶜ)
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
    a = τ == 0. ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - h
    return committedallocationat(model, xᶜ, vᵈ, vᶜ, c, production, xᵈ, τ, a, sᶜ)
end

function stationaryresidual(ratio, parameters)
    allocation = terminalallocation(ratio, parameters)
    allocation.x - energyaggregate(allocation.xᵈ, allocation.xᶜ, first(parameters).energy)
end

"Stationary reference at pᶜ=rc, with dirty/clean input ratio as the scalar unknown."
committedstationary(model::FlowModel, τ) = committedstationary(model, τ, 0.)

function committedstationary(model, τ, sᶜ)
    parameters = (model, τ, model.household.r, model.clean.c, sᶜ)
    residual = z -> stationaryresidual(exp(z), parameters)
    lower, upper = -5., 5.
    for _ in 1:20
        if signbit(residual(lower)) != signbit(residual(upper))
            ratio = exp(Roots.find_zero(residual, (lower, upper), Roots.Bisection()))
            return terminalallocation(ratio, parameters)
        end
        lower -= 5
        upper += 5
    end
    error("Could not bracket the stationary dirty/clean input ratio.")
end

committedhamiltonian(allocation::CommittedAllocation, λq, λvᵈ, λvᶜ) = allocation.payoff - (λq + allocation.xᶜ * λvᶜ) * allocation.pᶜ - λvᵈ * allocation.profit
committedhamiltonian(allocation::CommittedAllocation, λq, λvᵈ, λvᶜ, λsᶜ) = committedhamiltonian(allocation, λq, λvᵈ, λvᶜ) + λsᶜ * allocation.e

function committedpolicy(model::FlowModel, u::SA.StaticVector{8})
    state = committedstate(u)
    committedpolicy(model, state.xᶜ, state.vᵈ, state.vᶜ, state.q, state.λq, state.λvᵈ, state.λvᶜ)
end

function committedpolicy(model::CumulativeModel, u::SA.StaticVector{10})
    state = committedstate(u)
    committedpolicy(model, state.xᶜ, state.vᵈ, state.vᶜ, state.q, state.λq, state.λvᵈ, state.λvᶜ, state.sᶜ, state.λsᶜ)
end

function committedhamiltonianderivative(a, (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, sᶜ, λsᶜ))
    allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, sᶜ)
    ∂w, ∂p, ∂π, ∂e = committedderivatives(model, allocation, sᶜ)
    ∂w[4] - (λq + xᶜ * λvᶜ) * ∂p[4] - λvᵈ * ∂π[4] + λsᶜ * ∂e[4]
end

function committedjointallocation(variables, (model, xᶜ, vᵈ, vᶜ, q, sᶜ))
    a, pᵈ = variables
    τ = permitprice(a, pᵈ, model.dirty)
    xᵈ = dirtyoutput(pᵈ, τ, model.dirty)
    x = energyaggregate(xᵈ, xᶜ, model.energy)
    p = pᵈ / first(energymarginals(xᵈ, xᶜ, model.energy))
    z = inputratio(p, x, model)
    production = productionallocation(model, z, vᵈ, vᶜ)
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, sᶜ)
end

function committedjointresidual(variables, (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, sᶜ, λsᶜ))
    allocation = committedjointallocation(variables, (model, xᶜ, vᵈ, vᶜ, q, sᶜ))
    ∂w, ∂p, ∂π, ∂e = committedderivatives(model, allocation, sᶜ)
    market = allocation.x - energyaggregate(allocation.xᵈ, xᶜ, model.energy)
    foc = ∂w[4] - (λq + xᶜ * λvᶜ) * ∂p[4] - λvᵈ * ∂π[4] + λsᶜ * ∂e[4]
    SA.SVector(market / max(allocation.x, xᶜ, 1.), foc / max(abs(allocation.payoff), 1.))
end

function committedissuancefoc(parameters, upper)
    issuanceroot(Base.Fix2(committedhamiltonianderivative, parameters), upper)
end

issuanceroot(derivative, upper) = issuanceroot(derivative, zero(upper), upper)

function issuanceroot(derivative, lower, upper)
    if derivative(lower) <= zero(upper)
        return lower
    end
    upperinterior = upper * (1 - sqrt(eps(one(upper))))
    if derivative(upperinterior) >= zero(upper)
        return upper
    end
    Roots.find_zero(derivative, (lower, upperinterior), Roots.A42(); xtol = 1e-12)
end

function committedjointvariables(transformed, upper)
    issuance = upper * (1 + tanh(transformed[1])) / 2
    dirtyprice = exp(transformed[2])
    SA.SVector(issuance, dirtyprice)
end

function committedjointtransformedresidual(transformed, (parameters, upper))
    committedjointresidual(committedjointvariables(transformed, upper), parameters)
end

function committedjointissuance(parameters, upper, untaxed)
    transformed = SA.SVector(zero(upper), log(untaxed.pᵈ))
    problem = SciMLBase.NonlinearProblem(committedjointtransformedresidual, transformed, (parameters, upper))
    solution = NonlinearSolve.solve(problem, NonlinearSolve.NewtonRaphson(; autodiff = ADTypes.AutoFiniteDiff()); abstol = 1e-10, reltol = 1e-10, maxiters = 12)
    if !SciMLBase.successful_retcode(solution)
        return nothing
    end
    variables = committedjointvariables(solution.u, upper)
    issuance, dirtyprice = variables
    if !(zero(upper) <= issuance <= upper) || !isfinite(dirtyprice)
        return nothing
    end
    allocation = committedjointallocation(variables, (parameters[1], parameters[2], parameters[3], parameters[4], parameters[5], parameters[9]))
    residual = committedjointresidual(variables, parameters)
    if maximum(abs, residual) > 1e-8 || abs(allocation.a - allocation.e) > 1e-7
        return nothing
    end
    allocation
end

function committedpolicy(model::FlowModel, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
    allocation, ∂w, ∂p, ∂π, ∂e = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, 0., 0.)
    allocation, ∂w, ∂p, ∂π
end

"Maximise the concave Hamiltonian with a bracketed derivative root and explicit bound comparisons."
function committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, sᶜ, λsᶜ)
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, 0., sᶜ)
    upper = model.dirty.η * untaxed.xᵈ
    parameters = (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, sᶜ, λsᶜ)
    allocation = model isa CumulativeModel ? nothing : committedjointissuance(parameters, upper, untaxed)
    if isnothing(allocation)
        issuance = committedissuancefoc(parameters, upper)
        allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, issuance, sᶜ)
    end
    value = committedhamiltonian(allocation, λq, λvᵈ, λvᶜ, λsᶜ)
    abated = committedallocation(model, xᶜ, vᵈ, vᶜ, q, 0., sᶜ)
    abatedvalue = committedhamiltonian(abated, λq, λvᵈ, λvᶜ, λsᶜ)
    if abatedvalue > value
        allocation, value = abated, abatedvalue
    end
    # All issuance above untaxed emissions gives the same allocation; retain unused permits at zero levy.
    if committedhamiltonian(untaxed, λq, λvᵈ, λvᶜ, λsᶜ) >= value
        allocation = untaxed
    end
    ∂w, ∂p, ∂π, ∂e = committedderivatives(model, allocation, sᶜ)
    allocation, ∂w, ∂p, ∂π, ∂e
end

function terminalpriceresidual(xᵈ, (model, xᶜ, b, q))
    production = energyallocation(model, xᵈ, xᶜ, b)
    production.p * last(energymarginals(xᵈ, xᶜ, model.energy)) - model.household.r * q
end

terminalvalue(allocation::CommittedAllocation, model::FlowModel) = allocation.payoff / model.household.r

function committedtail(model::FlowModel, xᶜ, vᵈ, q)
    allocation, ∂f, ∂g, ∂τ, ∂e, ∂y = committedtail(model, xᶜ, vᵈ, q, 0.)
    allocation, ∂f, ∂g, ∂τ, ∂e
end

"Stationary private allocation and current payoff derivatives in (xᶜ,vᵈ,q), holding carbon fixed."
function committedtail(model, xᶜ, vᵈ, q, sᶜ)
    r = model.household.r
    wd, wc = collateralweights(model.bank)
    vᶜ = q * xᶜ
    b = wd * vᵈ + wc * vᶜ
    tail, ∂pᵈ, _, ∂y, ∂w, ∂τ, ∂e = stationarytail(model, xᶜ, b, q, sᶜ)
    production = productionallocation(model, tail.z, b)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, tail.xᵈ, tail.τ, tail.a, 0., tail.h, sᶜ)
    jacobian = SA.SMatrix{3, 3}(1., wc * q, 0., 0., wd, 0., 0., wc * xᶜ, 1.)
    ∂f = SA.SVector(0., 1., 0.) - transpose(jacobian) * (tail.xᵈ * ∂pᵈ - tail.e * ∂τ) / r
    allocation, ∂f, transpose(jacobian) * ∂w / r, transpose(jacobian) * ∂τ, transpose(jacobian) * ∂e, transpose(jacobian) * ∂y
end

"Private stationary allocation from pᶜ=rq, extended smoothly outside the issuance bounds for terminal matching."
function stationarytail(model, xᶜ, b, q, sᶜ)
    r = model.household.r
    xᵈ = committedroot(Base.Fix2(terminalpriceresidual, (model, xᶜ, b, q)), model.dirty.kᵈ / 2)
    production = energyallocation(model, xᵈ, xᶜ, b)
    gᵈ, gᶜ = energymarginals(xᵈ, xᶜ, model.energy)
    hessian = energyhessian(xᵈ, xᶜ, model.energy)
    τ = (production.p * gᵈ - model.dirty.γᵈ * xᵈ) / model.dirty.η
    h = abatementresponse(τ, model.dirty)
    allocation = collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, model.dirty.η * xᵈ - h, 0., h, sᶜ)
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
    damage, ∂ed, _ = damages(allocation.e, sᶜ, model.climate)
    ∂w = (1 - damage) * ∂y - model.household.ν * production.n^inversefrisch(model.household) * ∂n - model.government.υ * xᵈ * ∂xᵈ - marginalabatementcost(h, model.dirty) * ∂h - ∂ed * production.y * ∂e - model.government.κτ * τ * ∂τ
    allocation, ∂pᵈ, ∂xᵈ, ∂y, ∂w, ∂τ, ∂e
end
