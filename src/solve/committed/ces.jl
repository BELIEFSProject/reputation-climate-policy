function energyresidual(z, (model, xᵈ, xᶜ, vᵈ, vᶜ))
    productionallocation(model, z, vᵈ, vᶜ).x - energyaggregate(xᵈ, xᶜ, model.energy)
end

"Clear labour and composite-energy demand for supplied dirty and clean quantities."
function energyallocation(model, xᵈ, xᶜ, vᵈ, vᶜ)
    residual = Base.Fix2(energyresidual, (model, xᵈ, xᶜ, vᵈ, vᶜ))
    z = committedroot(residual, 1.)
    productionallocation(model, z, vᵈ, vᶜ)
end

"A supplied dirty price determines dirty supply, composite energy and the energy–labour ratio directly."
function priceallocation(pᵈ, (model, xᶜ, vᵈ, vᶜ, taxrule))
    τ = taxrule(pᵈ)
    xᵈ = dirtyoutput(pᵈ, τ, model.dirty)
    x = energyaggregate(xᵈ, xᶜ, model.energy)
    p = pᵈ / first(energymarginals(xᵈ, xᶜ, model.energy))
    z = inputratio(p, x, model)
    productionallocation(model, z, vᵈ, vᶜ), xᵈ, τ
end

function dirtypriceresidual(pᵈ, parameters)
    production, xᵈ, τ = priceallocation(pᵈ, parameters)
    production.x - energyaggregate(xᵈ, parameters[2], first(parameters).energy)
end

"Clear dirty-energy supply against its sector price; taxrule gives the expected levy."
cesallocation(model::FlowModel, xᶜ, vᵈ, vᶜ, q, taxrule) = cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule, 0.)

function cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule, sᶜ)
    parameters = (model, xᶜ, vᵈ, vᶜ, taxrule)
    pᵈ = committedroot(Base.Fix2(dirtypriceresidual, parameters), model.dirty.γᵈ * model.dirty.kᵈ)
    production, xᵈ, τ = priceallocation(pᵈ, parameters)
    h = dirtyabatement(τ, xᵈ, model.dirty)
    a = τ == 0. ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - h
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a, sᶜ)
end

committedtaxallocation(model::FlowModel, xᶜ, vᵈ, vᶜ, q, τ) = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ, 0.)
committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ, sᶜ) = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> τ, sᶜ)

committedallocation(model::FlowModel, xᶜ, vᵈ, vᶜ, q, a) = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, 0.)

function committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, sᶜ)
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty), sᶜ)
    production = productionallocation(model, allocation.z, vᵈ, vᶜ)
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, allocation.xᵈ, allocation.τ, a, sᶜ)
end

function committedallocation(model::GeneralEquilibriumModel{H, F, E, D}, xᶜ, vᵈ, vᶜ, q, a, sᶜ) where {H, F, E, D <: UnabatedDirtyEnergy}
    # Without direct abatement, zero issuance shuts dirty production down.
    if a == 0.
        production = energyallocation(model, 0., xᶜ, vᵈ, vᶜ)
        return committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, 0., Inf, a, sᶜ)
    end
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty), sᶜ)
    production = productionallocation(model, allocation.z, vᵈ, vᶜ)
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, allocation.xᵈ, allocation.τ, a, sᶜ)
end

terminalallocation(ratio, parameters::Tuple) = terminalallocation(ratio, parameters...)
terminalallocation(ratio, model::FlowModel, τ, r, c) = terminalallocation(ratio, model, τ, r, c, 0.)

function terminalallocation(ratio, model::AbstractModel, τ, r, c, sᶜ)
    gᵈ, gᶜ = energymarginals(ratio, 1., model.energy)
    p = r * c / gᶜ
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
    ratio = committedroot(Base.Fix2(stationaryresidual, parameters), 1.)
    terminalallocation(ratio, parameters)
end

committedhamiltonian(allocation::CommittedAllocation, λq, λvᵈ, λvᶜ) = allocation.payoff - (λq + allocation.xᶜ * λvᶜ) * allocation.pᶜ - λvᵈ * allocation.profit
committedhamiltonian(allocation::CommittedAllocation, λq, λvᵈ, λvᶜ, λsᶜ) = committedhamiltonian(allocation, λq, λvᵈ, λvᶜ) + λsᶜ * allocation.e

committedpolicy(model::FlowModel, u::SA.StaticVector{8}) = committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8])
committedpolicy(model::CumulativeModel, u::SA.StaticVector{10}) = committedpolicy(model, u[1], u[3], u[4], u[2], u[7], u[8], u[9], u[5], u[10])

"Negative of the issuance-dependent Hamiltonian, for bounded scalar minimisation."
function committedobjective(a, (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, sᶜ, λsᶜ))
    allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, sᶜ)
    -committedhamiltonian(allocation, λq, λvᵈ, λvᶜ, λsᶜ)
end

function committedpolicy(model::FlowModel, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
    allocation, ∂w, ∂p, ∂π, ∂e = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, 0., 0.)
    allocation, ∂w, ∂p, ∂π
end

"Maximise the Hamiltonian with scalar Brent and explicit comparisons at both policy bounds."
function committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, sᶜ, λsᶜ)
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, 0., sᶜ)
    upper = model.dirty.η * untaxed.xᵈ
    objective = Base.Fix2(committedobjective, (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ, sᶜ, λsᶜ))
    result = Optim.optimize(objective, 0., upper, Optim.Brent(); rel_tol=1e-10, abs_tol=1e-12, store_trace=false, show_trace=false)
    Optim.converged(result) || error("Committed Hamiltonian maximisation failed after $(Optim.iterations(result)) iterations.")
    allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, Optim.minimizer(result), sᶜ)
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

function terminalpriceresidual(xᵈ, (model, xᶜ, vᵈ, q))
    production = energyallocation(model, xᵈ, xᶜ, vᵈ, q * xᶜ)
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
    xᵈ = committedroot(Base.Fix2(terminalpriceresidual, (model, xᶜ, vᵈ, q)), model.dirty.kᵈ / 2)
    production = energyallocation(model, xᵈ, xᶜ, vᵈ, q * xᶜ)
    gᵈ, gᶜ = energymarginals(xᵈ, xᶜ, model.energy)
    hessian = energyhessian(xᵈ, xᶜ, model.energy)
    τ = (production.p * gᵈ - model.dirty.γᵈ * xᵈ) / model.dirty.η
    h = abatementresponse(τ, model.dirty)
    allocation = committedallocationat(model, xᶜ, vᵈ, q * xᶜ, q, production, xᵈ, τ, model.dirty.η * xᵈ - h, 0., h, sᶜ)
    jacobian = SA.SMatrix{2, 2}(production.xz, production.pz * gᶜ, -gᵈ, production.p * hessian[2, 1])
    forcing = SA.SMatrix{2, 3}(gᶜ - production.xvᶜ * q, -production.pvᶜ * q * gᶜ - production.p * hessian[2, 2], -production.xv, -production.pv * gᶜ, -production.xvᶜ * xᶜ, r - production.pvᶜ * xᶜ * gᶜ)
    derivatives = jacobian \ forcing
    ∂z, ∂xᵈ = SA.SVector{3}(derivatives[1, :]), SA.SVector{3}(derivatives[2, :])
    ∂vᶜ = SA.SVector(q, 0., xᶜ)
    ∂n = production.nz * ∂z + SA.SVector(0., production.nv, 0.) + production.nvᶜ * ∂vᶜ
    ∂p = production.pz * ∂z + SA.SVector(0., production.pv, 0.) + production.pvᶜ * ∂vᶜ
    ∂pᵈ = gᵈ * ∂p + production.p * (hessian[1, 1] * ∂xᵈ + hessian[1, 2] * SA.SVector(1., 0., 0.))
    ∂τ = (∂pᵈ - model.dirty.γᵈ * ∂xᵈ) / model.dirty.η
    ∂h = abatementresponse(∂τ, model.dirty)
    ∂e = model.dirty.η * ∂xᵈ - ∂h
    ∂y = production.yz * ∂z + SA.SVector(0., production.yv, 0.) + production.yvᶜ * ∂vᶜ
    damage, ∂ed, ∂sd = damages(allocation.e, sᶜ, model.climate)
    ∂w = (1 - damage) * ∂y - model.household.ν * production.n^inversefrisch(model.household) * ∂n - model.government.υ * xᵈ * ∂xᵈ - marginalabatementcost(h, model.dirty) * ∂h - ∂ed * production.y * ∂e - model.government.κτ * τ * ∂τ
    ∂f = SA.SVector(0., 1., 0.) - (xᵈ * ∂pᵈ - allocation.e * ∂τ) / r
    allocation, ∂f, ∂w / r, ∂τ, ∂e, ∂y
end
