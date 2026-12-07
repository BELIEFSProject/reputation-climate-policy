function energyresidual(z, (model, xᵈ, xᶜ, vᵈ, vᶜ))
    productionallocation(model, z, vᵈ, vᶜ).x - energyaggregate(xᵈ, xᶜ, model.energy)
end

"Clear labour and composite-energy demand for supplied dirty and clean quantities."
function energyallocation(model, xᵈ, xᶜ, vᵈ, vᶜ)
    residual = Base.Fix2(energyresidual, (model, xᵈ, xᶜ, vᵈ, vᶜ))
    z = committedroot(residual, 1.)
    productionallocation(model, z, vᵈ, vᶜ)
end

function dirtymarketresidual(xᵈ, (model, xᶜ, vᵈ, vᶜ, taxrule))
    production = energyallocation(model, xᵈ, xᶜ, vᵈ, vᶜ)
    pᵈ = production.p * first(energymarginals(xᵈ, xᶜ, model.energy))
    xᵈ - dirtyoutput(pᵈ, taxrule(pᵈ), model.dirty)
end

"Clear dirty-energy supply against its sector price; taxrule gives the expected levy."
function cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule)
    residual = Base.Fix2(dirtymarketresidual, (model, xᶜ, vᵈ, vᶜ, taxrule))
    # Positive dirty output keeps the CES marginal price finite.
    xᵈ = Roots.find_zero(residual, (1e-8, model.dirty.kᵈ), Roots.Brent())
    production = energyallocation(model, xᵈ, xᶜ, vᵈ, vᶜ)
    pᵈ = production.p * first(energymarginals(xᵈ, xᶜ, model.energy))
    τ = taxrule(pᵈ)
    h = dirtyabatement(τ, xᵈ, model.dirty)
    a = τ == 0. ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - h
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, τ, a)
end

committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ) = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> τ)

function committedallocation(model, xᶜ, vᵈ, vᶜ, q, a)
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty))
    production = productionallocation(model, allocation.z, vᵈ, vᶜ)
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, allocation.xᵈ, allocation.τ, a)
end

terminalallocation(ratio, (model, τ, r, c)) = terminalallocation(ratio, model, τ, r, c)
function terminalallocation(ratio, model::AbstractModel, τ, r, c)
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
    return committedallocationat(model, xᶜ, vᵈ, vᶜ, c, production, xᵈ, τ, a)
end

function stationaryresidual(ratio, parameters)
    allocation = terminalallocation(ratio, parameters)
    allocation.x - energyaggregate(allocation.xᵈ, allocation.xᶜ, first(parameters).energy)
end

"Stationary reference at pᶜ=rc, with dirty/clean input ratio as the scalar unknown."
function committedstationary(model, τ)
    parameters = (model, τ, model.household.r, model.clean.c)
    ratio = committedroot(Base.Fix2(stationaryresidual, parameters), 1.)
    terminalallocation(ratio, parameters)
end

function committedpolicyresidual(a, (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ))
    allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a)
    ∂w, ∂p, ∂π = committedderivatives(model, allocation, interiorresponses(model.dirty))
    ∂w[4] - (λq + xᶜ * λvᶜ) * ∂p[4] - λvᵈ * ∂π[4]
end

"Interior issuance first-order condition; no search over policy or market corners."
function committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, 0.)
    upper = model.dirty.η * untaxed.xᵈ
    residual = Base.Fix2(committedpolicyresidual, (model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ))
    # The numerical bracket stays inside active permit demand.
    a = Roots.find_zero(residual, (1e-8 * upper, (1 - 1e-8) * upper), Roots.Brent())
    allocation = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a)
    ∂w, ∂p, ∂π = committedderivatives(model, allocation, interiorresponses(model.dirty))
    allocation, ∂w, ∂p, ∂π
end

function terminalpriceresidual(xᵈ, (model, xᶜ, vᵈ, q))
    production = energyallocation(model, xᵈ, xᶜ, vᵈ, q * xᶜ)
    production.p * last(energymarginals(xᵈ, xᶜ, model.energy)) - model.household.r * q
end

terminalvalue(allocation::CommittedAllocation, model) = allocation.payoff / model.household.r

"Stationary continuation: f=vᵈ−profit/r and g=payoff/r, differentiated in (xᶜ,vᵈ,q)."
function committedtail(model, xᶜ, vᵈ, q)
    r = model.household.r
    xᵈ = committedroot(Base.Fix2(terminalpriceresidual, (model, xᶜ, vᵈ, q)), model.dirty.kᵈ / 2)
    production = energyallocation(model, xᵈ, xᶜ, vᵈ, q * xᶜ)
    gᵈ, gᶜ = energymarginals(xᵈ, xᶜ, model.energy)
    hessian = energyhessian(xᵈ, xᶜ, model.energy)
    τ = (production.p * gᵈ - model.dirty.γᵈ * xᵈ) / model.dirty.η
    h = abatementresponse(τ, model.dirty)
    allocation = committedallocationat(model, xᶜ, vᵈ, q * xᶜ, q, production, xᵈ, τ, model.dirty.η * xᵈ - h, 0., h)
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
    ∂w = (1 - model.climate.γ * allocation.e) * ∂y - model.household.ν * production.n^inversefrisch(model.household) * ∂n - model.government.υ * xᵈ * ∂xᵈ - marginalabatementcost(h, model.dirty) * ∂h - model.climate.γ * production.y * ∂e - model.government.κτ * τ * ∂τ
    ∂f = SA.SVector(0., 1., 0.) - (xᵈ * ∂pᵈ - allocation.e * ∂τ) / r
    allocation, ∂f, ∂w / r, ∂τ, ∂e
end
