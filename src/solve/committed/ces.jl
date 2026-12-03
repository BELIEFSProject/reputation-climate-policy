"Clear composite-energy demand for given sector quantities and public collateral values."
function energygeometry(model::AbstractModel, xᵈ, xᶜ, vᵈ, vᶜ)
    x = energyaggregate(xᵈ, xᶜ, model.energy)
    z = committedroot(z -> committedgeometry(model, z, vᵈ, vᶜ).x - x, (:energybundle, xᵈ, xᶜ, vᵈ, vᶜ); upper=one(x))
    committedgeometry(model, z, vᵈ, vᶜ)
end

"Bracketed scalar market clearing; taxrule returns the expected levy at the dirty energy price."
function cesallocation(model::AbstractModel, xᶜ, vᵈ, vᶜ, q, taxrule)
    if model.energy.ρ > 0
        bounds = (energygeometry(model, zero(xᶜ), xᶜ, vᵈ, vᶜ), energygeometry(model, model.dirty.kᵈ, xᶜ, vᵈ, vᶜ))
        return cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule, bounds)
    end
    residual = @closure xᵈ -> begin
        iszero(xᵈ) && return -model.dirty.kᵈ
        local g = energygeometry(model, xᵈ, xᶜ, vᵈ, vᶜ)
        local pᵈ = g.p * first(energymarginals(xᵈ, xᶜ, model.energy))
        xᵈ - dirtyoutput(pᵈ, taxrule(pᵈ), model.dirty)
    end
    xᵈ = Roots.find_zero(residual, (zero(xᶜ), oftype(xᶜ, model.dirty.kᵈ)), Roots.Brent())
    g = energygeometry(model, xᵈ, xᶜ, vᵈ, vᶜ)
    pᵈ = g.p * first(energymarginals(xᵈ, xᶜ, model.energy))
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, g.x / g.n, taxrule(pᵈ); geometry=g, xᵈ)
end

function cesallocation(model::AbstractModel, xᶜ, vᵈ, vᶜ, q, taxrule, bounds::Tuple)
    lower, upper = bounds
    zlower, zupper = lower.x / lower.n, upper.x / upper.n
    utilisation = z -> begin
        z <= zlower && return zero(xᶜ)
        z >= zupper && return oftype(xᶜ, model.dirty.kᵈ)
        x = committedgeometry(model, z, vᵈ, vᶜ).x
        base = ((x / 2)^model.energy.ρ - (1 - model.energy.α) * xᶜ^model.energy.ρ) / model.energy.α
        clamp(max(base, zero(base))^inv(model.energy.ρ), zero(xᶜ), model.dirty.kᵈ)
    end
    residual = z -> begin
        local xᵈ = utilisation(z)
        iszero(xᵈ) && return -model.dirty.kᵈ
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        local pᵈ = g.p * first(energymarginals(xᵈ, xᶜ, model.energy))
        xᵈ - dirtyoutput(pᵈ, taxrule(pᵈ), model.dirty)
    end
    z = Roots.find_zero(residual, (zlower, zupper), Roots.Brent())
    xᵈ = utilisation(z)
    g = committedgeometry(model, z, vᵈ, vᶜ)
    pᵈ = g.p * first(energymarginals(xᵈ, xᶜ, model.energy))
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, z, taxrule(pᵈ); geometry=g, xᵈ)
end

function committedtaxallocation(model::AbstractModel{H, F, E}, xᶜ, vᵈ, vᶜ, q, τ) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> τ)
end

function committedtaxallocation(model::AbstractModel{H, F, E}, xᶜ, vᵈ, vᶜ, q, τ, bounds::Tuple) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> τ, bounds)
end

function committedallocation(model::AbstractModel{H, F, E}, xᶜ, vᵈ, vᶜ, q, a) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty))
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, allocation.z, allocation.τ; xᵈ=allocation.xᵈ, a)
end

function committedallocation(model::AbstractModel{H, F, E}, xᶜ, vᵈ, vᶜ, q, a, bounds::Tuple) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    allocation = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> permitprice(a, pᵈ, model.dirty), bounds)
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, allocation.z, allocation.τ; xᵈ=allocation.xᵈ, a)
end

"Stationary reference: pᶜ=rc, with dirty/clean input ratio as the scalar unknown."
function committedstationary(model::AbstractModel{H, F, E}, τ) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    r, c = model.household.r, model.clean.c
    allocation = @closure ratio -> begin
        local gᵈ, gᶜ = energymarginals(ratio, one(ratio), model.energy)
        local p = r * c / gᶜ
        local xᵈ = dirtyoutput(p * gᵈ, τ, model.dirty)
        local xᶜ = xᵈ / ratio
        local vᵈ = dirtyprofit(p * gᵈ, τ, xᵈ, model.dirty) / r
        local vᶜ = c * xᶜ
        local x = energyaggregate(xᵈ, xᶜ, model.energy)
        local z = inputratio(p, x, model)
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        committedallocationat(model, xᶜ, vᵈ, vᶜ, c, z, τ; geometry=g, xᵈ)
    end
    residual = ratio -> begin
        a = allocation(ratio)
        a.x - energyaggregate(a.xᵈ, a.xᶜ, model.energy)
    end
    ratio = committedroot(residual, (:cesstationary, τ); upper=one(r))
    allocation(ratio)
end

"Issuance FOC on each smooth branch, with explicit comparisons at bounds and credit/capacity kinks."
function committedpolicy(model::AbstractModel{H, F, E}, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ; zguess=one(xᶜ)) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    xᶜ = max(xᶜ, eps(one(float(xᶜ))))
    vᵈ, vᶜ = max(vᵈ, zero(vᵈ)), max(vᶜ, zero(vᶜ))
    pricecostate = λq + xᶜ * λvᶜ
    allocation = if model.energy.ρ > 0
        bounds = (energygeometry(model, zero(xᶜ), xᶜ, vᵈ, vᶜ), energygeometry(model, model.dirty.kᵈ, xᶜ, vᵈ, vᶜ))
        @closure a -> committedallocation(model, xᶜ, vᵈ, vᶜ, q, a, bounds)
    else
        @closure a -> committedallocation(model, xᶜ, vᵈ, vᶜ, q, a)
    end
    untaxed = allocation(model.dirty.η * model.dirty.kᵈ)
    upper = model.dirty.η * untaxed.xᵈ
    value = a -> a.payoff - pricecostate * a.pᶜ - λvᵈ * a.profit
    slope = (a, creditbranch, dirtybranch) -> begin
        current = allocation(a)
        local ∂w, ∂p, ∂π = committedderivatives(model, current, pricecostate, λvᵈ; creditbranch, dirtybranch)
        ∂w[4] - pricecostate * ∂p[4] - λvᵈ * ∂π[4]
    end
    candidates = [zero(upper), upper]
    left = allocation(zero(upper))
    leftgap = committedgeometry(model, left.z, vᵈ, vᶜ).creditgap
    rightgap = committedgeometry(model, untaxed.z, vᵈ, vᶜ).creditgap
    if signbit(leftgap) != signbit(rightgap)
        gap = @closure a -> committedgeometry(model, allocation(a).z, vᵈ, vᶜ).creditgap
        push!(candidates, Roots.find_zero(gap, (zero(upper), upper), Roots.Brent()))
    end
    if untaxed.xᵈ >= model.dirty.kᵈ - 64eps(one(q))
        τtop = clamp((untaxed.pᵈ - model.dirty.γᵈ * model.dirty.kᵈ) / model.dirty.η, zero(q), model.dirty.ζ * model.dirty.η * model.dirty.kᵈ)
        push!(candidates, model.dirty.η * model.dirty.kᵈ - τtop / model.dirty.ζ)
    end
    sort!(unique!(candidates))
    breaks = copy(candidates)
    for j in 1:length(breaks)-1
        lower, higher = breaks[j], breaks[j + 1]
        if lower < higher
            midpoint = allocation((lower + higher) / 2)
            creditbranch = committedgeometry(model, midpoint.z, vᵈ, vᶜ).creditgap > 0 ? :binding : :slack
            dirtybranch = midpoint.xᵈ >= model.dirty.kᵈ ? :capacity : :interior
            # Use each branch's limiting derivatives rather than the blended gradient at a kink.
            residual = @closure a -> slope(a, creditbranch, dirtybranch)
            leftslope, rightslope = residual(lower), residual(higher)
            if signbit(leftslope) != signbit(rightslope)
                push!(candidates, Roots.find_zero(residual, (lower, higher), Roots.Brent()))
            end
        end
    end
    allocations = map(allocation, candidates)
    selected = allocations[argmax(map(value, allocations))]
    ∂w, ∂p, ∂π = committedderivatives(model, selected, pricecostate, λvᵈ)
    selected, ∂w, ∂p, ∂π
end

"With h=0, a binding quota directly fixes dirty output."
function committedunabatedallocation(model, xᶜ, vᵈ, vᶜ, q, a, untaxed::CommittedAllocation)
    dirty = model.dirty
    xᵈ = min(a / dirty.η, untaxed.xᵈ)
    g = energygeometry(model, xᵈ, xᶜ, vᵈ, vᶜ)
    pᵈ = g.p * first(energymarginals(xᵈ, xᶜ, model.energy))
    τ = a >= dirty.η * untaxed.xᵈ ? zero(a + q) : max((pᵈ - dirty.γᵈ * xᵈ) / dirty.η, zero(a + q))
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, g.x / g.n, τ; geometry=g, xᵈ, a)
end

function committedallocation(model::GeneralEquilibriumModel{H, F, E, D}, xᶜ, vᵈ, vᶜ, q, a) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy, D <: UnabatedDirtyEnergy}
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, zero(a))
    committedunabatedallocation(model, xᶜ, vᵈ, vᶜ, q, a, untaxed)
end

function committedallocation(model::GeneralEquilibriumModel{H, F, AdditiveEnergy, D}, xᶜ, vᵈ, vᶜ, q, a) where {H <: AbstractHousehold, F <: AbstractFirm, D <: UnabatedDirtyEnergy}
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, zero(a))
    committedunabatedallocation(model, xᶜ, vᵈ, vᶜ, q, a, untaxed)
end

committedallocation(model::GeneralEquilibriumModel{H, F, E, D}, xᶜ, vᵈ, vᶜ, q, a, bounds::Tuple) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy, D <: UnabatedDirtyEnergy} = committedallocation(model, xᶜ, vᵈ, vᶜ, q, a)

"Issuance choice without direct abatement; zero emissions may have an infinite permit price."
function committedunabatedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
    xᶜ = max(xᶜ, eps(one(float(xᶜ))))
    vᵈ, vᶜ = max(vᵈ, zero(vᵈ)), max(vᶜ, zero(vᶜ))
    dirty = model.dirty
    pricecostate = λq + xᶜ * λvᶜ
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, zero(q))
    upper = dirty.η * untaxed.xᵈ
    allocation = a -> committedunabatedallocation(model, xᶜ, vᵈ, vᶜ, q, a, untaxed)
    shutdown = allocation(zero(upper))
    unregulated = allocation(dirty.η * dirty.kᵈ)
    value = a -> a.payoff - pricecostate * a.pᶜ - λvᵈ * a.profit
    breaks = [zero(upper), upper]
    leftgap = committedgeometry(model, shutdown.z, vᵈ, vᶜ).creditgap
    rightgap = committedgeometry(model, untaxed.z, vᵈ, vᶜ).creditgap
    if signbit(leftgap) != signbit(rightgap)
        gap = a -> committedgeometry(model, allocation(a).z, vᵈ, vᶜ).creditgap
        push!(breaks, Roots.find_zero(gap, (zero(upper), upper), Roots.Bisection()))
    end
    sort!(unique!(breaks))
    candidates = copy(breaks)
    for j in 1:(length(breaks) - 1)
        lower, higher = breaks[j], breaks[j + 1]
        midpoint = allocation((lower + higher) / 2)
        creditbranch = committedgeometry(model, midpoint.z, vᵈ, vᶜ).creditgap > 0 ? :binding : :slack
        slope = a -> begin
            iszero(a) && !isfinite(shutdown.payoff) && return oftype(a, Inf)
            current = allocation(a)
            ∂w, ∂p, ∂π = committedderivatives(model, current, pricecostate, λvᵈ; creditbranch, dirtybranch=:interior)
            ∂w[4] - pricecostate * ∂p[4] - λvᵈ * ∂π[4]
        end
        if signbit(slope(lower)) != signbit(slope(higher))
            push!(candidates, Roots.find_zero(slope, (lower, higher), Roots.Bisection()))
        end
    end
    selected = unregulated
    for a in candidates
        current = allocation(a)
        if value(current) > value(selected)
            selected = iszero(current.τ) ? unregulated : current
        end
    end
    ∂w, ∂p, ∂π = committedderivatives(model, selected, pricecostate, λvᵈ)
    selected, ∂w, ∂p, ∂π
end

committedpolicy(model::GeneralEquilibriumModel{H, F, E, D}, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ; zguess=one(xᶜ)) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy, D <: UnabatedDirtyEnergy} = committedunabatedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
committedpolicy(model::GeneralEquilibriumModel{H, F, AdditiveEnergy, D}, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ; zguess=one(xᶜ)) where {H <: AbstractHousehold, F <:AbstractFirm, D <: UnabatedDirtyEnergy} = committedunabatedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)

"Stationary chart, including the full-abatement boundary; differentiate both market-clearing equations."
function committedtail(model::AbstractModel{H, F, E}, xᶜ, vᵈ, q) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    r = model.household.r
    xᶜ, vᵈ, q = max(xᶜ, eps(one(float(xᶜ)))), max(vᵈ, zero(vᵈ)), max(q, eps(one(float(q))))
    vᶜ = q * xᶜ
    residual = @closure xᵈ -> begin
        local g = energygeometry(model, xᵈ, xᶜ, vᵈ, vᶜ)
        g.p * last(energymarginals(xᵈ, xᶜ, model.energy)) - r * q
    end
    xᵈ = committedroot(residual, (:cestail, xᶜ, vᵈ, q); upper=model.dirty.kᵈ / 2)
    g = energygeometry(model, xᵈ, xᶜ, vᵈ, vᶜ)
    gᵈ, gᶜ = energymarginals(xᵈ, xᶜ, model.energy)
    hessian = energyhessian(xᵈ, xᶜ, model.energy)
    τ = (g.p * gᵈ - model.dirty.γᵈ * xᵈ) / model.dirty.η
    h = abatementresponse(τ, model.dirty)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, min(q, model.clean.c), g.x / g.n, τ; geometry=g, xᵈ, h, a=model.dirty.η * xᵈ - h)
    jacobian = SA.SMatrix{2, 2}(g.xz, g.pz * gᶜ, -gᵈ, g.p * hessian[2, 1])
    forcing = SA.SMatrix{2, 3}(gᶜ - g.xvᶜ * q, -g.pvᶜ * q * gᶜ - g.p * hessian[2, 2], -g.xv, -g.pv * gᶜ, -g.xvᶜ * xᶜ, r - g.pvᶜ * xᶜ * gᶜ)
    responses = jacobian \ forcing
    ∂z, ∂xᵈ = SA.SVector{3}(responses[1, :]), SA.SVector{3}(responses[2, :])
    ∂vᶜ = SA.SVector(q, zero(q), xᶜ)
    ∂n = g.nz * ∂z + SA.SVector(zero(q), g.nv, zero(q)) + g.nvᶜ * ∂vᶜ
    ∂p = g.pz * ∂z + SA.SVector(zero(q), g.pv, zero(q)) + g.pvᶜ * ∂vᶜ
    ∂pᵈ = gᵈ * ∂p + g.p * (hessian[1, 1] * ∂xᵈ + hessian[1, 2] * SA.SVector(one(q), zero(q), zero(q)))
    ∂τ = (∂pᵈ - model.dirty.γᵈ * ∂xᵈ) / model.dirty.η
    ∂h = abatementresponse(∂τ, model.dirty)
    ∂e = model.dirty.η * ∂xᵈ - ∂h
    ∂y = g.yz * ∂z + SA.SVector(zero(q), g.yv, zero(q)) + g.yvᶜ * ∂vᶜ
    ∂w = (1 - model.climate.γ * allocation.e) * ∂y - model.household.ν * g.n^inversefrisch(model.household) * ∂n - model.government.υ * xᵈ * ∂xᵈ - marginalabatementcost(allocation.h, model.dirty) * ∂h - model.climate.γ * g.y * ∂e - model.government.κτ * τ * ∂τ
    ∂f = SA.SVector(zero(q), one(q), zero(q)) - (xᵈ * ∂pᵈ - allocation.e * ∂τ) / r
    allocation, ∂f, ∂w / r, ∂τ, ∂e
end
