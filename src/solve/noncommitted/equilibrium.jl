"Public allocation: average induced permit prices after applying each type's pricing rule."
function noncommittedallocation(model::AbstractModel, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, aⁿᶜ=model.dirty.η * model.dirty.kᵈ)
    if !(0 <= φ <= 1 && 0 <= aᶜ <= aⁿᶜ <= model.dirty.η * model.dirty.kᵈ)
        throw(DomainError((φ, aᶜ, aⁿᶜ), "Require a valid belief and ordered admissible issuance."))
    end
    if model.energy isa CESEnergy
        taxrule = pᵈ -> expectedtax(permitprice(aᶜ, pᵈ, model.dirty), permitprice(aⁿᶜ, pᵈ, model.dirty), φ)
        public = cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule)
        τᶜ, τⁿᶜ = permitprice(aᶜ, public.pᵈ, model.dirty), permitprice(aⁿᶜ, public.pᵈ, model.dirty)
        allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, public.z, public.τ; xᵈ=public.xᵈ, a=φ * aᶜ + (1 - φ) * aⁿᶜ)
        σφ = beliefdiffusion(φ, τᶜ, τⁿᶜ, model.signal)
        return NonCommittedAllocation(allocation, promote(τᶜ, τⁿᶜ, σφ, beliefdrift(τⁿᶜ, allocation.τ, σφ, model.signal))...)
    end
    residual = @closure z -> begin
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        local τᶜ = permitprice(aᶜ, g.p, model.dirty)
        local τⁿᶜ = permitprice(aⁿᶜ, g.p, model.dirty)
        g.x - xᶜ - dirtyoutput(g.p, expectedtax(τᶜ, τⁿᶜ, φ), model.dirty)
    end
    z = committedroot(residual, (:beliefallocation, φ, xᶜ, vᵈ, vᶜ, aᶜ, aⁿᶜ))
    geometry = committedgeometry(model, z, vᵈ, vᶜ)
    τᶜ = permitprice(aᶜ, geometry.p, model.dirty)
    τⁿᶜ = permitprice(aⁿᶜ, geometry.p, model.dirty)
    τ = expectedtax(τᶜ, τⁿᶜ, φ)
    # The stored issuance is expected gross issuance, which may include unused permits.
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, z, τ; geometry, a=φ * aᶜ + (1 - φ) * aⁿᶜ)
    σφ = beliefdiffusion(φ, τᶜ, τⁿᶜ, model.signal)
    bφ = beliefdrift(τⁿᶜ, τ, σφ, model.signal)
    NonCommittedAllocation(allocation, promote(τᶜ, τⁿᶜ, σφ, bφ)...)
end

function noncommittedallocations(model, grid, values, aᶜ, aⁿᶜ=nothing; levyratio=false)
    beliefs = length(grid.φ)
    map(CartesianIndices((beliefs, length(grid.xᶜ)))) do index
        i, j = Tuple(index)
        k = i + (j - 1) * beliefs
        issuance = isnothing(aⁿᶜ) ? model.dirty.η * model.dirty.kᵈ : aⁿᶜ[i, j]
        levyratio ? noncommittedtaxallocation(model, grid.φ[i], grid.xᶜ[j], values[k, 2], values[k, 3], values[k, 1], aᶜ, issuance) : noncommittedallocation(model, grid.φ[i], grid.xᶜ[j], values[k, 2], values[k, 3], values[k, 1], aᶜ, issuance)
    end
end

"Public equilibrium for a conjectured levy ratio τⁿᶜ/τᶜ; the announcement fixes issuance."
function noncommittedtaxallocation(model::AbstractModel, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, ratio)
    if !(0 <= φ <= 1 && 0 <= aᶜ <= model.dirty.η * model.dirty.kᵈ && 0 <= ratio <= 1)
        throw(DomainError((φ, aᶜ, ratio), "Require a valid belief, admissible committed issuance and 0≤τⁿᶜ/τᶜ≤1."))
    end
    if model.energy isa CESEnergy
        public = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> expectedtax(permitprice(aᶜ, pᵈ, model.dirty), ratio * permitprice(aᶜ, pᵈ, model.dirty), φ))
        τᶜ = permitprice(aᶜ, public.pᵈ, model.dirty)
        τⁿᶜ = ratio * τᶜ
        xᵈ = dirtyoutput(public.pᵈ, τⁿᶜ, model.dirty)
        aⁿᶜ = iszero(τᶜ) || isone(ratio) ? aᶜ : iszero(τⁿᶜ) ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - dirtyabatement(τⁿᶜ, xᵈ, model.dirty)
        allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, public.z, public.τ; xᵈ=public.xᵈ, a=φ * aᶜ + (1 - φ) * aⁿᶜ)
        σφ = beliefdiffusion(φ, τᶜ, τⁿᶜ, model.signal)
        return NonCommittedAllocation(allocation, promote(τᶜ, τⁿᶜ, σφ, beliefdrift(τⁿᶜ, allocation.τ, σφ, model.signal))...)
    end
    residual = @closure z -> begin
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        local τᶜ = permitprice(aᶜ, g.p, model.dirty)
        g.x - xᶜ - dirtyoutput(g.p, expectedtax(τᶜ, ratio * τᶜ, φ), model.dirty)
    end
    z = committedroot(residual, (:belieflevy, φ, xᶜ, vᵈ, vᶜ, ratio); upper=one(q + ratio + φ))
    g = committedgeometry(model, z, vᵈ, vᶜ)
    τᶜ = permitprice(aᶜ, g.p, model.dirty)
    τⁿᶜ = ratio * τᶜ
    τ = expectedtax(τᶜ, τⁿᶜ, φ)
    # Invert the permit-price rule, rather than identifying realised issuance with public emissions.
    xᵈ = dirtyoutput(g.p, τⁿᶜ, model.dirty)
    aⁿᶜ = iszero(τᶜ) || isone(ratio) ? aᶜ : iszero(τⁿᶜ) ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - dirtyabatement(τⁿᶜ, xᵈ, model.dirty)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, z, τ; geometry=g, a=φ * aᶜ + (1 - φ) * aⁿᶜ)
    σφ = beliefdiffusion(φ, τᶜ, τⁿᶜ, model.signal)
    bφ = beliefdrift(τⁿᶜ, τ, σφ, model.signal)
    NonCommittedAllocation(allocation, promote(τᶜ, τⁿᶜ, σφ, bφ)...)
end
