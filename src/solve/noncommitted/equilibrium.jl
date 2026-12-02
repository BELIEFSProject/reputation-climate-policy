"Public allocation: average induced permit prices after applying each type's pricing rule."
function noncommittedallocation(model::AbstractModel{H, F, AdditiveEnergy}, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, aⁿᶜ) where {H <: AbstractHousehold, F <: AbstractFirm}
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

function noncommittedallocation(model::AbstractModel{H, F, E}, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, aⁿᶜ) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    taxrule = pᵈ -> expectedtax(permitprice(aᶜ, pᵈ, model.dirty), permitprice(aⁿᶜ, pᵈ, model.dirty), φ)
    public = cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule)
    τᶜ, τⁿᶜ = permitprice(aᶜ, public.pᵈ, model.dirty), permitprice(aⁿᶜ, public.pᵈ, model.dirty)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, public.z, public.τ; xᵈ=public.xᵈ, a=φ * aᶜ + (1 - φ) * aⁿᶜ)
    σφ = beliefdiffusion(φ, τᶜ, τⁿᶜ, model.signal)
    NonCommittedAllocation(allocation, promote(τᶜ, τⁿᶜ, σφ, beliefdrift(τⁿᶜ, allocation.τ, σφ, model.signal))...)
end

noncommittedallocations(model, grid, values, aᶜ, policy) = noncommittedallocations(noncommittedallocation, model, grid, values, aᶜ, policy)

"Interpolate a supplied path guess in posterior probability, retaining its capacity nodes and using flat tail extrapolation."
function noncommittedguess!(initial, grid::AbstractNonCommittedGrid, φ, values)
    beliefs, capacities = size(grid)
    @inbounds for j in 1:capacities, i in 1:beliefs
        posterior = clamp(allocationbelief(grid, i), first(φ), last(φ))
        left = clamp(searchsortedlast(φ, posterior), 1, length(φ) - 1)
        weight = (posterior - φ[left]) / (φ[left + 1] - φ[left])
        k = i + (j - 1) * beliefs
        node = left + (j - 1) * length(φ)
        for field in axes(values, 2)
            initial[k, field] = (1 - weight) * values[node, field] + weight * values[node + 1, field]
        end
    end
    initial
end

function noncommittedguess(grid::AbstractNonCommittedGrid, φ, values::AbstractMatrix)
    T = promote_type(eltype(values), eltype(φ), eltype(beliefnodes(grid)))
    initial = Matrix{T}(undef, prod(size(grid)), size(values, 2))
    noncommittedguess!(initial, grid, φ, values)
end

function noncommittedallocations(allocation::F, model, grid, values, aᶜ, policy) where F
    beliefs = size(grid)[1]
    map(CartesianIndices(size(grid))) do index
        i, j = Tuple(index)
        k = i + (j - 1) * beliefs
        allocation(model, allocationbelief(grid, i), grid.xᶜ[j], values[k, 2], values[k, 3], values[k, 1], aᶜ, policy[i, j])
    end
end

function noncommittedallocations!(allocations, allocation::F, model, grid, values, aᶜ, policy) where F
    beliefs, capacities = size(grid)
    @inbounds for j in 1:capacities, i in 1:beliefs
        k = i + (j - 1) * beliefs
        allocations[i, j] = allocation(model, allocationbelief(grid, i), grid.xᶜ[j], values[k, 2], values[k, 3], values[k, 1], aᶜ, policy[i, j])
    end
    allocations
end

"Public equilibrium for a conjectured levy ratio τⁿᶜ/τᶜ; the announcement fixes issuance."
function noncommittedtaxallocation(model::AbstractModel{H, F, AdditiveEnergy}, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, ratio) where {H <: AbstractHousehold, F <: AbstractFirm}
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

function noncommittedtaxallocation(model::AbstractModel{H, F, E}, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, ratio) where {H <: AbstractHousehold, F <: AbstractFirm, E <: CESEnergy}
    public = cesallocation(model, xᶜ, vᵈ, vᶜ, q, pᵈ -> expectedtax(permitprice(aᶜ, pᵈ, model.dirty), ratio * permitprice(aᶜ, pᵈ, model.dirty), φ))
    τᶜ = permitprice(aᶜ, public.pᵈ, model.dirty)
    τⁿᶜ = ratio * τᶜ
    xᵈ = dirtyoutput(public.pᵈ, τⁿᶜ, model.dirty)
    aⁿᶜ = iszero(τᶜ) || isone(ratio) ? aᶜ : iszero(τⁿᶜ) ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - dirtyabatement(τⁿᶜ, xᵈ, model.dirty)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, public.z, public.τ; xᵈ=public.xᵈ, a=φ * aᶜ + (1 - φ) * aⁿᶜ)
    σφ = beliefdiffusion(φ, τᶜ, τⁿᶜ, model.signal)
    NonCommittedAllocation(allocation, promote(τᶜ, τⁿᶜ, σφ, beliefdrift(τⁿᶜ, allocation.τ, σφ, model.signal))...)
end
