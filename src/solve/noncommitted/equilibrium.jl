"Public allocation: average the induced permit prices before clearing dirty supply."
function noncommittedallocation(model, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, aⁿᶜ)
    taxrule = pᵈ -> expectedtax(permitprice(aᶜ, pᵈ, model.dirty), permitprice(aⁿᶜ, pᵈ, model.dirty), φ)
    public = cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule)
    τᶜ, τⁿᶜ = permitprice(aᶜ, public.pᵈ, model.dirty), permitprice(aⁿᶜ, public.pᵈ, model.dirty)
    production = productionallocation(model, public.z, vᵈ, vᶜ)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, public.xᵈ, public.τ, φ * aᶜ + (1 - φ) * aⁿᶜ)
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
function noncommittedtaxallocation(model, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, ratio)
    taxrule = pᵈ -> expectedtax(permitprice(aᶜ, pᵈ, model.dirty), ratio * permitprice(aᶜ, pᵈ, model.dirty), φ)
    public = cesallocation(model, xᶜ, vᵈ, vᶜ, q, taxrule)
    τᶜ = permitprice(aᶜ, public.pᵈ, model.dirty)
    τⁿᶜ = ratio * τᶜ
    xᵈ = dirtyoutput(public.pᵈ, τⁿᶜ, model.dirty)
    aⁿᶜ = τᶜ == 0. || ratio == 1. ? aᶜ : τⁿᶜ == 0. ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - dirtyabatement(τⁿᶜ, xᵈ, model.dirty)
    production = productionallocation(model, public.z, vᵈ, vᶜ)
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, public.xᵈ, public.τ, φ * aᶜ + (1 - φ) * aⁿᶜ)
    σφ = beliefdiffusion(φ, τᶜ, τⁿᶜ, model.signal)
    NonCommittedAllocation(allocation, promote(τᶜ, τⁿᶜ, σφ, beliefdrift(τⁿᶜ, allocation.τ, σφ, model.signal))...)
end
