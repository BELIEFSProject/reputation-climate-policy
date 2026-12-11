"The upper carbon node moves at the maximum physical emissions rate."
function carboncoordinates(model, grid::CarbonGrid, t)
    velocity = carbonspeed(model, grid) .* (grid.m .- first(grid.m))
    grid.m .+ t .* velocity, velocity
end

function noncommittedgeneratorprototype(grid::CarbonGrid, ::Type{T}) where T
    nm, nx, ns = size(grid)
    rows, columns = Int[], Int[]
    for (node, index) in enumerate(CartesianIndices((nm, nx, ns)))
        i, j, k = Tuple(index)
        neighbours = (node, i > 1 ? node - 1 : node, i < nm ? node + 1 : node, j < nx ? node + nm : node, k > 1 ? node - nm * nx : node, k < ns ? node + nm * nx : node)
        append!(rows, fill(node, length(neighbours)))
        append!(columns, neighbours)
    end
    nodes = nm * nx * ns
    SparseArrays.sparse(rows, columns, zeros(T, length(rows)), nodes, nodes)
end

@inline function carbonrow!(system, node, index, dimensions, rates, discount)
    i, j, k = Tuple(index)
    nm, nx, ns = dimensions
    left, right, investment, lower, upper = rates
    system[node, node] = discount + (left + right + investment + lower + upper)
    if i > 1
        system[node, node - 1] = -left
    end
    if i < nm
        system[node, node + 1] = -right
    end
    if j < nx
        system[node, node + nm] = -investment
    end
    if k > 1
        system[node, node - nm * nx] = -lower
    end
    if k < ns
        system[node, node + nm * nx] = -upper
    end
end

function carbonbeliefrates(model, grid, measure, policy, Δℓ, i)
    issuanceaverage(policy) do stage
        SA.SVector(beliefstencil(grid, model.government, measure, stage, Δℓ, model.signal, i))
    end
end

function carbonsystems!(privatesystem, governmentsystem, model, grid, m, velocity, allocations, discount)
    nm, nx, ns = size(grid)
    Δℓ = grid.ℓ[2] - grid.ℓ[1]
    @inbounds for (node, index) in enumerate(CartesianIndices(allocations))
        i, j, k = Tuple(index)
        a = allocations[node]
        investment = j < nx ? a.low.allocation.investment / (grid.xᶜ[j + 1] - grid.xᶜ[j]) : zero(velocity[k])
        carbon = issuanceaverage(stage -> stage.allocation.e, a) - velocity[k]
        lower = k > 1 ? max(-carbon, zero(carbon)) / (m[k] - m[k - 1]) : zero(carbon)
        upper = k < ns ? max(carbon, zero(carbon)) / (m[k + 1] - m[k]) : zero(carbon)
        left, right = carbonbeliefrates(model, grid, Val(:public), a, Δℓ, i)
        carbonrow!(privatesystem, node, index, (nm, nx, ns), (left, right, investment, lower, upper), discount)
        left, right = carbonbeliefrates(model, grid, Val(:noncommitted), a, Δℓ, i)
        carbonrow!(governmentsystem, node, index, (nm, nx, ns), (left, right, investment, lower, upper), discount)
    end
end

@inline function carbonbeliefslope(u, grid, i, node)
    if i == 1 || i == length(grid.ℓ)
        return zero(eltype(u))
    end

    (u[node + 1] - u[node]) / (grid.ℓ[i + 1] - grid.ℓ[i])
end

function carbonratios!(ratios, grid, u, government::Government, signal)
    for (node, index) in enumerate(CartesianIndices(size(grid)))
        ratios[node] = noncommittedratio(carbonbeliefslope(u, grid, index[1], node), government, signal)
    end
end

carbonratios!(ratios, grid, u, ::CostlessGovernment, signal) = nothing

struct CarbonAllocationSnapshot{V,A}
    values::V
    allocations::A
end

@inline carbonnodeallocation(model, φ, xᶜ, q, b, m, aᶜ, ratio, node) = carbonallocation(model, φ, xᶜ, q, b, m, aᶜ, ratio)

@inline function carbonnodeallocation(model, φ, xᶜ, q, b, m, aᶜ, ratio, node, snapshot::CarbonAllocationSnapshot)
    base = snapshot.values
    @inbounds if q == base[node, 1] && b == base[node, 2] && ratio == base[node, 4]
        return snapshot.allocations[node]
    end
    carbonallocation(model, φ, xᶜ, q, b, m, aᶜ, ratio)
end

function carbonallocations!(allocations, ratios, model, grid, values, m, aᶜ, nodes::AbstractUnitRange, reuse...)
    indices = CartesianIndices(allocations)
    @inbounds for node in nodes
        i, j, k = Tuple(indices[node])
        allocations[node] = carbonnodeallocation(model, allocationbelief(grid, i), grid.xᶜ[j], values[node, 1], values[node, 2], m[k], aᶜ, ratios[node], node, reuse...)
    end
end

function carbonallocations!(allocations, ratios, model, grid, values, m, aᶜ, reuse...)
    nodes = length(allocations)
    threads = Threads.nthreads()
    if threads == 1 || nodes < 4threads
        carbonallocations!(allocations, ratios, model, grid, values, m, aᶜ, 1:nodes, reuse...)
        return nothing
    end

    block = cld(nodes, threads)
    Threads.@threads for firstnode in 1:block:nodes
        lastnode = min(firstnode + block - 1, nodes)
        carbonallocations!(allocations, ratios, model, grid, values, m, aᶜ, firstnode:lastnode, reuse...)
    end
    nothing
end

carbontaxed(policy) = max(policy.low.τᶜ, policy.high.τᶜ) > 32eps(one(policy.share))

function carbonlevygain(government::Government, slope, τ, τᶜ)
    best = clamp(slope / government.κτ, zero(τᶜ), τᶜ)
    slope * (best - τ) + policycost(τ, government) - policycost(best, government)
end

carbonlevygain(::CostlessGovernment, slope, τ, τᶜ) = max(-slope * τ, slope * (τᶜ - τ))

carbonpolicyslope(::Government, ratio, slope) = zero(slope)
carbonpolicyslope(::CostlessGovernment, ratio, slope) = abs(ratio - clamp(ratio + slope, 0., 1.))

"Check the frozen-filter deviation and the vanishing-cost policy inequalities."
function carbonpolicychecks(model, grid, allocations, u, ratios, scale, tolerance)
    gain, gap = zero(eltype(u)), zero(eltype(u))
    interior = 0
    for (node, index) in enumerate(CartesianIndices(allocations))
        policy = allocations[node]
        if !carbontaxed(policy)
            ratios[node] = 0.
            continue
        end

        ratio = ratios[node]
        ∂ℓu = carbonbeliefslope(u, grid, index[1], node)
        if !iszero(model.signal.ϵ)
            gap = max(gap, carbonpolicyslope(model.government, ratio, ∂ℓu / scale))
        end
        interior += tolerance < ratio < 1 - tolerance
        for a in (policy.low, policy.high)
            slope = levyloading(grid, a, model.signal) * ∂ℓu
            gain = max(gain, carbonlevygain(model.government, slope, a.τⁿᶜ, a.τᶜ))
        end
    end
    gain, gap, interior
end

function checkcarbonlevy(::Government, gain, tolerance)
    if !(gain <= tolerance)
        error("The hidden-levy gain exceeds tolerance: $(gain).")
    end
end

checkcarbonlevy(::CostlessGovernment, gain, tolerance) = nothing

struct CarbonOperator{M,G,A,S}
    model::M
    grid::G
    allocations::A
    privatesystem::S
    governmentsystem::S
end

function carbonoperator(model, grid, initial, policy)
    sample = carbonallocation(model, 0., first(grid.xᶜ), initial[1, 1], initial[1, 2], first(grid.m), policy, 0.)
    allocations = Array{typeof(sample)}(undef, size(grid))
    privatesystem = noncommittedgeneratorprototype(grid, eltype(initial))
    for node in axes(privatesystem, 1)
        privatesystem[node, node] = 1.
    end
    governmentsystem = copy(privatesystem)
    CarbonOperator(model, grid, allocations, privatesystem, governmentsystem)
end

struct CarbonTailNeighbours{V,T}
    capacity::V
    carbon::V
    inversecapacity::T
    inversecarbon::T
end

@inline function carbonforwardflows(next::AbstractMatrix, current, a, node, rate)
    @inbounds SA.SVector(rate * next[node, 1], rate * next[node, 2], rate * next[node, 3])
end

@inline function carbonforwardflows(next::CarbonTailNeighbours, current, a, node, rate)
    investment = next.inversecapacity * a.low.allocation.investment
    emissions = next.inversecarbon * issuanceaverage(stage -> stage.allocation.e, a)
    @inbounds SA.SVector(ntuple(3) do j
        investment * (next.capacity[node, j] - current[node, j]) + emissions * (next.carbon[node, j] - current[node, j])
    end)
end

"Fill flows + rate * next - (r + rate - generator) * current."
function (operator::CarbonOperator)(residual, current, ratio, next, rate, aᶜ, m, velocity, reuse...)
    @unpack model, grid, allocations, privatesystem, governmentsystem = operator
    discount = model.household.r + rate
    government = model.government
    carbonallocations!(allocations, ratio, model, grid, current, m, aᶜ, reuse...)
    carbonsystems!(privatesystem, governmentsystem, model, grid, m, velocity, allocations, discount)

    LA.mul!(view(residual, :, 1:2), privatesystem, view(current, :, 1:2))
    LA.mul!(view(residual, :, 3), governmentsystem, view(current, :, 3))
    @inbounds for node in eachindex(allocations)
        a = allocations[node]
        pᶜ = issuanceaverage(stage -> stage.allocation.pᶜ, a)
        profit = issuanceaverage(stage -> collateralprofit(model, stage.allocation), a)
        payoff = issuanceaverage(stage -> governmentpayoff(stage.allocation.welfare, stage.τⁿᶜ, government), a)
        forward = carbonforwardflows(next, current, a, node, rate)
        residual[node, 1] = (pᶜ + forward[1]) - residual[node, 1]
        residual[node, 2] = (profit + forward[2]) - residual[node, 2]
        residual[node, 3] = (payoff + forward[3]) - residual[node, 3]
    end
    nothing
end

carbonupperinvestment(grid, allocations) = maximum(a -> a.low.allocation.investment, view(allocations, :, length(grid.xᶜ), :))
carbonupperinvestment(grid, allocations, next::AbstractMatrix) = carbonupperinvestment(grid, allocations)

function carbonupperinvestment(grid, allocations, next::CarbonTailNeighbours)
    if iszero(next.inversecapacity)
        return carbonupperinvestment(grid, allocations)
    end
    zero(next.inversecapacity)
end

function carbondiagnostics(model, grid, allocations, current, ratio, scale, gap, iterations, tolerance, boundary...)
    gain, policygap, interior = carbonpolicychecks(model, grid, allocations, view(current, :, 3), ratio, scale[3], sqrt(tolerance))
    investment = carbonupperinvestment(grid, allocations, boundary...)
    if !(investment <= tolerance)
        error("Investment reaches the upper capacity boundary: $(investment). Increase the capacity domain.")
    end
    CarbonSliceDiagnostics(gap, gain, policygap, investment, interior, iterations)
end

struct CarbonPolicySolver{O,S,V,F,T,R}
    operator::O
    scale::S
    residual::V
    change::V
    privatefactor::F
    governmentfactor::F
    tolerance::T
    maxiters::Int
    relaxation::R
    verbose::Int
end

"Solve (r + rate - generator) values = flows + rate * next. The stationary tail has rate = 0."
function carbonsolver(model, grid, scale, initial, policy; tolerance=1e-7, maxiters=120, relaxation=0.7, verbose::Integer=1)
    operator = carbonoperator(model, grid, initial, policy)
    @unpack privatesystem, governmentsystem = operator
    residual = similar(initial, prod(size(grid)), 3)
    CarbonPolicySolver(operator, scale, residual, similar(residual), LA.lu(privatesystem), LA.lu(governmentsystem), tolerance, maxiters, relaxation, Int(verbose))
end

function (solver::CarbonPolicySolver)(current, ratio, next, rate, aᶜ, m, velocity)
    @unpack operator, scale, residual, change, privatefactor, governmentfactor, tolerance, maxiters, relaxation = solver
    @unpack model, grid, allocations, privatesystem, governmentsystem = operator
    r = model.household.r
    private, u = view(current, :, 1:2), view(current, :, 3)
    privatechange, governmentchange = view(change, :, 1:2), view(change, :, 3)
    privateresidual, governmentresidual = view(residual, :, 1:2), view(residual, :, 3)

    gap = oftype(r, Inf)
    for iteration in 1:maxiters
        carbonratios!(ratio, grid, u, model.government, model.signal)
        operator(residual, current, ratio, next, rate, aᶜ, m, velocity)
        gaps = SA.SVector(ntuple(j -> maximum(abs, view(residual, :, j)) / (r * scale[j]), 3))
        gap = maximum(gaps)
        if solver.verbose >= 4
            @info "Carbon valuation iteration" iteration rate residual=gap
        end
        if gap <= tolerance
            diagnostics = carbondiagnostics(model, grid, allocations, current, ratio, scale, gaps, iteration, tolerance)
            checkcarbonlevy(model.government, diagnostics.gain, tolerance)
            return diagnostics
        end

        LA.ldiv!(privatechange, LA.lu!(privatefactor, privatesystem), privateresidual)
        LA.ldiv!(governmentchange, LA.lu!(governmentfactor, governmentsystem), governmentresidual)
        private .+= relaxation .* privatechange
        u .+= relaxation .* governmentchange
    end
    @warn "Non-committed valuation failed at issuance $(aᶜ) and implicit rate $(rate). Scaled residual $(gap) after $(maxiters) iterations."

    gaps = SA.SVector(ntuple(j -> maximum(abs, view(residual, :, j)) / (r * scale[j]), 3))
    diagnostics = carbondiagnostics(model, grid, allocations, current, ratio, scale, gaps, maxiters, tolerance)
    
    return diagnostics
end

function carboninitial(model, grid, a, nodes, weights)
    tail = issuancecontinuation(model, a, first(grid.xᶜ))
    values = zeros(eltype(grid.m), prod(size(grid)), 4)
    indices = LinearIndices(size(grid))
    Threads.@threads for j in eachindex(grid.xᶜ)
        for k in eachindex(grid.m)
            private = first(issuancevalue(model, tail, grid.xᶜ[j], grid.m[k], nodes, weights))
            for i in eachindex(grid.ℓ)
                values[indices[i, j, k], 1:3] .= private
            end
        end
    end
    values
end

function carbonpolicies(grid::CarbonGrid, values, fields)
    map(fields) do j
        FI.linear_interp((grid.ℓ, grid.xᶜ, grid.m), reshape(view(values, :, j), size(grid)); extrap=FI.ClampExtrap())
    end
end

function carbonterminal(tail::CarbonNonCommittedTail, grid)
    policies = carbonpolicies(tail.grid, tail.values, (1, 2, 3, 4))
    indices = CartesianIndices(size(grid))
    values = similar(tail.values, length(indices), length(policies))
    Threads.@threads for node in 1:length(indices)
        i, j, k = Tuple(indices[node])
        point = (grid.ℓ[i], grid.xᶜ[j], grid.m[k])
        for field in eachindex(policies)
            values[node, field] = policies[field](point)
        end
    end
    values
end

carbontailguess(model, grid, policy, nodes, weights) = carboninitial(model, grid, policy.low, nodes, weights)
carbontailguess(model, grid, policy, nodes, weights, previous::CarbonNonCommittedTransition) = carbonterminal(previous.tail, grid)

function solvecarbontail(solver, model, grid::CarbonGrid, policy::IssuanceMix, nodes, weights, previous...; kwargs...)
    initial = carbontailguess(model, grid, policy, nodes, weights, previous...)
    scale = SA.SVector(model.clean.c, maximum(abs, view(initial, :, 2)), maximum(abs, view(initial, :, 3)))
    solve! = solver(model, grid, scale, initial, policy; kwargs...)
    diagnostics = solve!(view(initial, :, 1:3), view(initial, :, 4), initial, 0., policy, grid.m, zero.(grid.m))
    CarbonNonCommittedTail(grid, initial, diagnostics), scale
end

function carbonsliceguess!(current, ratio, next, k)
    copyto!(current, next)
    fill!(ratio, 0.)
end

function carbonsliceguess!(current, ratio, next, k, previous::CarbonNonCommittedTransition)
    copyto!(current, view(previous.values, :, 1:3, k))
    copyto!(ratio, view(previous.values, :, 4, k))
end

function solvecarbonpath(solver, model, announcement, grid, t, nodes, weights, costs, guess...; tailtolerance=5e-5, verbose::Integer=1, kwargs...)
    H, r = last(t), model.household.r
    mᴴ, velocity = carboncoordinates(model, grid, H)
    match = CarbonGrid(grid.ℓ, grid.xᶜ, mᴴ)
    Δs = mᴴ[2] - mᴴ[1]
    drift = model.dirty.η * model.dirty.kᵈ
    a = announcement(H)
    tailgrid = n -> CarbonGrid(grid.ℓ, grid.xᶜ, range(first(mᴴ); step=Δs, length=length(mᴴ) + ceil(Int, n * drift / (r * Δs))))
    coarse, _ = solvecarbontail(solver, model, tailgrid(8), a, nodes, weights, guess...; verbose, kwargs...)
    tail, scale = solvecarbontail(solver, model, tailgrid(10), a, nodes, weights, guess...; verbose, kwargs...)
    terminal = carbonterminal(tail, match)
    previous = carbonterminal(coarse, match)
    tailerror = maximum(abs, (terminal[:, 1:3] .- previous[:, 1:3]) ./ transpose(scale))
    if !(tailerror <= tailtolerance)
        error("The non-committed continuation is sensitive to the upper carbon boundary: $(tailerror).")
    end

    if verbose >= 1
        @info "Non-committed continuation" issuance=a.low carbonboundary=last(tail.grid.m) tailerror
    end

    T = eltype(terminal)
    dates = length(t)
    values = Array{T}(undef, size(terminal)..., dates)
    values[:, :, end] .= terminal
    policy = announcement.(t)
    aᶜ = map(a -> issuanceaverage(identity, a), policy)
    residuals, gain, policygap, upperinvestment = zeros(T, 3, dates), zeros(T, dates), zeros(T, dates), zeros(T, dates)
    interior, iterations = zeros(Int, dates), zeros(Int, dates)
    lastslice = tail.diagnostics
    residuals[:, end] .= lastslice.residual
    gain[end], policygap[end], upperinvestment[end] = lastslice.gain, lastslice.policygap, lastslice.upperinvestment
    interior[end], iterations[end] = lastslice.interior, lastslice.iterations

    m = similar(mᴴ)
    solve! = solver(model, grid, scale, terminal, first(policy); verbose, kwargs...)
    for k in (dates - 1):-1:1
        @. m = grid.m + t[k] * velocity
        next, current = view(values, :, 1:3, k + 1), view(values, :, 1:3, k)
        ratio = view(values, :, 4, k)
        carbonsliceguess!(current, ratio, next, k, guess...)
        rate = inv(t[k + 1] - t[k])
        slice = solve!(current, ratio, next, rate, policy[k], m, velocity)
        residuals[:, k] .= slice.residual
        gain[k], policygap[k], upperinvestment[k] = slice.gain, slice.policygap, slice.upperinvestment
        interior[k], iterations[k] = slice.interior, slice.iterations
        if verbose >= 3 || (verbose >= 2 && (k == dates - 1 || k == 1 || k % 10 == 0))
            @info "Non-committed backward equilibrium" t=t[k] iterations=iterations[k] residual=maximum(slice.residual) hidden=gain[k]
        end
    end
    CarbonNonCommittedTransition(model, grid, t, aᶜ, values, scale, residuals, gain, policygap, upperinvestment, interior, iterations, tail, tailerror, T.(costs))
end

function solvenoncommitted(model::CumulativeModel, announcement::IssuanceAnnouncement, grid::CarbonGrid, t, nodes, weights; kwargs...)
    solvenoncommitted(model.government, model, announcement, grid, t, nodes, weights; kwargs...)
end

function solvenoncommitted(government::Government, model, announcement, grid, t, nodes, weights; kwargs...)
    solvecarbonpath(carbonsolver, model, announcement, grid, t, nodes, weights, [government.κτ]; kwargs...)
end
